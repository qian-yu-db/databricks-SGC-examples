# Databricks notebook source
# MAGIC %pip install "trl>=0.20.0" "peft>=0.17.0" "transformers>=4.55.0"
# MAGIC %pip install datasets accelerate bitsandbytes
# MAGIC %pip install hf_transfer

# COMMAND ----------

!pip install flash-attn --no-build-isolation

# COMMAND ----------

# restart kernel for deps to ensure take effect
%restart_python

# COMMAND ----------

# MAGIC %md
# MAGIC # Flash Attention 2 Test for Qwen2.5-32B FFT
# MAGIC
# MAGIC This notebook tests Flash Attention 2 (direct library) instead of SDPA.
# MAGIC
# MAGIC **Key Changes from SDPA version**:
# MAGIC - Uses `attn_implementation="flash_attention_2"` (not "sdpa")
# MAGIC - Expected benefits: 10-20% faster, 10-15% less memory
# MAGIC - Allows testing higher sequence lengths (3072-4096 tokens)
# MAGIC
# MAGIC **Hardware**: 16× H100 80GB GPUs (Databricks Serverless GPU)

# COMMAND ----------

import os
import sys

sys.path.append(os.path.abspath('.'))

os.environ['DATABRICKS_USE_RESERVED_GPU_POOL'] = 'false' # So it will not locked with a predefined pool
os.environ['DATABRICKS_INTERNAL_MAX_H100_ALLOWED_PER_NOTEBOOK'] = '32' # Set max num of gpu count

# COMMAND ----------

from serverless_gpu import distributed

@distributed(gpus=16, gpu_type='H100', remote=True)
def train_qwen32b_fft_flashattn2():
    """
    Full fine-tune (FFT) Qwen2.5-32B with TRL SFTTrainer + FSDP on H100s.
    Uses Flash Attention 2 (direct library) + CPU offloading + full_shard auto_wrap.

    **Differences from SDPA version**:
    - attn_implementation="flash_attention_2" (not "sdpa")
    - No torch.backends.cuda.enable_flash_sdp() needed
    - Better memory efficiency (~10-15% improvement)
    - Faster training (~10-20% speedup)
    """

    def _format_mt(example):
        # (unused with synthetic data; left for reference)
        sys_msg  = example.get("developer", "")
        user_msg = example.get("user", "")
        answer   = example.get("final", "")
        parts = []
        if sys_msg:
            parts.append(f"[SYSTEM]\n{sys_msg}")
        if user_msg:
            parts.append(f"[USER]\n{user_msg}")
        parts.append(f"[ASSISTANT]\n{answer}")
        return "\n\n".join(parts)

    # --- imports inside for pickle safety ---
    import os, torch, torch.distributed as dist
    from dataclasses import dataclass
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTTrainer, SFTConfig
    from torch.utils.data import Dataset

    # ---------- DDP / CUDA binding ----------
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("NCCL_DEBUG", "WARN")
    os.environ.setdefault("CUDA_LAUNCH_BLOCKING", "0")
    os.environ.setdefault("TORCH_NCCL_ASYNC_ERROR_HANDLING", "1")

    # FFT: Memory optimization - reduce fragmentation
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    # ---------- Config ----------
    MODEL_NAME = "Qwen/Qwen2.5-32B-Instruct"
    TARGET_LEN = 2048                              # FA2: Start with 2048, can test up to 3072-4096
    PER_DEVICE_BATCH = 1                           # FA2: Can try 2 with better memory efficiency
    GRAD_ACCUM = 8                                 # FA2: Adjust if batch size changes
    LR = 5e-5                                      # FFT: reduced LR (full parameters are more sensitive)
    EPOCHS = 1
    OUTPUT_DIR = "/Volumes/renesas_scraped/temp/model_outputs/qwen32b-fft-flashattn2"

    is_main  = int(os.environ.get("RANK", "0")) == 0
    world_size = int(os.environ.get("WORLD_SIZE", "1"))

    if is_main:
        print("=" * 60)
        print("FSDP FFT launch for Qwen2.5-32B with Flash Attention 2")
        print(f"WORLD_SIZE={world_size} | LOCAL_RANK={local_rank}")
        print(f"Attention Implementation: flash_attention_2")
        print("=" * 60)

    # ---------- Tokenizer ----------
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.model_max_length = TARGET_LEN
    tokenizer.truncation_side = "right"

    # ---------- Model with Flash Attention 2 ----------
    if is_main:
        print("\nLoading model with Flash Attention 2...")

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",  # ← KEY CHANGE: Use FA2 directly
        use_cache=False,
        low_cpu_mem_usage=True,
    )

    if is_main:
        print("✅ Model loaded with Flash Attention 2")
        print("   - Expected: 10-20% faster than SDPA")
        print("   - Expected: 10-15% less memory than SDPA")

    # ---------- FFT: Gradient checkpointing via FSDP only ----------
    # NOTE: When using FSDP, do NOT call model.gradient_checkpointing_enable()
    # Use activation_checkpointing in fsdp_config instead to avoid conflicts

    # FFT: All parameters are trainable by default
    if is_main:
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"\nTotal parameters: {total_params:,}")
        print(f"Trainable parameters: {trainable_params:,}")
        print(f"Percentage trainable: {100 * trainable_params / total_params:.2f}%")

    # ---------- Synthetic dataset ----------
    # Build one deterministic sequence; every sample will use it
    _base = tokenizer(
        "The quick brown fox jumps over the lazy dog. ",
        add_special_tokens=False, return_attention_mask=False
    )["input_ids"] or [tokenizer.eos_token_id]

    seq_ids = (_base * ((TARGET_LEN // len(_base)) + 2))[: TARGET_LEN - 1]
    seq_ids += [tokenizer.eos_token_id]
    assert len(seq_ids) == TARGET_LEN, len(seq_ids)

    class SyntheticFixedLengthDataset(Dataset):
        """
        Minimal PyTorch dataset with HuggingFace compatibility shims.
        Returns fixed-length sequences for consistent memory usage.
        """
        def __init__(self, n_examples: int = 2048):
            self.n = n_examples
            # Store canonical tensors once
            self._input_ids = torch.tensor(seq_ids, dtype=torch.long)
            self._attn      = torch.ones(TARGET_LEN, dtype=torch.long)
            self._labels    = self._input_ids.clone()
            self.column_names = ["input_ids", "attention_mask", "labels"]

        def __len__(self):
            return self.n

        def __getitem__(self, idx: int):
            return {
                "input_ids": self._input_ids,
                "attention_mask": self._attn,
                "labels": self._labels,
            }

        def __iter__(self):
            for i in range(self.n):
                yield self[i]

        def map(self, *args, **kwargs):
            return self  # No-op for TRL compatibility

    dataset = SyntheticFixedLengthDataset(n_examples=2048)

    # Robust collator
    @dataclass
    class FixedLenCollator:
        seq_len: int = TARGET_LEN

        @staticmethod
        def _to_long_tensor(x):
            if isinstance(x, torch.Tensor):
                return x.long()
            return torch.as_tensor(x, dtype=torch.long)

        def __call__(self, features):
            input_ids = torch.stack([self._to_long_tensor(f["input_ids"]) for f in features], dim=0)
            attn      = torch.stack([self._to_long_tensor(f["attention_mask"]) for f in features], dim=0)
            labels    = torch.stack([self._to_long_tensor(f["labels"]) for f in features], dim=0)

            assert input_ids.shape[1] == self.seq_len, f"Expected {self.seq_len} tokens, got {input_ids.shape}"
            assert attn.shape == input_ids.shape, f"Attention mask shape mismatch"
            assert labels.shape == input_ids.shape, f"Labels shape mismatch"

            return {"input_ids": input_ids, "attention_mask": attn, "labels": labels}

    data_collator = FixedLenCollator(TARGET_LEN)

    if is_main:
        print(f"\nDataset: {len(dataset)} examples (each = {TARGET_LEN} tokens)")

    # ---------- FSDP settings ----------
    def infer_transformer_blocks_for_fsdp(model):
        COMMON = {
            "LlamaDecoderLayer", "MistralDecoderLayer", "MixtralDecoderLayer",
            "Qwen2DecoderLayer", "Gemma2DecoderLayer", "Phi3DecoderLayer",
            "GPTNeoXLayer", "MPTBlock", "BloomBlock", "FalconDecoderLayer",
            "DecoderLayer", "GPTJBlock", "OPTDecoderLayer"
        }
        hits = set()
        for _, m in model.named_modules():
            name = m.__class__.__name__
            if name in COMMON:
                hits.add(name)
        if not hits:
            for _, m in model.named_modules():
                name = m.__class__.__name__
                if any(s in name for s in ["Block", "DecoderLayer", "Layer"]) and "Embedding" not in name:
                    hits.add(name)
        return sorted(hits)

    fsdp_wrap_classes = infer_transformer_blocks_for_fsdp(model)
    if not fsdp_wrap_classes:
        raise RuntimeError("Could not infer transformer block classes for FSDP wrapping")

    if is_main:
        print(f"\nFSDP wrap classes: {fsdp_wrap_classes}")

    training_args = SFTConfig(
        output_dir=OUTPUT_DIR,
        overwrite_output_dir=True,
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=PER_DEVICE_BATCH,
        gradient_accumulation_steps=GRAD_ACCUM,
        learning_rate=LR,
        warmup_ratio=0.03,
        lr_scheduler_type="cosine",
        bf16=True,
        logging_steps=5,
        logging_strategy="steps",
        save_strategy="no",
        report_to="none",
        ddp_find_unused_parameters=False,
        dataloader_pin_memory=True,

        # ---- Long-context discipline ----
        max_length=TARGET_LEN,
        remove_unused_columns=False,
        gradient_checkpointing=False,         # MUST be False when using FSDP activation_checkpointing

        # ---- FSDP knobs ----
        fsdp="full_shard auto_wrap offload",  # CPU offloading enabled
        fsdp_config={
            "fsdp_transformer_layer_cls_to_wrap": fsdp_wrap_classes,
            "activation_checkpointing": True,
            "activation_checkpointing_reentrant": False,
            "fsdp_offload_params": True,          # Offload parameters to CPU
            "xla": False,
            "limit_all_gathers": True,
            "use_orig_params": True,
            "sync_module_states": True,
        },
    )

    # ---------- Trainer ----------
    if is_main:
        print("\nInitializing SFTTrainer with Flash Attention 2...")

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        processing_class=tokenizer,
        data_collator=data_collator,
    )

    # Verify distributed setup
    rank = int(os.getenv("RANK", "0"))
    print(f"[rank {rank}] dist.is_initialized() -> {dist.is_initialized()}")
    acc = getattr(trainer, "accelerator", None)
    print(f"[rank {rank}] accelerator.distributed_type = {getattr(getattr(acc,'state',None),'distributed_type','n/a')}")
    print(f"[rank {rank}] accelerator.num_processes = {getattr(acc, 'num_processes', 'n/a')}")

    # ---------- Train ----------
    if is_main:
        print("\n" + "=" * 60)
        print("Starting training with Flash Attention 2...")
        print("=" * 60)

    import time
    start_time = time.time()

    result = trainer.train()

    training_time = time.time() - start_time

    if is_main:
        print("\n" + "=" * 60)
        print("Training complete with Flash Attention 2!")
        print(f"Total training time: {training_time:.2f} seconds ({training_time/60:.2f} minutes)")
        print("=" * 60)
        print("\n📊 Compare this with SDPA baseline:")
        print("   - SDPA (baseline): ~18 minutes (1084 seconds)")
        print("   - Flash Attention 2 (this run): {:.2f} minutes".format(training_time/60))
        if training_time < 1084:
            speedup = 1084 / training_time
            print(f"   - Speedup: {speedup:.2f}x faster ✅")
        else:
            slowdown = training_time / 1084
            print(f"   - Slowdown: {slowdown:.2f}x slower ⚠️")


# COMMAND ----------

train_qwen32b_fft_flashattn2.distributed()


# COMMAND ----------