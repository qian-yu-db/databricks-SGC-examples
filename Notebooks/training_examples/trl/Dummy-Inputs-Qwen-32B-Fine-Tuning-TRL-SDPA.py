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
# MAGIC #Import serverless_gpu
# MAGIC serverless_gpu is a Python library that enables seamless execution of GPU workloads directly from Databricks notebooks. 

# COMMAND ----------

import os
import sys

sys.path.append(os.path.abspath('.'))

os.environ['DATABRICKS_USE_RESERVED_GPU_POOL'] = 'false' # So it will not locked with a predefined pool
os.environ['DATABRICKS_INTERNAL_MAX_H100_ALLOWED_PER_NOTEBOOK'] = '32' # Set max num of gpu count

# COMMAND ----------

from serverless_gpu import distributed

@distributed(gpus=16, gpu_type='H100', remote=True)
def train_orby_qwen32b_fft():
    """
    Full fine-tune (FFT) Qwen2.5-32B with TRL SFTTrainer + FSDP on H100s.
    Uses gradient checkpointing + full_shard auto_wrap for memory efficiency.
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
    from dataclasses import dataclass  # CHANGED: needed for collator
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTTrainer, SFTConfig
    # from datasets import load_dataset                     # CHANGED: not used now
    # REMOVED PEFT imports for full fine-tuning
    # from transformers import DataCollatorForLanguageModeling  # CHANGED: replaced by fixed collator
    from torch.utils.data import Dataset  # CHANGED

    # ---------- DDP / CUDA binding ----------
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("NCCL_DEBUG", "WARN")
    os.environ.setdefault("CUDA_LAUNCH_BLOCKING", "0")
    os.environ.setdefault("TORCH_NCCL_ASYNC_ERROR_HANDLING", "1")  # replaces NCCL_ASYNC_ERROR_HANDLING

    # FFT: Memory optimization - reduce fragmentation
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    # ---------- Config ----------
    MODEL_NAME = "Qwen/Qwen2.5-32B-Instruct"
    TARGET_LEN = 2048                              # FFT: reduced from 16k to 4k to avoid OOM (memory scales O(n²))
    PER_DEVICE_BATCH = 1                           # FFT: keep at 1 for long sequences
    GRAD_ACCUM = 8                                 # FFT: increased to maintain effective batch size
    LR = 5e-5                                      # FFT: reduced LR (full parameters are more sensitive)
    EPOCHS = 1
    OUTPUT_DIR = "/Volumes/renesas_scraped/temp/model_outputs/qwen32b-orby-fft"           # FFT: changed output dir name
    # Before building the model (ideally at process start):
    import torch
    torch.backends.cuda.enable_flash_sdp(True)
    torch.backends.cuda.enable_mem_efficient_sdp(True)
    torch.backends.cuda.enable_math_sdp(False) 
    is_main  = int(os.environ.get("RANK", "0")) == 0
    world_size = int(os.environ.get("WORLD_SIZE", "1"))

    if is_main:
        print("=" * 60)
        print("FSDP (full_shard) FFT launch for Qwen2.5-32B")
        print(f"WORLD_SIZE={world_size} | LOCAL_RANK={local_rank}")
        print("=" * 60)

    # ---------- Tokenizer ----------
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.model_max_length = TARGET_LEN            # CHANGED
    tokenizer.truncation_side = "right"

    # ---------- Model ----------
    attn_impl = "sdpa"

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.bfloat16,
        attn_implementation=attn_impl,
        use_cache=False,
        low_cpu_mem_usage=True,
    )

    # ---------- FFT: Gradient checkpointing via FSDP only ----------
    # NOTE: When using FSDP, do NOT call model.gradient_checkpointing_enable()
    # Use activation_checkpointing in fsdp_config instead to avoid conflicts

    # FFT: All parameters are trainable by default
    if is_main:
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"Total parameters: {total_params:,}")
        print(f"Trainable parameters: {trainable_params:,}")
        print(f"Percentage trainable: {100 * trainable_params / total_params:.2f}%")

    # ---------- Synthetic fixed-16k dataset (replaces real dataset) ----------
    # CHANGED: Build a deterministic 16k-token sequence; every example is exactly 16k.

    # Build one deterministic 16k-token sequence; every sample will use it
    _base = tokenizer(
        "The quick brown fox jumps over the lazy dog. ",
        add_special_tokens=False, return_attention_mask=False
    )["input_ids"] or [tokenizer.eos_token_id]

    seq_ids = (_base * ((TARGET_LEN // len(_base)) + 2))[: TARGET_LEN - 1]
    seq_ids += [tokenizer.eos_token_id]
    assert len(seq_ids) == TARGET_LEN, len(seq_ids)

    class SyntheticFixed16kTorchDataset(Dataset):
        """
        A minimal PyTorch dataset that also shims a few HuggingFace Datasets methods
        TRL expects: .column_names, .map(), and an __iter__ that yields dicts.
        """
        def __init__(self, n_examples: int = 2048):
            self.n = n_examples
            # store canonical tensors once; each __getitem__ returns (views of) the same shapes
            self._input_ids = torch.tensor(seq_ids, dtype=torch.long)
            self._attn      = torch.ones(TARGET_LEN, dtype=torch.long)
            self._labels    = self._input_ids.clone()
            self.column_names = ["input_ids", "attention_mask", "labels"]  # <- TRL probes this

        def __len__(self): 
            return self.n

        def __getitem__(self, idx: int):
            # return dict of tensors (no lists!) so the collator can stack directly
            return {
                "input_ids": self._input_ids,
                "attention_mask": self._attn,
                "labels": self._labels,
            }

        # ---- TRL/HF-Datasets compatibility shims ----
        def __iter__(self):
            for i in range(self.n):
                yield self[i]

        def map(self, *args, **kwargs):
            # TRL may call truncate_dataset(...).map(...). We’re already fixed-length, so no-op.
            return self

    # Instantiate dataset
    dataset = SyntheticFixed16kTorchDataset(n_examples=2048)

    # Robust collator: converts any incoming lists/np arrays to torch.long tensors before stack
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
            # Hard sanity checks: exactly 16k tokens everywhere
            assert input_ids.shape[1] == self.seq_len, f"got {input_ids.shape}"
            assert attn.shape == input_ids.shape, f"attn shape mismatch {attn.shape} vs {input_ids.shape}"
            assert labels.shape == input_ids.shape, f"labels shape mismatch {labels.shape} vs {input_ids.shape}"
            return {"input_ids": input_ids, "attention_mask": attn, "labels": labels}

    data_collator = FixedLenCollator(TARGET_LEN)

    if is_main:
        print(f"SYN dataset size: {len(dataset)} (each example = {TARGET_LEN} tokens)")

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
        raise RuntimeError("Could not infer transformer block classes for FSDP wrapping; "
                           "print(model) and add the block class explicitly.")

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
        max_length=TARGET_LEN,            # CHANGED: use max_seq_length
        remove_unused_columns=False,          # CHANGED: keep our tensors
        gradient_checkpointing=False,         # FFT: MUST be False when using FSDP activation_checkpointing

        # ---- FSDP knobs ----
        fsdp="full_shard auto_wrap offload",  # FFT: Added "offload" for CPU offloading
        fsdp_config={
            "fsdp_transformer_layer_cls_to_wrap": fsdp_wrap_classes,
            "activation_checkpointing": True,
            "activation_checkpointing_reentrant": False,
            "fsdp_offload_params": True,          # FFT: Offload parameters to CPU when not in use
            "xla": False,
            "limit_all_gathers": True,
            "use_orig_params": True,
            "sync_module_states": True,
        },
    )

    # ---------- Trainer ----------
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,                 # CHANGED: synthetic dataset
        processing_class=tokenizer,                 # CHANGED: pass tokenizer here
        data_collator=data_collator,           # CHANGED: fixed-length collator
    )

    # verify distributed init & 16k batch
    rank = int(os.getenv("RANK", "0"))
    print(f"[rank {rank}] dist.is_initialized() -> {dist.is_initialized()}")
    acc = getattr(trainer, "accelerator", None)
    print(f"[rank {rank}] accelerator.distributed_type = {getattr(getattr(acc,'state',None),'distributed_type','n/a')}")
    print(f"[rank {rank}] accelerator.num_processes = {getattr(acc, 'num_processes', 'n/a')}")

    # if is_main:
    #     batch = next(iter(trainer.get_train_dataloader()))
    #     shapes = {k: tuple(v.shape) for k, v in batch.items()}
    #     print("batch shapes:", shapes)
    #     assert shapes["input_ids"][1] == TARGET_LEN, "Not 16k tokens!"

    # ---------- Train ----------
    result = trainer.train()

    if is_main:
        print("\nTraining complete (FSDP).")


# COMMAND ----------

train_orby_qwen32b_fft.distributed()


# COMMAND ----------

