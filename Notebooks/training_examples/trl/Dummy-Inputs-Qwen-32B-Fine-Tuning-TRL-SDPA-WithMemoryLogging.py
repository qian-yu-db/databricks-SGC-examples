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
# MAGIC # SDPA Test for Qwen2.5-32B FFT with Memory Logging
# MAGIC
# MAGIC This notebook runs Full Fine-Tuning with SDPA attention and comprehensive memory tracking.
# MAGIC
# MAGIC **Features**:
# MAGIC - SDPA attention (PyTorch native with Flash kernel backend)
# MAGIC - Full Fine-Tuning (100% of 32.7B parameters)
# MAGIC - FSDP with CPU offloading
# MAGIC - Memory tracking at 7 key checkpoints
# MAGIC - nvidia-smi integration
# MAGIC
# MAGIC **Hardware**: 16× H100 80GB GPUs (Databricks Serverless GPU)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Import serverless_gpu

# COMMAND ----------

import os
import sys

sys.path.append(os.path.abspath('.'))

os.environ['DATABRICKS_USE_RESERVED_GPU_POOL'] = 'false'
os.environ['DATABRICKS_INTERNAL_MAX_H100_ALLOWED_PER_NOTEBOOK'] = '32'

# COMMAND ----------

# MAGIC %md
# MAGIC ## Memory Utilities

# COMMAND ----------

import torch
import subprocess
from datetime import datetime
from typing import Optional


def print_gpu_memory(label: str = "Current", rank: Optional[int] = None):
    """Print GPU memory usage"""
    rank = rank if rank is not None else int(os.environ.get("RANK", 0))

    if rank != 0:
        return

    if not torch.cuda.is_available():
        return

    gpu_id = torch.cuda.current_device()
    allocated = torch.cuda.memory_allocated(gpu_id) / 1024**3
    reserved = torch.cuda.memory_reserved(gpu_id) / 1024**3
    peak = torch.cuda.max_memory_allocated(gpu_id) / 1024**3
    total = torch.cuda.get_device_properties(gpu_id).total_memory / 1024**3
    free = total - allocated
    util = (allocated / total) * 100

    print(f"\n{'='*70}")
    print(f"GPU Memory: {label}")
    print(f"{'='*70}")
    print(f"Time:           {datetime.now().strftime('%H:%M:%S')}")
    print(f"GPU:            {gpu_id}")
    print(f"Allocated:      {allocated:8.2f} GB ({util:5.1f}%)")
    print(f"Reserved:       {reserved:8.2f} GB")
    print(f"Peak Allocated: {peak:8.2f} GB")
    print(f"Free:           {free:8.2f} GB")
    print(f"Total:          {total:8.2f} GB")
    print(f"{'='*70}\n")


def print_nvidia_smi(rank: Optional[int] = None):
    """Print nvidia-smi summary"""
    rank = rank if rank is not None else int(os.environ.get("RANK", 0))

    if rank != 0:
        return

    print(f"\n{'='*70}")
    print(f"NVIDIA-SMI Summary")
    print(f"{'='*70}")

    try:
        result = subprocess.run(
            ['nvidia-smi', '--query-gpu=index,name,memory.used,memory.total,utilization.gpu',
             '--format=csv,noheader,nounits'],
            capture_output=True,
            text=True,
            timeout=5
        )

        if result.returncode == 0:
            print(f"{'GPU':<5} {'Name':<25} {'Mem Used':>10} {'Mem Total':>10} {'GPU %':>8}")
            print(f"{'-'*70}")
            for line in result.stdout.strip().split('\n'):
                parts = [p.strip() for p in line.split(',')]
                if len(parts) >= 5:
                    gpu, name, used, total, util = parts[:5]
                    print(f"{gpu:<5} {name:<25} {used:>8} MB {total:>8} MB {util:>7} %")
    except Exception as e:
        print(f"nvidia-smi failed: {e}")

    print(f"{'='*70}\n")


# COMMAND ----------

# MAGIC %md
# MAGIC ## Training Function with Memory Tracking

# COMMAND ----------

from serverless_gpu import distributed

@distributed(gpus=16, gpu_type='H100', remote=True)
def train_qwen32b_fft_sdpa_with_memory_tracking():
    """
    Full fine-tune (FFT) Qwen2.5-32B with SDPA attention + comprehensive memory tracking.
    Uses FSDP + CPU offloading for memory efficiency.

    Memory checkpoints:
    1. Before model load (baseline)
    2. After tokenizer load
    3. After model load (before FSDP)
    4. Before trainer init
    5. After trainer init (with FSDP)
    6. Before training starts
    7. After training complete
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
    from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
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
    TARGET_LEN = 2048
    PER_DEVICE_BATCH = 1
    GRAD_ACCUM = 8
    LR = 5e-5
    EPOCHS = 1
    OUTPUT_DIR = "/Volumes/renesas_scraped/temp/model_outputs/qwen32b-fft-sdpa-memlog"

    # Enable SDPA backends
    torch.backends.cuda.enable_flash_sdp(True)
    torch.backends.cuda.enable_mem_efficient_sdp(True)
    torch.backends.cuda.enable_math_sdp(False)

    is_main = int(os.environ.get("RANK", "0")) == 0
    world_size = int(os.environ.get("WORLD_SIZE", "1"))

    # ========================================
    # MEMORY CHECKPOINT 1: Before model load
    # ========================================
    if is_main:
        print("=" * 60)
        print("FSDP (full_shard) FFT launch for Qwen2.5-32B with SDPA")
        print(f"WORLD_SIZE={world_size} | LOCAL_RANK={local_rank}")
        print("Attention Implementation: SDPA")
        print("=" * 60)
        print_gpu_memory("CHECKPOINT 1: Before model load (baseline)")
        print_nvidia_smi()

    # ---------- Tokenizer ----------
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.model_max_length = TARGET_LEN
    tokenizer.truncation_side = "right"

    # ========================================
    # MEMORY CHECKPOINT 2: After tokenizer load
    # ========================================
    if is_main:
        print_gpu_memory("CHECKPOINT 2: After tokenizer load")

    # ---------- Model with SDPA ----------
    if is_main:
        print("\nLoading model with SDPA attention...")
        torch.cuda.reset_peak_memory_stats()  # Reset to measure model loading

    attn_impl = "sdpa"

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.bfloat16,
        attn_implementation=attn_impl,
        use_cache=False,
        low_cpu_mem_usage=True,
    )

    # ========================================
    # MEMORY CHECKPOINT 3: After model load (before FSDP)
    # ========================================
    if is_main:
        print("✅ Model loaded with SDPA")
        print_gpu_memory("CHECKPOINT 3: After model load (before FSDP)")

        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"\nTotal parameters: {total_params:,}")
        print(f"Trainable parameters: {trainable_params:,}")
        print(f"Percentage trainable: {100 * trainable_params / total_params:.2f}%")

    # ---------- Synthetic dataset ----------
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
            self._input_ids = torch.tensor(seq_ids, dtype=torch.long)
            self._attn = torch.ones(TARGET_LEN, dtype=torch.long)
            self._labels = self._input_ids.clone()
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
            return self

    dataset = SyntheticFixedLengthDataset(n_examples=2048)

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
            attn = torch.stack([self._to_long_tensor(f["attention_mask"]) for f in features], dim=0)
            labels = torch.stack([self._to_long_tensor(f["labels"]) for f in features], dim=0)

            assert input_ids.shape[1] == self.seq_len, f"got {input_ids.shape}"
            assert attn.shape == input_ids.shape, f"attn shape mismatch {attn.shape} vs {input_ids.shape}"
            assert labels.shape == input_ids.shape, f"labels shape mismatch {labels.shape} vs {input_ids.shape}"
            return {"input_ids": input_ids, "attention_mask": attn, "labels": labels}

    data_collator = FixedLenCollator(TARGET_LEN)

    if is_main:
        print(f"\nSYN dataset size: {len(dataset)} (each example = {TARGET_LEN} tokens)")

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

    # ---------- Custom callback for memory logging ----------
    class MemoryLoggingCallback(TrainerCallback):
        """Log memory at each training step"""

        def __init__(self, log_every_n_steps=5):
            self.log_every_n_steps = log_every_n_steps
            self.step_count = 0

        def on_step_end(self, args, state, control, **kwargs):
            self.step_count += 1

            if self.step_count % self.log_every_n_steps == 0:
                rank = int(os.environ.get("RANK", 0))
                if rank == 0:
                    gpu_id = torch.cuda.current_device()
                    allocated = torch.cuda.memory_allocated(gpu_id) / 1024**3
                    peak = torch.cuda.max_memory_allocated(gpu_id) / 1024**3
                    print(f"\n[Step {self.step_count}] GPU Memory: {allocated:.2f} GB | Peak: {peak:.2f} GB")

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

        # Long-context discipline
        max_length=TARGET_LEN,
        remove_unused_columns=False,
        gradient_checkpointing=False,  # MUST be False when using FSDP activation_checkpointing

        # FSDP knobs
        fsdp="full_shard auto_wrap offload",
        fsdp_config={
            "fsdp_transformer_layer_cls_to_wrap": fsdp_wrap_classes,
            "activation_checkpointing": True,
            "activation_checkpointing_reentrant": False,
            "fsdp_offload_params": True,
            "xla": False,
            "limit_all_gathers": True,
            "use_orig_params": True,
            "sync_module_states": True,
        },
    )

    # ========================================
    # MEMORY CHECKPOINT 4: Before trainer init
    # ========================================
    if is_main:
        print("\nInitializing SFTTrainer...")
        print_gpu_memory("CHECKPOINT 4: Before trainer init")

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        processing_class=tokenizer,
        data_collator=data_collator,
        callbacks=[MemoryLoggingCallback(log_every_n_steps=5)],
    )

    # ========================================
    # MEMORY CHECKPOINT 5: After trainer init (with FSDP)
    # ========================================
    if is_main:
        print_gpu_memory("CHECKPOINT 5: After trainer init (with FSDP)")
        print_nvidia_smi()

    # Verify distributed setup
    rank = int(os.getenv("RANK", "0"))
    print(f"[rank {rank}] dist.is_initialized() -> {dist.is_initialized()}")
    acc = getattr(trainer, "accelerator", None)
    print(f"[rank {rank}] accelerator.distributed_type = {getattr(getattr(acc,'state',None),'distributed_type','n/a')}")
    print(f"[rank {rank}] accelerator.num_processes = {getattr(acc, 'num_processes', 'n/a')}")

    # ========================================
    # MEMORY CHECKPOINT 6: Before training
    # ========================================
    if is_main:
        print("\n" + "=" * 60)
        print("Starting training with SDPA...")
        print("=" * 60)
        torch.cuda.reset_peak_memory_stats()  # Reset peak for training
        print_gpu_memory("CHECKPOINT 6: Before training starts")

    import time
    start_time = time.time()

    result = trainer.train()

    training_time = time.time() - start_time

    # ========================================
    # MEMORY CHECKPOINT 7: After training
    # ========================================
    if is_main:
        print("\n" + "=" * 60)
        print("Training complete with SDPA!")
        print(f"Total training time: {training_time:.2f} seconds ({training_time/60:.2f} minutes)")
        print("=" * 60)
        print_gpu_memory("CHECKPOINT 7: After training complete")
        print_nvidia_smi()

        # Memory summary
        gpu_id = torch.cuda.current_device()
        peak_gb = torch.cuda.max_memory_allocated(gpu_id) / 1024**3
        total_gb = torch.cuda.get_device_properties(gpu_id).total_memory / 1024**3

        print("\n📊 Training Summary:")
        print(f"   - Training Time: {training_time:.2f} seconds ({training_time/60:.2f} minutes)")
        print(f"   - Peak GPU Memory: {peak_gb:.2f} GB")
        print(f"   - Total GPU Memory: {total_gb:.2f} GB")
        print(f"   - Peak Utilization: {(peak_gb/total_gb)*100:.1f}%")
        print(f"   - Free Memory: {total_gb - peak_gb:.2f} GB")

        print("\n📊 Memory Checkpoints Summary:")
        print("   1. Before model load (baseline)")
        print("   2. After tokenizer load")
        print("   3. After model load (before FSDP)")
        print("   4. Before trainer init")
        print("   5. After trainer init (with FSDP) ← Key checkpoint")
        print("   6. Before training starts")
        print("   7. After training complete ← Peak memory")

        print("\n💡 Use this as baseline to compare with Flash Attention 2!")


# COMMAND ----------

# MAGIC %md
# MAGIC ## Execute Training with Memory Logging

# COMMAND ----------

train_qwen32b_fft_sdpa_with_memory_tracking.distributed()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Performance Analysis
# MAGIC
# MAGIC After training completes, check the memory logs above for:
# MAGIC
# MAGIC ### Memory Checkpoints
# MAGIC
# MAGIC 1. **Baseline** - Initial GPU state
# MAGIC 2. **After tokenizer** - Tokenizer overhead (~negligible)
# MAGIC 3. **After model load** - Model memory before FSDP sharding (~65 GB)
# MAGIC 4. **Before trainer** - Pre-FSDP memory
# MAGIC 5. **After FSDP** - Memory after sharding + offloading (~77 GB)
# MAGIC 6. **Before training** - Initial training state
# MAGIC 7. **After training** - Peak memory usage