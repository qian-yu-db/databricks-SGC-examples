# Distributed Training Notebooks

Examples demonstrating different distributed training strategies on Databricks Serverless GPU.

## Quick Reference

| Framework | Use Case | Model Size | File |
|-----------|----------|------------|------|
| **Axolotl** | Production LLM training | 8B-70B | `axolotl/axolotl_job.py` |
| **DDP** | Simple multi-GPU training | Fits in single GPU | `ddp/sgc-distributed-pytorch-ddp.py` |
| **FSDP** | Large models sharded across GPUs | 7B+ parameters | `fsdp/sgc-distributed-pytorch-fsdp.py` |
| **DeepSpeed** | LLM fine-tuning with LoRA | 1B-70B with LoRA | `deepspeed/sgc-sft-trl-deepspeed-llama-1b.py` |
| **TRL FFT** | Full fine-tuning with FSDP | 32B+ (Qwen) | `trl/` (3 variants) |

---

## 1. Axolotl (Recommended for LLM Training)

**Location**: `axolotl/axolotl_job.py`

Production-ready LLM fine-tuning using Axolotl framework with FSDP.

### How It Works

- Uses YAML configs from `../axolotl_configs/` directory
- Supports Llama 8B/70B and Qwen 32B models
- FSDP v1/v2 with CPU offloading
- Liger kernel optimizations

### Config Files

See `../axolotl_configs/` for available configurations:

| Config | Model | FSDP | Attention |
|--------|-------|------|-----------|
| `axolotl-fft-llama8b-flash-attention-fsdp-v1.yaml` | Llama-8B | v1 | Flash Attention |
| `axolotl-fft-llama70b-sdpa-fsdp-v2.yaml` | Llama-70B | v2 | SDPA |
| `axolotl-fft-qwen32b-sdpa-fsdp-v1.yaml` | Qwen-32B | v1 | SDPA |

### When to Use

- Production LLM fine-tuning
- Want high-level framework with optimizations built-in
- Need FSDP + CPU offloading for large models

---

## 2. DDP (Distributed Data Parallel)

**Location**: `ddp/sgc-distributed-pytorch-ddp.py`

PyTorch's recommended approach for multi-GPU training when your model fits in a single GPU.

### How It Works

```
GPU 0: [Full Model] <-> Gradient sync <-> [Full Model] :GPU 1
         |                                    |
      Batch 0,2,4...                    Batch 1,3,5...
```

- Each GPU has a full copy of the model
- Data is split across GPUs via `DistributedSampler`
- Gradients are synchronized via all-reduce after backward pass

### Key Code

```python
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler

@distributed(gpus=2, gpu_type='a10', remote=True)
def train():
    dist.init_process_group("nccl")
    model = YourModel().to(device)
    model = DDP(model, device_ids=[device])
    sampler = DistributedSampler(dataset)
    dataloader = DataLoader(dataset, sampler=sampler)
    # Training loop...
```

### When to Use

- Model fits in single GPU memory
- Want simplest multi-GPU setup
- Training time > few hours on single GPU

---

## 3. FSDP (Fully Sharded Data Parallel)

**Location**: `fsdp/sgc-distributed-pytorch-fsdp.py`

Shards model parameters, gradients, and optimizer states across GPUs for training very large models.

### How It Works

```
GPU 0: [1/4 Model] [1/4 Grads] [1/4 Optimizer]
GPU 1: [1/4 Model] [1/4 Grads] [1/4 Optimizer]
GPU 2: [1/4 Model] [1/4 Grads] [1/4 Optimizer]
GPU 3: [1/4 Model] [1/4 Grads] [1/4 Optimizer]

Forward: All-gather params -> Compute -> Discard non-local
Backward: All-gather params -> Compute grads -> Reduce-scatter
```

### Memory Comparison

| Strategy | Memory per GPU (70B model) |
|----------|---------------------------|
| DDP (no sharding) | ~140GB (impossible!) |
| FSDP 8 GPUs | ~18GB each |

### When to Use

- Model too large for single GPU
- Training 7B, 13B, 70B+ parameter models
- Want native PyTorch solution

---

## 4. DeepSpeed + TRL + LoRA

**Location**: `deepspeed/sgc-sft-trl-deepspeed-llama-1b.py`

End-to-end LLM fine-tuning with parameter-efficient training and production deployment.

### Memory Savings with LoRA

| Component | Full Fine-Tuning | With LoRA (rank=16) |
|-----------|-----------------|---------------------|
| Trainable params | 1B | 524K (0.05%) |
| Gradients | 2GB | 1MB |
| Optimizer states | 8GB | 4MB |
| **Total** | ~20GB | ~6GB |

### When to Use

- Fine-tuning LLMs (1B-70B)
- Want parameter-efficient training (LoRA)
- Need production deployment (serving endpoint)

---

## 5. TRL Full Fine-Tuning (FFT)

**Location**: `trl/`

Full fine-tuning examples using TRL SFTTrainer with FSDP + CPU offloading.

### Available Examples

| File | Attention | Memory Logging | Purpose |
|------|-----------|----------------|---------|
| `Dummy-Inputs-Qwen-32B-...-SDPA.py` | SDPA | No | Basic FFT template |
| `Dummy-Inputs-Qwen-32B-...-SDPA-WithMemoryLogging.py` | SDPA | Yes | Memory profiling |
| `Dummy-Inputs-Qwen-32B-...-FlashAttn2.py` | Flash Attention 2 | No | Compare FA2 vs SDPA |

### When to Use

- Full fine-tuning (100% parameters trainable)
- Large models (32B+) with FSDP sharding
- Comparing attention implementations (SDPA vs FA2)

---

## Utilities

**Location**: `utils/`

Shared utility functions for all notebooks.

| File | Purpose |
|------|---------|
| `local_dev_utils.py` | Local development helpers (Databricks detection, file upload) |
| `sgc_logging_utils.py` | GPU memory tracking, system info, nvidia-smi integration |

### Usage

```python
from utils.sgc_logging_utils import print_system_info, print_gpu_memory, MemoryTracker

# Print system info
print_system_info()

# Simple memory tracking
print_gpu_memory("After model load")

# Comprehensive memory tracking
tracker = MemoryTracker()
tracker.start()
# ... training code ...
tracker.log("After step 5")
tracker.summary()
```

---

## Comparison

| Aspect | Axolotl | DDP | FSDP | DeepSpeed+LoRA | TRL FFT |
|--------|---------|-----|------|----------------|---------|
| **Memory Efficiency** | High | None | High | Very High | High |
| **Model Size Limit** | Multi-GPU | Single GPU | Multi-GPU | Single GPU (LoRA) | Multi-GPU |
| **Setup Complexity** | Low | Simple | Medium | Medium | Medium |
| **Best For** | LLM training | Small models | Large models | LoRA fine-tuning | Full fine-tuning |

## GPU Recommendations

| Model Size | Strategy | GPUs |
|------------|----------|------|
| < 1B | DDP | 1-2x A10 |
| 1B-7B | DeepSpeed + LoRA | 1x A10/A100 |
| 8B FFT | Axolotl + FSDP | 8x H100 |
| 7B-13B | FSDP or DeepSpeed | 2-4x A100 |
| 32B FFT | TRL/Axolotl + FSDP | 16x H100 |
| 70B FFT | Axolotl + FSDP v2 | 32x H100 |

---

## File Structure

```
Notebooks/
├── README.md                              # This file
├── utils/
│   ├── local_dev_utils.py                # Databricks helpers
│   └── sgc_logging_utils.py              # Memory tracking utils
├── axolotl/
│   └── axolotl_job.py                    # Axolotl training notebook
├── ddp/
│   └── sgc-distributed-pytorch-ddp.py   # DDP training example
├── deepspeed/
│   └── sgc-sft-trl-deepspeed-llama-1b.py # TRL + DeepSpeed + LoRA
├── fsdp/
│   └── sgc-distributed-pytorch-fsdp.py  # FSDP2 training example
└── trl/
    ├── Dummy-Inputs-Qwen-32B-Fine-Tuning-TRL-SDPA.py
    ├── Dummy-Inputs-Qwen-32B-Fine-Tuning-TRL-SDPA-WithMemoryLogging.py
    └── Dummy-Inputs-Qwen-32B-Fine-Tuning-TRL-FlashAttn2.py

../axolotl_configs/                        # Axolotl YAML configurations
├── axolotl-fft-llama8b-flash-attention-fsdp-v1.yaml
├── axolotl-fft-llama70b-sdpa-fsdp-v1.yaml
├── axolotl-fft-llama70b-sdpa-fsdp-v2.yaml
├── axolotl-fft-qwen32b-sdpa-fsdp-v1.yaml
└── axolotl-fft-qwen32b-flash-attention-fsdp-v1.yaml
```

## References

- [Axolotl Documentation](https://docs.axolotl.ai/)
- [PyTorch DDP Tutorial](https://pytorch.org/tutorials/intermediate/ddp_tutorial.html)
- [PyTorch FSDP Tutorial](https://pytorch.org/tutorials/intermediate/FSDP_tutorial.html)
- [DeepSpeed ZeRO](https://www.deepspeed.ai/tutorials/zero/)
- [TRL Documentation](https://huggingface.co/docs/trl/)
- [Databricks Serverless GPU](https://docs.databricks.com/machine-learning/serverless-gpu.html)
