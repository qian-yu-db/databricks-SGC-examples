# LLM Full Fine-Tuning Guide

**Databricks Serverless GPU + Axolotl + FSDP**

Master reference for training Llama/Qwen models on H100 clusters.

---

## Table of Contents

1. [Hardware Requirements](#hardware-requirements)
2. [FSDP Configuration](#fsdp-configuration)
3. [Memory Optimization](#memory-optimization)
4. [Attention Implementation](#attention-implementation)
5. [Dataloader Optimization](#dataloader-optimization)
6. [Troubleshooting](#troubleshooting)
8. [References](#references)

---

## Hardware Requirements

### Model Size to GPU Mapping

| Model | Parameters | Min GPUs | Recommended | Memory/GPU | Offloading |
|-------|-----------|----------|-------------|------------|------------|
| **Llama-3.1-8B** | 8B | 4x H100 | 8x H100 | ~48 GiB | Not needed |
| **Qwen2.5-32B** | 32.7B | 8x H100 | 16x H100 | ~45 GiB | Required |
| **Llama-3.3-70B** | 70.6B | 16x H100 | 32x H100 | ~60 GiB | Required |

### H100 Memory Budget

```
Total GPU Memory: 80 GiB
├── Model Parameters (sharded): 2-8 GiB
├── Activations: 30-65 GiB  ← LARGEST CONSUMER
├── Gradients (sharded): 2-4 GiB
├── Optimizer States: 4-8 GiB
└── Buffers/Overhead: 5-10 GiB
```

---

## FSDP Configuration

### FSDP v1 vs v2 Comparison

| Feature | FSDP v1 | FSDP v2 |
|---------|---------|---------|
| **Stability** | Production-ready | Experimental |
| **Speed** | Baseline | ~15% faster |
| **Save compatibility** | All state dict types | SHARDED only |
| **Config key format** | `fsdp_*` prefix | No prefix |
| **Recommendation** | Use for production | Use for experiments |

### FSDP v1 Configuration (Recommended)

```yaml
fsdp:
  - full_shard
  - auto_wrap

fsdp_config:
  fsdp_auto_wrap_policy: TRANSFORMER_BASED_WRAP
  fsdp_transformer_layer_cls_to_wrap: LlamaDecoderLayer
  fsdp_sharding_strategy: FULL_SHARD
  fsdp_state_dict_type: FULL_STATE_DICT
  fsdp_offload_params: false
  fsdp_activation_checkpointing: true
  fsdp_limit_all_gathers: true
  fsdp_sync_module_states: true
  fsdp_cpu_ram_efficient_loading: true
  fsdp_backward_prefetch: BACKWARD_PRE
  fsdp_forward_prefetch: true
```

### FSDP v2 Configuration (Experimental)

```yaml
fsdp_version: 2

fsdp:
  - full_shard
  - auto_wrap

fsdp_config:
  auto_wrap_policy: TRANSFORMER_BASED_WRAP
  transformer_layer_cls_to_wrap: LlamaDecoderLayer
  state_dict_type: SHARDED_STATE_DICT  # Required for v2
  offload_params: true
  cpu_ram_efficient_loading: true
  reshard_after_forward: true
  activation_checkpointing: true
  sync_module_states: true
  limit_all_gathers: true
  backward_prefetch: BACKWARD_PRE
  forward_prefetch: true
```

**Key v2 differences**:
- Add `fsdp_version: 2`
- Remove `fsdp_` prefix from config keys
- Use `reshard_after_forward` instead of `fsdp_sharding_strategy`
- Must use `SHARDED_STATE_DICT` (not FULL_STATE_DICT)

---

## Memory Optimization

### Critical Settings for Large Models

#### 1. Activation Offloading (70B+ models)

```yaml
# CRITICAL: Offloads activations to CPU during backward pass
# Required for 70B models at sequence length > 1024
activation_offloading: true
```

**Impact**: Saves ~60+ GB/GPU at 2048 sequence length

#### 2. Gradient Checkpointing (Dual Configuration)

```yaml
# Top-level setting
gradient_checkpointing: true
gradient_checkpointing_kwargs:
  use_reentrant: false

# Also in FSDP config
fsdp_config:
  fsdp_activation_checkpointing: true
```

**Impact**: Trades compute for memory, ~30-40% memory reduction

#### 3. Liger Kernel Optimizations

```yaml
plugins:
  - axolotl.integrations.liger.LigerPlugin

liger_rope: true
liger_rms_norm: true
liger_glu_activation: true
liger_fused_linear_cross_entropy: true
```

**Impact**: 20-30% memory reduction, fused kernel operations

**References**:
- [Liger Kernel GitHub](https://github.com/linkedin/Liger-Kernel)
- [Liger Kernel Paper](https://arxiv.org/pdf/2410.10989)

#### 4. CPU Offloading Decision Matrix

| Condition | Enable `fsdp_offload_params`? | Reason |
|-----------|------------------------------|--------|
| Headroom < 10% | Yes | Risk of OOM |
| Headroom 10-20% | Maybe | Tight but manageable |
| Headroom > 20% | No | Plenty of memory |

**Offloading tradeoff** (Llama-8B on 8x H100):
- Memory saved: 23% (11 GiB/GPU)
- Time cost: 8.3x slower
- Verdict: Only enable when necessary

---

## Attention Implementation

### SDPA vs Flash Attention 2

| Feature | SDPA | Flash Attention 2 |
|---------|------|-------------------|
| **Implementation** | PyTorch native | External library |
| **Memory** | Good | Better (10-15% less) |
| **Speed** | Fast | Faster (10-20%) |
| **FSDP + Offload** | 7.2% faster | Baseline |
| **Seq length > 8K** | Slower | Recommended |

### Recommended: Triple SDPA Configuration

```yaml
# Explicitly configure all three settings
flash_attention: false
attn_implementation: sdpa
sdpa_attention: true
```

### When to Use Flash Attention 2

- Sequence length > 8K tokens
- No CPU offloading
- Inference workloads

```yaml
# For Flash Attention 2
flash_attention: true
flash_attn_cross_entropy: true
flash_attn_rms_norm: true
```

**References**:
- [PyTorch SDPA Tutorial](https://docs.pytorch.org/tutorials/intermediate/scaled_dot_product_attention_tutorial.html)
- [FlashAttention-3 Blog](https://pytorch.org/blog/flashattention-3/)

---

## Dataloader Optimization

### Key Settings (2x Speedup from Benchmarks)

```yaml
dataloader_num_workers: 16       # Increased from default 4
dataloader_prefetch_factor: 256  # Aggressive prefetching
dataloader_pin_memory: false     # False with CPU offload
dataset_processes: 192           # Parallel dataset processing
```

### Sample Packing

```yaml
sample_packing: true
pad_to_sequence_len: true
eval_sample_packing: false  # Avoids errors with small eval splits
```

**Impact**: Better GPU utilization, fewer padding tokens

---

## Troubleshooting

### OOM Errors

**Symptom**: `torch.OutOfMemoryError: CUDA out of memory`

**Solutions** (in priority order):

| Priority | Solution | Memory Savings | Speed Impact |
|----------|----------|----------------|--------------|
| **1** | `gradient_checkpointing: true` | 30-40% | -30-40% compute |
| **2** | Reduce `micro_batch_size` to 1 | Proportional | None |
| **3** | Reduce `sequence_len` | O(n²) for attention | None |
| **4** | `activation_offloading: true` | 60+ GB (70B models) | Moderate |
| **5** | `fsdp_offload_params: true` | ~71% | **3.5-8x slower** |
| **6** | Add more GPUs | Linear sharding | None |

**Key notes**:
- Always enable `gradient_checkpointing` first - it's the safest optimization
- `activation_offloading` offloads activations to CPU (moderate overhead)
- `fsdp_offload_params` offloads parameters to CPU (severe slowdown - last resort)
- For 70B+ models, `activation_offloading: true` is typically required

### Checkpoint Save Timeout

**Symptom**: Training completes but save hangs for 10+ minutes

**Solutions**:
1. Use `save_strategy: "epoch"` instead of per-step
2. Disable saves during development: `save_strategy: "no"`
3. For FSDP v2, use `SHARDED_STATE_DICT` instead of `FULL_STATE_DICT`

### NCCL Timeout

**Symptom**: `NCCL AllReduce timeout` or training hangs

**Solutions**:
```python
os.environ['NCCL_TIMEOUT'] = '1800'  # 30 minutes
os.environ['NCCL_DEBUG'] = 'INFO'
```

### Slow Training (8-10x slower than expected)

**Cause**: CPU offloading enabled unnecessarily

**Solution**:
```yaml
fsdp_config:
  fsdp_offload_params: false  # Keep on GPU if memory permits
```

---

## References

### FSDP
- [HuggingFace FSDP1 vs FSDP2](https://huggingface.co/docs/accelerate/en/concept_guides/fsdp1_vs_fsdp2)
- [PyTorch FSDP Tutorial](https://docs.pytorch.org/tutorials/intermediate/FSDP_tutorial.html)
- [PyTorch FSDP2 API](https://docs.pytorch.org/docs/stable/distributed.fsdp.fully_shard.html)
- [TorchTitan FSDP Docs](https://github.com/pytorch/torchtitan/blob/main/docs/fsdp.md)

### Axolotl
- [Axolotl Optimizations Guide](https://docs.axolotl.ai/docs/optimizations.html)
- [Axolotl Gradient Checkpointing](https://docs.axolotl.ai/docs/gradient_checkpointing.html)
- [Axolotl FSDP + QLoRA](http://docs.axolotl.ai/docs/fsdp_qlora.html)

### Attention
- [FlashAttention-3 Blog](https://pytorch.org/blog/flashattention-3/)
- [PyTorch SDPA Tutorial](https://docs.pytorch.org/tutorials/intermediate/scaled_dot_product_attention_tutorial.html)

### Liger Kernels
- [Liger Kernel GitHub](https://github.com/linkedin/Liger-Kernel)
- [HuggingFace TRL Liger Integration](https://huggingface.co/docs/trl/en/liger_kernel_integration)

### Databricks Serverless GPU
- [FSDP Training on Databricks](https://docs.databricks.com/aws/en/machine-learning/sgc-examples/gpu-fsdp)
- [Distributed Training Guide](https://docs.databricks.com/aws/en/machine-learning/sgc-examples/gpu-distributed-training)
- [Serverless GPU Overview](https://docs.databricks.com/aws/en/compute/serverless/gpu)

---

**Last Updated**: January 2026
