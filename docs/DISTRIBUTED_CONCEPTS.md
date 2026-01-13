# Distributed Training Concepts

Educational deep-dive on distributed training with FSDP and Serverless GPU.

---

## Table of Contents

1. [FSDP Architecture](#fsdp-architecture)
2. [CPU Offloading Tradeoffs](#cpu-offloading-tradeoffs)
3. [Synchronization with dist.barrier()](#synchronization-with-distbarrier)
4. [Preprocessing Strategy](#preprocessing-strategy)
6. [References](#references)

---

## FSDP Architecture

### What is FSDP?

**Fully Sharded Data Parallel (FSDP)** distributes model parameters, gradients, and optimizer states across GPUs, dramatically reducing per-GPU memory requirements.

### FSDP vs DDP Memory Comparison

```
Traditional DDP (Data Parallel):
┌─────────────┐ ┌─────────────┐ ┌─────────────┐
│   GPU 0     │ │   GPU 1     │ │   GPU 2     │
├─────────────┤ ├─────────────┤ ├─────────────┤
│ Full Model  │ │ Full Model  │ │ Full Model  │
│   16 GB     │ │   16 GB     │ │   16 GB     │
├─────────────┤ ├─────────────┤ ├─────────────┤
│ Full Grads  │ │ Full Grads  │ │ Full Grads  │
│   16 GB     │ │   16 GB     │ │   16 GB     │
├─────────────┤ ├─────────────┤ ├─────────────┤
│ Full Optim  │ │ Full Optim  │ │ Full Optim  │
│   32 GB     │ │   32 GB     │ │   32 GB     │
└─────────────┘ └─────────────┘ └─────────────┘
Total/GPU: 64 GB (redundant copies!)

FSDP (Fully Sharded):
┌─────────────┐ ┌─────────────┐ ┌─────────────┐
│   GPU 0     │ │   GPU 1     │ │   GPU 2     │
├─────────────┤ ├─────────────┤ ├─────────────┤
│ Shard 1/3   │ │ Shard 2/3   │ │ Shard 3/3   │
│   5.3 GB    │ │   5.3 GB    │ │   5.3 GB    │
├─────────────┤ ├─────────────┤ ├─────────────┤
│ Grad Shard  │ │ Grad Shard  │ │ Grad Shard  │
│   5.3 GB    │ │   5.3 GB    │ │   5.3 GB    │
├─────────────┤ ├─────────────┤ ├─────────────┤
│Optim Shard  │ │Optim Shard  │ │Optim Shard  │
│   10.6 GB   │ │   10.6 GB   │ │   10.6 GB   │
└─────────────┘ └─────────────┘ └─────────────┘
Total/GPU: 21.3 GB (3x reduction!)
```

### FSDP Communication Pattern

```
Forward Pass (all-gather):
GPU 0: [Shard 0] ──┬──> [Full Layer] ──> Compute ──> [Shard 0]
GPU 1: [Shard 1] ──┤                                   │
GPU 2: [Shard 2] ──┘                                   │
                    ↑ all-gather                       ↓ discard non-local

Backward Pass (reduce-scatter):
GPU 0: [Grad 0,1,2] ──┬──> reduce ──> [Grad Shard 0]
GPU 1: [Grad 0,1,2] ──┤              [Grad Shard 1]
GPU 2: [Grad 0,1,2] ──┘              [Grad Shard 2]
```

### FSDP v1 vs FSDP v2

| Aspect | FSDP v1 (FlatParameter) | FSDP v2 (DTensor) |
|--------|------------------------|-------------------|
| **Parameter storage** | Flattened 1D tensor | Distributed tensor |
| **Memory efficiency** | Good | Better |
| **Composability** | Limited | Works with tensor parallelism |
| **Config keys** | `fsdp_*` prefix | No prefix |
| **State dict** | All types supported | SHARDED preferred |
| **Status** | Stable, production | Experimental |

**References**:
- [HuggingFace FSDP1 vs FSDP2](https://huggingface.co/docs/accelerate/en/concept_guides/fsdp1_vs_fsdp2)
- [PyTorch FSDP Tutorial](https://docs.pytorch.org/tutorials/intermediate/FSDP_tutorial.html)

---

## CPU Offloading Tradeoffs

### What Gets Offloaded?

```
With fsdp_offload_params: true

GPU Memory:
├── Active Parameters: ~0.5 GB (only current shard)
├── Activations: ~65 GB (NOT offloaded!)
├── Active Gradients: ~0.5 GB
└── Buffers: ~5 GB

CPU Memory (per GPU's share):
├── Inactive Parameters: ~32 GB
├── Optimizer States: ~64 GB (Adam momentum + variance)
└── Total: ~96 GB offloaded
```

### The Tradeoff: Llama-8B on 8x H100

| Metric | No Offload | With Offload | Change |
|--------|-----------|--------------|--------|
| **Memory/GPU** | 47.78 GiB | 36.57 GiB | -23% |
| **Training time** | 7.5 min | 62.6 min | +733% |
| **Speed** | 0.667 steps/s | 0.082 steps/s | -87% |
| **Cost** | $4.50 | $37.44 | +$33 |

### Why So Slow?

```
Without offloading (1.5 sec/step):
Forward:  GPU loads params ─> Compute ─> Store activations
Backward: GPU loads grads ─> Compute ─> Update weights

With offloading (12.2 sec/step):
Forward:  CPU→GPU transfer ─> Compute ─> GPU→CPU transfer
          (0.5 sec)                      (0.5 sec)
Backward: CPU→GPU (params) ─> CPU→GPU (grads) ─> Compute ─> GPU→CPU
          (0.5 sec)          (0.5 sec)                     (0.5 sec)

Overhead: ~10 seconds per step from PCIe transfers!
```

### Decision Matrix

| Headroom | Enable Offloading? | Reason |
|----------|-------------------|--------|
| < 10% | Yes | Risk of OOM without it |
| 10-20% | Maybe | Tight but manageable |
| > 20% | No | Plenty of memory |

### Model Size Recommendations

| Model | GPUs | Offloading |
|-------|------|------------|
| Llama-8B | 8x H100 | No (40% headroom) |
| Qwen-32B | 16x H100 | Yes (required) |
| Llama-70B | 32x H100 | Yes (required) |

---

## Synchronization with dist.barrier()

### What is dist.barrier()?

`dist.barrier()` is a synchronization primitive that makes all processes **wait** until every process reaches the barrier.

Frameworks such as Accelerate or TRL will handle the synchronization by default

### Visual Explanation

```
Without Barrier (Race Condition):
Time →
GPU 0: [Write config] ──────────────────► [Continue]
GPU 1: ────────► [Read config] File not ready!
GPU 2: ────────► [Read config] File not ready!

With Barrier (Synchronized):
Time →
GPU 0: [Write config] ──► [Barrier] ────────────► [Continue]
GPU 1: ─────────────────► [Barrier] ────────────► [Continue]
GPU 2: ─────────────────► [Barrier] ────────────► [Continue]
                              ↑
                    All wait here until everyone arrives
```

### Common Use Cases

#### 1. After Config File Writing

```python
if rank == 0:
    with open("config.yaml", "w") as f:
        f.write(config_data)

if world_size > 1:
    dist.barrier()  # Ensures file is written

# Now all ranks can safely read
do_train("config.yaml")
```

#### 2. After Preprocessing

```python
if rank == 0:
    do_preprocess(config_path)  # Takes 5-10 minutes

if world_size > 1:
    dist.barrier()  # Wait for preprocessing

do_train(config_path)  # All ranks use preprocessed data
```

#### 3. Before Cleanup

```python
do_train(config_path)

if world_size > 1:
    dist.barrier()  # Ensure all ranks finished

if rank == 0:
    cleanup_temp_files()  # Safe to clean up
```

### Deadlock Prevention

**Bad (causes deadlock)**:
```python
if rank == 0:
    do_something()
    dist.barrier()  # Only rank 0 calls barrier!
# Other ranks never reach barrier → DEADLOCK
```

**Good**:
```python
if rank == 0:
    do_something()

# All ranks call barrier
if world_size > 1:
    dist.barrier()
```

### Performance Considerations

- Single node (8 GPUs): ~1-5ms overhead
- Multi-node: ~10-50ms overhead
- Avoid inside tight loops

---

## Preprocessing Strategy

### The Problem: Duplicate Work

Without rank check, all 8 GPUs run preprocessing:

```
GPU 0: [Download] → [Tokenize] → [Save] ← Takes 90 sec
GPU 1: [Download] → [Tokenize] → [Save] ← Redundant!
GPU 2: [Download] → [Tokenize] → [Save] ← Redundant!
...
GPU 7: [Download] → [Tokenize] → [Save] ← Redundant!

Problems:
- 8x redundant computation
- File write conflicts → corrupted data
- 8x network bandwidth
- 8x memory usage
```

### The Solution: Rank 0 Only

```python
if rank == 0:
    do_preprocess(config_path)  # Only once

dist.barrier()  # Others wait

do_train(config_path)  # All participate
```

### Cost Comparison

| Aspect | All Ranks | Rank 0 Only |
|--------|-----------|-------------|
| **Computation** | 8x work | 1x work |
| **Time** | ~16 minutes | ~2 minutes |
| **Network** | 800MB download | 100MB download |
| **Memory** | 6.4GB cluster | 0.8GB |
| **File conflicts** | Yes (corrupted) | No |

### Why Training is Different

**Preprocessing**: Same work, should be done once
- All ranks would process same data
- All ranks would write same files

**Training**: Different work, all participate
- Each rank processes different batches (via DistributedSampler)
- Each rank holds different model shards (via FSDP)
- Proper parallelism, not duplication

---


## References

### FSDP
- [HuggingFace FSDP1 vs FSDP2](https://huggingface.co/docs/accelerate/en/concept_guides/fsdp1_vs_fsdp2)
- [PyTorch FSDP Tutorial](https://docs.pytorch.org/tutorials/intermediate/FSDP_tutorial.html)
- [PyTorch FSDP2 API](https://docs.pytorch.org/docs/stable/distributed.fsdp.fully_shard.html)
- [TorchTitan FSDP Docs](https://github.com/pytorch/torchtitan/blob/main/docs/fsdp.md)
- [MosaicML FSDP2 Migration](https://docs.mosaicml.com/projects/composer/en/stable/notes/fsdp2.html)

### Databricks Serverless GPU
- [FSDP Training on Databricks](https://docs.databricks.com/aws/en/machine-learning/sgc-examples/gpu-fsdp)
- [Distributed Training Guide](https://docs.databricks.com/aws/en/machine-learning/sgc-examples/gpu-distributed-training)
- [Serverless GPU Overview](https://docs.databricks.com/aws/en/compute/serverless/gpu)

### Axolotl
- [Axolotl Documentation](https://docs.axolotl.ai/)
- [Axolotl FSDP + QLoRA](http://docs.axolotl.ai/docs/fsdp_qlora.html)

### PyTorch Distributed
- [PyTorch Distributed Overview](https://pytorch.org/tutorials/beginner/dist_overview.html)
- [PyTorch DDP Tutorial](https://pytorch.org/tutorials/intermediate/ddp_tutorial.html)

---

**Last Updated**: January 2026
