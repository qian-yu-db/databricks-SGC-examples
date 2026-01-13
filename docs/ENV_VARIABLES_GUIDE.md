# Environment Variables Guide

Reference for environment variables used in `axolotl_run_fsdp_enhanced.sh`.

## HuggingFace

| Variable | Default | Description |
|----------|---------|-------------|
| `HF_TOKEN` | (hardcoded fallback) | HuggingFace API token for downloading gated models (Llama, etc.) |

## CUDA / PyTorch Settings

| Variable | Value | Description |
|----------|-------|-------------|
| `PYTORCH_JIT` | `0` | **Disable PyTorch JIT compilation**. Prevents JIT from compiling custom kernels which can cause issues with FSDP and distributed training. Set to 0 for debugging or when JIT causes errors. |
| `CUDA_LAUNCH_BLOCKING` | `1` | **Synchronous CUDA execution**. Forces CUDA operations to complete before returning. Makes debugging easier by showing exact location of CUDA errors, but slightly slower. Set to 0 for production. |
| `TORCH_SHOW_CPP_STACKTRACES` | `1` | **Show C++ stack traces**. When PyTorch crashes in C++ code, shows full stack trace. Essential for debugging segfaults and CUDA errors. |
| `PYTORCH_CUDA_ALLOC_CONF` | `expandable_segments:True,max_split_size_mb:128` | **CUDA memory allocator settings**. `expandable_segments:True` reduces memory fragmentation for large models. `max_split_size_mb:128` limits memory block splitting to reduce fragmentation. |

## MLflow Settings

| Variable | Value | Description |
|----------|-------|-------------|
| `HF_MLFLOW_LOG_ARTIFACTS` | `True` | **Log HuggingFace artifacts to MLflow**. Enables automatic logging of model checkpoints and training artifacts to MLflow tracking server. |

## NCCL (Distributed Communication)

| Variable | Default | Description |
|----------|---------|-------------|
| `NCCL_DEBUG` | `INFO` | **NCCL logging level**. Options: `WARN`, `INFO`, `TRACE`. `INFO` shows connection setup and collective operations. Use `TRACE` for debugging communication issues. |
| `NCCL_TIMEOUT` | `1800` (30 min) | **NCCL operation timeout in seconds**. How long to wait for collective operations (all-reduce, all-gather) before failing. Large models need longer timeouts (1800-3600s). Default PyTorch is 600s (10 min). |
| `NCCL_IB_DISABLE` | `1` | **Disable InfiniBand**. Set to 1 to force TCP/IP instead of InfiniBand. Required when IB is not available or causes issues. Databricks Serverless GPU typically needs this. |
| `TORCH_NCCL_BLOCKING_WAIT` | `1` | **Blocking NCCL operations**. Forces synchronous collective operations. Easier to debug but may reduce performance. Helps identify which rank is hanging. |

## Distributed Training (Multi-Node)

| Variable | Default | Description |
|----------|---------|-------------|
| `MASTER_ADDR` | `$(hostname)` | **Master node IP/hostname**. Address of rank 0 node that coordinates distributed training. All nodes connect to this address. |
| `MASTER_PORT` | `29500` | **Master node port**. Port for distributed communication on master node. Must be available and not firewalled. Common values: 29500, 12355. |
| `WORLD_SIZE` | `${NUM_GPUS}` | **Total number of processes**. Total GPUs across all nodes. For 4 nodes × 8 GPUs = 32. Must match actual available GPUs. |
| `NODE_RANK` | `0` | **Current node index**. 0 for master node, 1 for second node, etc. Each node must have unique rank. |
| `RANK` | `0` | **Global process rank**. Unique ID for each process (0 to WORLD_SIZE-1). Usually set automatically by launcher. |
| `LOCAL_RANK` | (auto) | **GPU index on current node**. 0-7 for 8-GPU node. Set automatically by torchrun/accelerate. |

## Quick Reference

### Debugging Configuration
```bash
export PYTORCH_JIT=0
export CUDA_LAUNCH_BLOCKING=1
export TORCH_SHOW_CPP_STACKTRACES=1
export NCCL_DEBUG=INFO
export TORCH_NCCL_BLOCKING_WAIT=1
```

### Production Configuration
```bash
export PYTORCH_JIT=1                    # Enable JIT for speed
export CUDA_LAUNCH_BLOCKING=0           # Async CUDA for speed
export TORCH_SHOW_CPP_STACKTRACES=0     # Disable for cleaner logs
export NCCL_DEBUG=WARN                  # Less verbose
export TORCH_NCCL_BLOCKING_WAIT=0       # Async for speed
```

### Memory Optimization
```bash
# Reduce fragmentation for large models
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,max_split_size_mb:128

# Alternative: garbage collection threshold
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,garbage_collection_threshold:0.8
```

### Multi-Node Setup (2 nodes × 8 GPUs)
```bash
# Node 0 (master)
export MASTER_ADDR=10.0.0.1
export MASTER_PORT=29500
export WORLD_SIZE=16
export NODE_RANK=0

# Node 1
export MASTER_ADDR=10.0.0.1  # Same as node 0
export MASTER_PORT=29500
export WORLD_SIZE=16
export NODE_RANK=1
```

## Common Issues

| Issue | Solution |
|-------|----------|
| NCCL timeout | Increase `NCCL_TIMEOUT` to 1800-3600 |
| InfiniBand errors | Set `NCCL_IB_DISABLE=1` |
| CUDA OOM | Set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` |
| Hang on collective | Set `TORCH_NCCL_BLOCKING_WAIT=1` to identify stuck rank |
| JIT compilation errors | Set `PYTORCH_JIT=0` |
| Connection refused | Check `MASTER_ADDR` and `MASTER_PORT`, firewall rules |

## References

- [PyTorch Environment Variables](https://pytorch.org/docs/stable/notes/cuda.html#environment-variables)
- [NCCL Environment Variables](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html)
- [PyTorch Distributed](https://pytorch.org/docs/stable/distributed.html)
