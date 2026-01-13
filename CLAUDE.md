# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Databricks SGC Examples - GPU distributed training and batch inference with Databricks Serverless GPU (SGC).

Includes production-ready examples for:
- **Training**: Axolotl + FSDP, DDP, DeepSpeed, TRL
- **Batch Inference**: Ray + WhisperX audio transcription

## Common Commands

```bash
# Install dependencies (uv is the package manager)
uv sync

# Run sgcli commands (Databricks Serverless GPU CLI)
uv run sgcli run -f cli_workflow/sgc_cli_train.yaml --watch   # Submit job and stream logs
uv run sgcli status <run_id>                                    # Check job status
uv run sgcli logs <run_id>                                      # View logs
uv run sgcli cancel <run_id>                                    # Cancel job

# Override parameters at runtime
uv run sgcli run -f cli_workflow/sgc_cli_train.yaml --set gpus=32 --set gpu_type=A100
```

## Architecture

### Directory Structure

- **`cli_workflow/`** - CLI-based job submission via `sgcli`
  - `sgc_cli_train.yaml` - Job configuration (compute, environment, bash script)
  - `axolotl_fsdp.sh` - Bash script executed on cluster

- **`axolotl_configs/`** - Axolotl YAML configurations for different model sizes
  - `axolotl-fft-llama8b-flash-attention-fsdp-v1.yaml` - Llama-3.1-8B, 8× H100
  - `axolotl-fft-llama70b-sdpa-fsdp-v1.yaml` - Llama-3.3-70B, 32× H100 (v1)
  - `axolotl-fft-llama70b-sdpa-fsdp-v2.yaml` - Llama-3.3-70B, 32× H100 (v2, recommended)
  - `axolotl-fft-qwen32b-sdpa-fsdp-v1.yaml` - Qwen2.5-32B, 16× H100
  - `axolotl-fft-qwen32b-flash-attention-fsdp-v1.yaml` - Qwen2.5-32B w/ FA2

- **`Notebooks/`** - Databricks notebooks for training and inference
  - `batch_inference/` - Batch inference examples
    - `audio_transcription_Ray_and_WhisperX/` - WhisperX with Ray on SGC
  - `training_examples/` - Distributed training strategies
    - `axolotl/` - Production LLM training (Axolotl + FSDP)
    - `ddp/` - Simple multi-GPU (model fits in single GPU)
    - `fsdp/` - Native PyTorch FSDP for large models
    - `deepspeed/` - DeepSpeed + LoRA for parameter-efficient training
    - `trl/` - TRL SFTTrainer full fine-tuning (Qwen 32B)
    - `utils/` - Shared utilities (local_dev_utils.py, sgc_logging_utils.py)

- **`docs/`** - Documentation
  - `TRAINING_GUIDE.md` - Complete training guide (FSDP, memory, attention, troubleshooting)
  - `DISTRIBUTED_CONCEPTS.md` - Distributed training concepts (FSDP, barriers, preprocessing)
  - `ENV_VARIABLES_GUIDE.md` - Environment variables reference

- **`sgcli_python_wheel/`** - Pre-built `databricks-serverless-gpu-cli` wheel

### Key Design Decisions

1. **FSDP v1 vs v2**: Use FSDP v1 for production (stable); v2 is 15% faster but needs more tuning. **For 70B models, use v2** (v1 has OOM issues).

2. **Attention backends**: SDPA is default; Flash Attention 2 available but SDPA is ~7% faster on Qwen 32B.

3. **Memory optimizations for 70B models**:
   - `activation_offloading: true` - Offload activations to CPU
   - Liger kernel optimizations (`liger_rope`, `liger_rms_norm`, `liger_glu_activation`, `liger_fused_linear_cross_entropy`)
   - High prefetch: `dataloader_prefetch_factor: 256`, `dataloader_num_workers: 16`

4. **GPU scaling**: 8B → 8× H100, 32B → 16× H100, 70B → 32× H100

### Workflow

1. Configure job in `cli_workflow/sgc_cli_train.yaml`
2. Choose/customize Axolotl config from `axolotl_configs/`
3. Submit: `uv run sgcli run -f cli_workflow/sgc_cli_train.yaml --watch`
4. Configs are uploaded to Unity Catalog volumes automatically

### Key Dependencies

- `databricks-connect` - Local IDE development with Databricks
- `databricks-sdk` - Databricks API client
- `databricks-serverless-gpu-cli` - SGC job submission CLI (from local wheel)
- `mlflow` - Experiment tracking
