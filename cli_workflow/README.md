# CLI Workflow

Run Databricks Serverless GPU jobs from the command line using `sgcli`.

## Prerequisites

The `sgcli` tool is installed from the wheel in `../sgcli_python_wheel/`:

```bash
# Already installed via pyproject.toml dependency
uv sync
```

## Quick Start

```bash
# Submit a job
sgcli run -f sgc_cli_train.yaml

# Submit and watch logs until completion
sgcli run -f sgc_cli_train.yaml --watch

# Check job status
sgcli status <run_id>

# View job logs
sgcli logs <run_id>

# Cancel a job
sgcli cancel <run_id>
```

## CLI Commands

### `sgcli run`

Submit a job run from a YAML spec.

```bash
sgcli run -f <file> [--watch] [--set KEY=VALUE]
```

| Option | Description |
|--------|-------------|
| `-f, --file FILE` | Path to the YAML spec (required) |
| `--watch` | Monitor job and stream logs until completion |
| `--set KEY=VALUE` | Override parameter(s) in YAML (repeatable) |

**Examples:**

```bash
# Basic run
sgcli run -f sgc_cli_train.yaml

# Run with live log streaming
sgcli run -f sgc_cli_train.yaml --watch

# Override parameters
sgcli run -f sgc_cli_train.yaml --set gpus=32 --set gpu_type=A100
```

### `sgcli status`

Show the status of a specific run.

```bash
sgcli status <run_id> [--watch]
```

| Option | Description |
|--------|-------------|
| `run_id` | Run ID to describe (required) |
| `--watch` | Poll until terminal state |

**Examples:**

```bash
# Check status once
sgcli status 388840544681214

# Poll until job completes
sgcli status 388840544681214 --watch
```

### `sgcli logs`

Stream or view logs from a run.

```bash
sgcli logs <run_id>
```

| Option | Description |
|--------|-------------|
| `run_id` | Run ID to get logs from (required) |

**Example:**

```bash
sgcli logs 388840544681214
```

### `sgcli cancel`

Cancel a specific run.

```bash
sgcli cancel <run_id>
```

| Option | Description |
|--------|-------------|
| `run_id` | Run ID to cancel (required) |

**Example:**

```bash
sgcli cancel 388840544681214
```

## YAML Configuration

### `sgc_cli_train.yaml`

```yaml
experiment_name: sgc_cli_train_test

environment:
  env_variables:
    # Add environment variables here

compute:
  gpus: 16
  gpu_type: H100
  gpu_node_pool_id: "e3a5e1c0-0032-4421-9d8b-6973cec7b614"

bash_script: axolotl_fsdp.sh

repo_snapshot:
  local_repo_path: /Users/q.yu/workspace/developments/sgc_recipes/cli_workflow
  remote_volume: /Volumes/renesas_scraped/temp/repo_tar_balls

max_retries: 0

parameters:
  run_name: sgc_cli_train_test
```

### Configuration Options

| Field | Description |
|-------|-------------|
| `experiment_name` | Name for the MLflow experiment |
| `environment.env_variables` | Environment variables to set |
| `compute.gpus` | Number of GPUs (1, 2, 4, 8, 16, 32) |
| `compute.gpu_type` | GPU type (H100, A100, A10) |
| `compute.gpu_node_pool_id` | Specific GPU node pool ID |
| `bash_script` | Shell script to execute on the cluster |
| `repo_snapshot.local_repo_path` | Local directory to snapshot |
| `repo_snapshot.remote_volume` | Unity Catalog volume for storing snapshot |
| `max_retries` | Number of retry attempts on failure |
| `parameters` | Custom parameters passed to the job |

## Bash Script

### `axolotl_fsdp.sh`

The script that runs on the Databricks cluster:

```bash
# Install dependencies
pip3 install -U packaging setuptools wheel ninja mlflow>=3.6
pip3 install --no-build-isolation axolotl[flash-attn,deepspeed]
pip3 install --force-reinstall --no-cache-dir --no-deps "flash_attn wheel URL"

# Set environment variables
export HF_TOKEN="your_token"
export RDZV_ID="llama3-70b-fft-$(date +%s)"
export MLFLOW_ENABLE_SYSTEM_METRICS_LOGGING=true

# Run training with accelerate
accelerate launch \
  --config_file /path/to/accelerate_config.yaml \
  --machine_rank=$NODE_RANK \
  --main_process_ip $MASTER_ADDR \
  --main_process_port $MASTER_PORT \
  -m axolotl.cli.train /path/to/axolotl_config.yaml
```

## Workflow

1. **Create YAML config** - Define compute, environment, and script
2. **Submit job** - `sgcli run -f config.yaml`
3. **Monitor** - Use `--watch` or `sgcli status <id>`
4. **View logs** - `sgcli logs <id>`
5. **Cancel if needed** - `sgcli cancel <id>`

## Files

| File | Description |
|------|-------------|
| `sgc_cli_train.yaml` | Job configuration for Axolotl FSDP training |
| `axolotl_fsdp.sh` | Bash script executed on the cluster |
| `README.md` | This file |

## Related

- `../axolotl_configs/` - Axolotl YAML configurations
- `../sgcli_python_wheel/` - CLI tool wheel package
- `../Notebooks/` - Databricks notebook examples
