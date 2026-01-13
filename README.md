# Databricks SGC Examples 

**GPU distributed training and Batch Inference with Databricks Serverless GPU**

---

## What Is SGC?

Databricks Serverless GPU compute is part of the Serverless compute offering. Serverless GPU compute is specialized for custom single and multi-node deep learning workloads. You can use serverless GPU compute to train and fine-tune custom models using your favorite frameworks and get state-of-the-art efficiency, performance, and quality.

Review [Databricks SGC Document](https://docs.databricks.com/aws/en/compute/serverless/gpu) for details

---

## SGC Python API

* [API Document](https://api-docs.databricks.com/python/serverless_gpu/index.html)
* [Notebook Examples](./Notebooks/)


## SGC CLI

This product has not yet completed its security review; use it at your own risk

### Command

| Command | Description |
|---------|-------------|
| `sgcli run -f <file> [--watch]` | Submit job from YAML spec |
| `sgcli run -f <file> --set KEY=VALUE` | Submit with parameter overrides |
| `sgcli status <run_id>` | Check job status |
| `sgcli logs <run_id>` | View job logs |
| `sgcli cancel <run_id>` | Cancel a running job |

### How It Works with Axolotl Example

1. **Configure job** in `cli_workflow/sgc_cli_train.yaml`
2. **Choose Axolotl config** from `axolotl_configs/`
3. **Submit job** via `sgcli run`
4. **Monitor** with `--watch` flag or `sgcli status/logs`