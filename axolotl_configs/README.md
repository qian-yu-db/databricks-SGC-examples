# Axolotl Configuration Files

YAML configuration files for Axolotl FSDP training on Databricks Serverless GPU.

## Available Configs

| Config | Model | Params | FSDP | Attention | GPUs |
|--------|-------|--------|------|-----------|------|
| `axolotl-fft-llama8b-flash-attention-fsdp-v1.yaml` | Llama-3.1-8B | 8B | v1 | Flash Attention | 8× H100 |
| `axolotl-fft-llama70b-sdpa-fsdp-v1.yaml` | Llama-3.3-70B | 70B | v1 | SDPA | 32× H100 |
| `axolotl-fft-llama70b-sdpa-fsdp-v2.yaml` | Llama-3.3-70B | 70B | v2 | SDPA | 32× H100 |
| `axolotl-fft-qwen32b-sdpa-fsdp-v1.yaml` | Qwen2.5-32B | 32B | v1 | SDPA | 16× H100 |
| `axolotl-fft-qwen32b-flash-attention-fsdp-v1.yaml` | Qwen2.5-32B | 32B | v1 | Flash Attention 2 | 16× H100 |

## Naming Convention

```
axolotl-fft-{model}-{attention}-fsdp-{version}.yaml
```

- `fft` = Full Fine-Tuning (100% parameters trainable)
- `model` = llama8b, llama70b, qwen32b
- `attention` = sdpa, flash-attention
- `version` = v1 (stable), v2 (experimental)

## Recommended Configs

| Use Case | Config | Notes |
|----------|--------|-------|
| Quick testing | `axolotl-fft-llama8b-flash-attention-fsdp-v1.yaml` | Fast iteration |
| 70B production | `axolotl-fft-llama70b-sdpa-fsdp-v2.yaml` | **Use v2** (v1 has OOM issues) |
| Qwen 32B | `axolotl-fft-qwen32b-sdpa-fsdp-v1.yaml` | SDPA 7.2% faster than FA2 |

## Key Features (70B Golden Configs)

The 70B configs include critical settings for OOM prevention:

```yaml
# CRITICAL: Offload activations to CPU during backward pass
activation_offloading: true

# Triple SDPA config (for SDPA configs)
flash_attention: false
attn_implementation: sdpa
sdpa_attention: true

# Liger kernel optimizations
liger_rope: true
liger_rms_norm: true
liger_glu_activation: true
liger_fused_linear_cross_entropy: true

# Dataloader optimization (2x speedup)
dataloader_num_workers: 16
dataloader_prefetch_factor: 256
```

## FSDP v1 vs v2

| Aspect | FSDP v1 | FSDP v2 |
|--------|---------|---------|
| Stability | High | Medium |
| Speed | Good | ~15% faster |
| Config keys | `fsdp_` prefix | No prefix |
| State dict | FULL_STATE_DICT | SHARDED_STATE_DICT |
| Recommendation | Production | Experimental |

**Note on Llama 70B + FSDP v1**: The v1 config still experiences OOM issues even with `activation_offloading: true`. Use the **FSDP v2 config** (`axolotl-fft-llama70b-sdpa-fsdp-v2.yaml`) for 70B models - it has better memory management with the new DTensor-based sharding.

### Key Config Differences

| FSDP v2 | FSDP v1 |
|---------|---------|
| `fsdp_version: 2` | (omitted) |
| `offload_params` | `fsdp_offload_params` |
| `cpu_ram_efficient_loading` | `fsdp_cpu_ram_efficient_loading` |
| `auto_wrap_policy` | `fsdp_auto_wrap_policy` |
| `activation_checkpointing` | `fsdp_activation_checkpointing` |
| `reshard_after_forward: true` | `fsdp_sharding_strategy: FULL_SHARD` |

## Usage

These configs are uploaded to Unity Catalog and referenced by the training notebooks:

```bash
# Upload via submit_training_job.py
python submit_training_job.py --profile data_force_one
```

The config is uploaded to:
```
/Volumes/{catalog}/{schema}/axolotl_configs/{config_name}.yaml
```

## References

- [Axolotl Documentation](https://docs.axolotl.ai/)
- [Axolotl FSDP + QLoRA](http://docs.axolotl.ai/docs/fsdp_qlora.html)
- [HuggingFace FSDP1 vs FSDP2](https://huggingface.co/docs/accelerate/en/concept_guides/fsdp1_vs_fsdp2)
