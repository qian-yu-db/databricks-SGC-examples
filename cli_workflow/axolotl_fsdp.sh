pip3 install -U packaging setuptools wheel ninja mlflow>=3.6
pip3 install --no-build-isolation axolotl[flash-attn,deepspeed]
pip3 install --force-reinstall --no-cache-dir --no-deps "https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.4.post1/flash_attn-2.7.4.post1+cu12torch2.6cxx11abiFALSE-cp312-cp312-linux_x86_64.whl"

export HF_TOKEN="${HF_TOKEN:-your_huggingface_token}"
export RDZV_ID="llama3-70b-fft-$(date +%s)"
export MLFLOW_ENABLE_SYSTEM_METRICS_LOGGING=true
export MLFLOW_SYSTEM_METRICS_NODE_ID=node_${NODE_RANK}

#axolotl fetch /Workspace/Users/lin.yuan@databricks.com/axolotl/examples
#accelerate launch -m axolotl.cli.train /Workspace/Users/lin.yuan@databricks.com/axolotl/examples/llama-3/lora-1b.yml
#accelerate launch --config_file /Workspace/Users/q.yu@databricks.com/sgc_training/acelerate_config.yaml --machine_rank=$NODE_RANK --main_process_ip $MASTER_ADDR --main_process_port $MASTER_PORT -m axolotl.cli.train /Workspace/Users/q.yu@databricks.com/sgc_training/fft-70b-liger-fsdp_golden.yaml
accelerate launch --config_file /Workspace/Users/q.yu@databricks.com/sgc_training/acelerate_config.yaml --machine_rank=$NODE_RANK --main_process_ip $MASTER_ADDR --main_process_port $MASTER_PORT -m axolotl.cli.train /Workspace/Users/q.yu@databricks.com/sgc_training/fft-70b-liger-fsdp_v1_golden.yaml
#accelerate launch --config_file /Workspace/Users/lin.yuan@databricks.com/TravelersSGC/accelerate_config.yaml --machine_rank=$NODE_RANK --num_machines 2 --num_processes 16 --main_process_ip $MASTER_ADDR --main_process_port $MASTER_PORT -m axolotl.cli.train /Workspace/Users/q.yu@databricks.com/sgc_training/fft-70b-liger-fsdp_v2.yaml
#accelerate launch --config_file /Workspace/Users/q.yu@databricks.com/sgc_training/accelerate_config.yaml --machine_rank=$NODE_RANK --num_machines 2 --num_processes 16 --main_process_ip $MASTER_ADDR --main_process_port $MASTER_PORT -m axolotl.cli.train /Volumes/renesas_scraped/temp/axolotl_configs/fft-70b-liger-fsdp_v2.yaml