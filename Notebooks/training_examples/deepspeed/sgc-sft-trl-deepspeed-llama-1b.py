# Databricks notebook source
# MAGIC %md
# MAGIC # Distributed TRL SFT Training with Serverless GPU
# MAGIC
# MAGIC This notebook demonstrates how to use Databricks Serverless GPU to run supervised fine-tuning (SFT) using the Transformers Reinforcement Learning (TRL) library with DeepSpeed ZeRO Stage 3 optimization on a single node A10 GPU.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Set up environment and install dependencies

# COMMAND ----------

# MAGIC %md
# MAGIC ### Import `serverless_gpu`
# MAGIC
# MAGIC `serverless_gpu` is a Python library that enables seamless execution of GPU workloads directly from Databricks notebooks. To learn more, see the [Serverless GPU API documentation](https://api-docs.databricks.com/python/serverless_gpu/index.html).
# MAGIC

# COMMAND ----------

import serverless_gpu

# COMMAND ----------

# MAGIC %md
# MAGIC ### Install dependencies

# COMMAND ----------

# MAGIC %pip install trl
# MAGIC %pip install transformers
# MAGIC %pip install datasets
# MAGIC %pip install accelerate
# MAGIC %pip install deepspeed>=0.15.4
# MAGIC %pip install peft
# MAGIC %pip install hf_transfer

# COMMAND ----------

# MAGIC %restart_python

# COMMAND ----------

# MAGIC %md
# MAGIC ## Configure environment variables

# COMMAND ----------

import os
import json
import tempfile
import torch
import mlflow
from serverless_gpu import distributed
from huggingface_hub import constants
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from trl import SFTTrainer, SFTConfig, ModelConfig, ScriptArguments, setup_chat_format
from peft import LoraConfig, get_peft_model, PeftModel

# Configure Databricks credentials
os.environ['DATABRICKS_HOST'] = dbutils.notebook.entry_point.getDbutils().notebook().getContext().browserHostName().get()
os.environ['DATABRICKS_TOKEN'] = dbutils.notebook.entry_point.getDbutils().notebook().getContext().apiToken().get()

# Get HuggingFace token and username
hf_token = dbutils.secrets.get(scope='qyu_soft', key='hugging-face-hub-token')
username = spark.sql("SELECT current_user()").collect()[0][0]

# TO DO update the Unity Catalog and volumes path
UC_CATALOG = "renesas_scraped"
UC_SCHEMA = "temp"
UC_MODEL_NAME = "sft_peft_llama_3_2_1b_instruct"
ENDPOINT_NAME = "sft_peft_llama_3_2_1b_instruct"

REGISTERED_MODEL_NAME = f"{UC_CATALOG}.{UC_SCHEMA}.{UC_MODEL_NAME}"
UC_VOLUME_PATH = f"/Volumes/{UC_CATALOG}/{UC_SCHEMA}/{UC_MODEL_NAME}"
FINE_TUNED_MODEL_PATH = f"{UC_VOLUME_PATH}/fine-tuned-peft-model"
MLFLOW_EXPERIMENT_NAME = f"/Users/{username}/mlflow_experiments/trl-sft-peft-example"  # TO DO update MLflow experiment name as needed

# Create the Unity Catalog volume if it doesn't exist
spark.sql(f"CREATE VOLUME IF NOT EXISTS {UC_CATALOG}.{UC_SCHEMA}.{UC_MODEL_NAME}")

# Create the MLflow experiment if it doesn't exist
experiment_info = mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)

print(f"👤 Username: {username}")
print("🔑 HuggingFace token configured")
print(f"🔍 MLflow experiment: {experiment_info.experiment_id}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## DeepSpeed configuration
# MAGIC
# MAGIC Create DeepSpeed ZeRO Stage 3 configuration for single node A10 training

# COMMAND ----------

def create_deepspeed_config():
    """Create DeepSpeed ZeRO Stage 3 configuration for single node A10 training."""
    
    deepspeed_config = {
        "fp16": {
            "enabled": False
        },
        "bf16": {
            "enabled": True
        },
        "zero_optimization": {
            "stage": 3,
            "offload_optimizer": {
                "device": "none"
            },
            "offload_param": {
                "device": "none"
            },
            "overlap_comm": True,
            "contiguous_gradients": True,
            "sub_group_size": 1e9,
            "reduce_bucket_size": "auto",
            "stage3_prefetch_bucket_size": "auto",
            "stage3_param_persistence_threshold": "auto",
            "stage3_max_live_parameters": 1e9,
            "stage3_max_reuse_distance": 1e9,
            "stage3_gather_16bit_weights_on_model_save": True
        },
        "gradient_accumulation_steps": "auto",
        "gradient_clipping": "auto",
        "steps_per_print": 2000,
        "train_batch_size": "auto",
        "train_micro_batch_size_per_gpu": "auto",
        "wall_clock_breakdown": False
    }
    
    return deepspeed_config


# Create DeepSpeed configuration
deepspeed_config = create_deepspeed_config()
print("⚙️  DeepSpeed ZeRO Stage 3 configuration created")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Training configuration
# MAGIC
# MAGIC Define training parameters for SFT with LoRA

# COMMAND ----------

def create_training_config():
    """Create training configuration for TRL SFT with LoRA."""
    
    # Model and dataset configuration (not part of TrainingArguments)
    model_config = {
        "model_name": "meta-llama/Llama-3.2-1B-Instruct",  # Small Llama model for A10
        "dataset_name": "trl-lib/Capybara"
    }
    
    # Training arguments that will be passed directly to TrainingArguments
    training_args_config = {
        "output_dir": UC_VOLUME_PATH,
        "per_device_train_batch_size": 2,
        "per_device_eval_batch_size": 2,
        "gradient_accumulation_steps": 4,
        "learning_rate": 2e-4,
        "max_steps": 500,   # TO DO remove when fine-tuning on full dataset. Demo purposes only.
        # "num_train_epochs": 1, # TO DO update to >= 1 when fine-tuning on full dataset
        "logging_steps": 10,
        "save_steps": 500,
        "eval_steps": 500,
        "eval_strategy": "steps",
        "warmup_steps": 10,
        "lr_scheduler_type": "cosine",
        "gradient_checkpointing": True,
        "fp16": False,
        "bf16": True,
        "optim": "adamw_torch",
        "remove_unused_columns": False,
        "run_name": f"llama-sft-peft-{username}",
        "report_to": "mlflow",
        "save_total_limit": 2,
        "load_best_model_at_end": True,
        "metric_for_best_model": "eval_loss",
        "greater_is_better": False,
    }
    
    # LoRA configuration
    lora_config = {
        "r": 16,
        "lora_alpha": 32,
        "target_modules": ["q_proj", "v_proj", "k_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        "lora_dropout": 0.1,
        "bias": "none",
        "task_type": "CAUSAL_LM"
    }
    
    return model_config, training_args_config, lora_config

# Create training configuration
model_config, training_args_config, lora_config = create_training_config()

print("📊 Training Configuration:")
print(f"  🤖 Model: {model_config['model_name']}")
print(f"  📚 Dataset: {model_config['dataset_name']}")
print(f"  🎯 Batch size: {training_args_config['per_device_train_batch_size']}")
print(f"  📈 Learning rate: {training_args_config['learning_rate']}")
print(f"  🧠 LoRA rank: {lora_config['r']}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Distributed training function
# MAGIC
# MAGIC Use the serverless GPU distributed decorator to run TRL SFT training on A10 GPU

# COMMAND ----------

os.environ['LAUNCH_CMD'] = 'python -m  accelerate.commands.launch --num_processes={gpus} --num_machines={nodes} --main_process_ip={master_addr} --main_process_port={master_port} --log_dir={log_dir} --machine_rank={node_rank}'

@distributed(
    gpus=1,
    gpu_type='A10',
    remote=True,  # Set to False to run locally, True for remote GPUs
)
def run_distributed_trl_sft():
    """
    Distributed TRL SFT training function using serverless GPU.
    
    This function will be executed on the A10 GPU with DeepSpeed optimization.
    """
    
    # Set up environment variables for remote jobs
    import os
    import tempfile
    import json
    from huggingface_hub import constants
    from datasets import load_dataset
    from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments
    from trl import SFTTrainer, setup_chat_format
    from peft import LoraConfig, get_peft_model
    
    # HuggingFace configuration
    os.environ["HUGGING_FACE_HUB_TOKEN"] = hf_token
    os.environ['HF_TOKEN'] = hf_token
    constants.HF_HUB_ENABLE_HF_TRANSFER = True

    # MLflow configuration
    os.environ["HF_MLFLOW_LOG_ARTIFACTS"] = "TRUE"  # enable MLflow logging of artifacts
    os.environ["MLFLOW_EXPERIMENT_NAME"] = MLFLOW_EXPERIMENT_NAME
    
    # Set up temporary directories
    temp_dir = tempfile.mkdtemp()
    os.environ['TMPDIR'] = temp_dir
    
    print("🚀 Starting TRL SFT training on A10 GPU...")
    
    try:
        # Load tokenizer and model
        print(f"📥 Loading model: {model_config['model_name']}")
        tokenizer = AutoTokenizer.from_pretrained(model_config['model_name'])
        
        # Add pad token if not present
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        
        model = AutoModelForCausalLM.from_pretrained(
            model_config['model_name'],
            torch_dtype="auto"
        )
        
        # Setup chat template if the model doesn't have one
        # This is crucial for conversational AI models and TRL SFTTrainer
        if tokenizer.chat_template is None:
            print("🗨️  Setting up chat template...")
            model, tokenizer = setup_chat_format(model, tokenizer, format="chatml")
        
        # Configure LoRA
        print("🔧 Setting up LoRA configuration...")
        peft_config = LoraConfig(**lora_config)
        
        # Load dataset
        print(f"📚 Loading dataset: {model_config['dataset_name']}")
        dataset = load_dataset(model_config['dataset_name'])
        
        # Create temporary DeepSpeed config file
        deepspeed_config_path = os.path.join(temp_dir, "deepspeed_config.json")
        with open(deepspeed_config_path, "w") as f:
            json.dump(deepspeed_config, f, indent=2)
        
        # Training arguments - dynamically pass all config parameters
        training_args = TrainingArguments(
            **training_args_config,
            deepspeed=deepspeed_config_path,  # Override deepspeed with the config file path
        )
        
        # Initialize SFT Trainer
        print("🏋️ Initializing SFT Trainer with DeepSpeed...")
        trainer = SFTTrainer(
            model=model,
            args=training_args,
            train_dataset=dataset["train"],
            eval_dataset=dataset["test"] if "test" in dataset else None,
            processing_class=tokenizer,
            peft_config=peft_config
        )
        
        # Start training
        print("🎯 Starting training...")
        trainer.train()
        
        # Save the model
        print("💾 Saving trained model...")
        trainer.save_model()
        
        # Get training results
        train_results = trainer.state.log_history
        final_loss = train_results[-1].get('train_loss', 'N/A') if train_results else 'N/A'
        
        print("✅ Training completed successfully!")
        print(f"📊 Final training loss: {final_loss}")
        
        return {
            "status": "success",
            "final_loss": final_loss,
            "output_dir": training_args_config['output_dir'],
            "model_name": model_config['model_name']
        }
        
    except Exception as e:
        print(f"❌ Training failed: {e}")
        import traceback
        traceback.print_exc()
        return {
            "status": "failed",
            "error": str(e)
        }

# COMMAND ----------

# MAGIC %md
# MAGIC ## Execute distributed training
# MAGIC
# MAGIC Run the distributed TRL SFT training function

# COMMAND ----------

# MAGIC %md
# MAGIC ### Check GPU availability

# COMMAND ----------

# MAGIC %sh nvidia-smi

# COMMAND ----------

# MAGIC %md
# MAGIC ### Start distributed training

# COMMAND ----------

# Execute the distributed training
results = run_distributed_trl_sft.distributed()

print("🏁 Training execution completed!")
print(f"📊 Results: {results}")

if results and results[0].get('status') == 'success':
    print("✅ Training completed successfully!")
    print(f"💾 Model saved to: {results[0].get('output_dir', 'N/A')}")
    print(f"📈 Final loss: {results[0].get('final_loss', 'N/A')}")
else:
    print("❌ Training failed!")
    if results and 'error' in results:
        print(f"🔍 Error: {results['error']}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## (Optional) Save model and test inference 
# MAGIC

# COMMAND ----------

def save_and_load_trained_model():
    """Load the trained model from the Unity Catalog volume."""

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel

    # Load base model and tokenizer
    base_model = AutoModelForCausalLM.from_pretrained(
        model_config['model_name'],
        torch_dtype=torch.bfloat16,
        token=hf_token,
        trust_remote_code=True,
        device_map="auto"
    )
    tokenizer = AutoTokenizer.from_pretrained(model_config['model_name'], token=hf_token, trust_remote_code=True)

    # Load LoRA weights
    model = PeftModel.from_pretrained(base_model, training_args_config['output_dir'])

    # Merge LoRA weights into base model
    model = model.merge_and_unload()

    # Save the merged model
    model.save_pretrained(FINE_TUNED_MODEL_PATH)
    tokenizer.save_pretrained(FINE_TUNED_MODEL_PATH)

    # Return the merged model and tokenizer
    return model, tokenizer

def test_trained_model(model, tokenizer):
    """Test the trained model with simple inference."""
    
    try:
        import torch
        # Test prompt
        # Create a conversation following the schema
        conversation = [
            {
                "content": "What is machine learning?",
                "role": "user"
            }
        ]
        
        # Convert conversation to chat format
        prompt = ""
        for message in conversation:
            if message["role"] == "user":
                prompt += f"### User: {message['content']}\n### Response:"
            else:
                prompt += f" {message['content']}\n\n"
        
        # Tokenize
        inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
        
        # Generate
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=500,
                temperature=0.7,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id
            )
        
        # Decode
        response = tokenizer.decode(outputs[0], skip_special_tokens=True)
        print("🤖 Model Response:")
        print(response)
        return response
        
    except Exception as e:
        print(f"❌ Model testing failed: {e}")

# Save and load the trained model
model, tokenizer = save_and_load_trained_model()

# Test the trained model
response = test_trained_model(model, tokenizer)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Log the model to the MLflow
# MAGIC

# COMMAND ----------

# search for latest run logged to our experiment
runs = mlflow.search_runs(experiment_ids=[experiment_info.experiment_id], order_by=["start_time DESC"], max_results=1)
latest_run = runs.iloc[0] if not runs.empty else None
run_id = latest_run.run_id

mlflow.set_registry_uri("databricks-uc")

# log the model to mlflow using the latest run id and register to Unity Catalog
with mlflow.start_run(run_id=run_id) as run:
    components = {
        "model": model,
        "tokenizer": tokenizer
    }
    logged_model = mlflow.transformers.log_model(
        transformers_model=components,
        artifact_path="model",
        task="llm/v1/chat",
        input_example={
            "messages": [
                {"role": "user", "content": "What is machine learning?"}
            ]
        },
        registered_model_name=REGISTERED_MODEL_NAME
        )
    print(f"🔍 Model logged to: {logged_model}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## (Optional) Create and serve the registered model to a provisioned throughput endpoint 

# COMMAND ----------

import requests
import json

# Get the API endpoint and token for the current notebook context
API_ROOT = dbutils.notebook.entry_point.getDbutils().notebook().getContext().apiUrl().get()
API_TOKEN = dbutils.notebook.entry_point.getDbutils().notebook().getContext().apiToken().get()

model_version = logged_model.registered_model_version

headers = {"Context-Type": "text/json", "Authorization": f"Bearer {API_TOKEN}"}

optimizable_info = requests.get(
  url=f"{API_ROOT}/api/2.0/serving-endpoints/get-model-optimization-info/{REGISTERED_MODEL_NAME}/{model_version}",
  headers=headers).json()

print(optimizable_info)

if 'optimizable' not in optimizable_info or not optimizable_info['optimizable']:
   raise ValueError("Model is not eligible for provisioned throughput")

chunk_size = optimizable_info['throughput_chunk_size']

# Minimum desired provisioned throughput
min_provisioned_throughput = 0

# Maximum desired provisioned throughput
max_provisioned_throughput = 2 * chunk_size

print(f"🔍 Chunk size: {chunk_size}")
print(f"🔍 Minimum provisioned throughput: {min_provisioned_throughput}")
print(f"🔍 Maximum provisioned throughput: {max_provisioned_throughput}")

# Send the POST request to create the serving endpoint
data = {
    "name": ENDPOINT_NAME,
    "config": {
        "served_entities": [
            {
                "entity_name": REGISTERED_MODEL_NAME,
                "entity_version": model_version,
                "min_provisioned_throughput": min_provisioned_throughput,
                "max_provisioned_throughput": max_provisioned_throughput,
            }
        ]
    },
}

response = requests.post(
    url=f"{API_ROOT}/api/2.0/serving-endpoints", json=data, headers=headers
)

print(json.dumps(response.json(), indent=4))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Run inference on the provisioned throughput endpoint once it is available (takes up to 10-15 minutes)
# MAGIC

# COMMAND ----------

from databricks.sdk import WorkspaceClient

w = WorkspaceClient()
openai_client = w.serving_endpoints.get_open_ai_client()

response = openai_client.chat.completions.create(
    model=ENDPOINT_NAME,
    messages=[
      {
        "role": "system",
        "content": "You are a helpful assistant."
      },
      {
        "role": "user",
        "content": "What is a mixture of experts model?",
      }
    ],
    max_tokens=256
)
print(response)