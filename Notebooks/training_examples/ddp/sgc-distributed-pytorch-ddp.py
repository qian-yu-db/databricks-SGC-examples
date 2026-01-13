# Databricks notebook source
# MAGIC %md
# MAGIC ## Distributed PyTorch Training with Serverless GPUs and MLflow on Databricks
# MAGIC
# MAGIC This notebook demonstrates distributed training of a simple multilayer perceptron (MLP) neural network using PyTorch's Distributed Data Parallel (DDP) module on Databricks with serverless GPU resources. It includes setup for distributed training, model definition, and a training function that leverages the serverless_gpu API to run across multiple GPUs, logging metrics to MLflow for experiment tracking.

# COMMAND ----------

import serverless_gpu

# COMMAND ----------

# MAGIC %md
# MAGIC ## Launch distributed training with data parallelism using serverless_gpu API
# MAGIC
# MAGIC Distributed Data Parallel (DDP) is a module within Pytorch designed to accelerate the training of deep learning models by distributing the workload across multiple GPUs, potentially on multiple machines.

# COMMAND ----------

# MAGIC %md
# MAGIC ### A simple multilayer perceptron (MLP) neural network with distributed training setup

# COMMAND ----------

import os
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler, TensorDataset
import torch.nn as nn
import torch.optim as optim

def setup():
    dist.init_process_group("nccl")
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))

def cleanup():
    dist.destroy_process_group()

class SimpleMLP(nn.Module):
    def __init__(self, input_dim=10, hidden_dim=64, output_dim=1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, output_dim)
        )

    def forward(self, x):
        return self.net(x)

# COMMAND ----------

# MAGIC %md
# MAGIC ### Training function decorated with `serverless_gpu.distributed`

# COMMAND ----------

from serverless_gpu import distributed
import mlflow

MLFLOW_EXPERIMENT_NAME = "/Users/q.yu@databricks.com/mlflow_experiments/ddp_example_test"
mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)

@distributed(gpus=2, gpu_type='a10', remote=True)
def train(num_epochs=3, batch_size=64) -> None:
    setup()
    rank = dist.get_rank()
    device = torch.device(f"cuda:{int(os.environ['LOCAL_RANK'])}")

    with mlflow.start_run():
        # Model: MLP with hidden layers
        model = SimpleMLP().to(device)
        model = DDP(model, device_ids=[device])

        # Dummy regression dataset
        x = torch.randn(5000, 10)
        y = 3 * x.sum(dim=1, keepdim=True) + torch.randn(5000, 1) * 0.1
        dataset = TensorDataset(x, y)
        sampler = DistributedSampler(dataset)
        dataloader = DataLoader(dataset, sampler=sampler, batch_size=batch_size)

        optimizer = optim.Adam(model.parameters(), lr=0.001)
        loss_fn = nn.MSELoss()

        for epoch in range(num_epochs):
            sampler.set_epoch(epoch)
            model.train()
            total_loss = 0.0
            for step, (xb, yb) in enumerate(dataloader):
                xb, yb = xb.to(device), yb.to(device)
                optimizer.zero_grad()
                loss = loss_fn(model(xb), yb)
                # Log per-step loss metrics to MLflow
                mlflow.log_metric("mse_loss", loss.item(), step=step)
                
                loss.backward()
                optimizer.step()
                total_loss += loss.item() * xb.size(0)

            if rank == 0:
                # Log average loss metrics
                avg_loss = total_loss / len(dataloader.dataset)
                mlflow.log_metric("avg_loss", avg_loss)
                print(f"[Epoch {epoch}] Avg Loss: {avg_loss:.4f}")

            if rank == 0:
                #  Save checkpoint()
                ckpt = {
                    "MODEL_STATE": model.state_dict(),
                    "EPOCHS_RUN": epoch,
                }
                torch.save(ckpt, "/tmp/model.pt")

    cleanup()

train.distributed()

# COMMAND ----------

