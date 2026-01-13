# Databricks notebook source
# MAGIC %md
# MAGIC # Distributed training using PyTorch FSDP2 with 10M transformer model
# MAGIC
# MAGIC This notebook demonstrates distributed training of a Transformer model using PyTorch's Fully Sharded Data Parallel (FSDP) module on Databricks with serverless GPU compute. It includes setup for distributed training, model definition, and a training function that leverages the [serverless GPU distributed training API](https://api-docs.databricks.com/python/serverless_gpu/index.html) to run across multiple GPUs, logging metrics to MLflow for experiment tracking.

# COMMAND ----------

# MAGIC %md
# MAGIC ### Synthetic datasets 
# MAGIC
# MAGIC This notebook uses synthetic datasets to keep the notebook self-contained. You can also use your own datasets.

# COMMAND ----------

import torch
import torch.nn as nn
import torch.optim as optim
import torch.distributed as dist
from torch.distributed._composable.fsdp import fully_shard
from torch.utils.data import Dataset, DataLoader, DistributedSampler
import numpy as np
import os
import time

def setup():
    """Initialize the distributed training process group"""
    # Check if we're in a distributed environment
    if 'RANK' in os.environ and 'WORLD_SIZE' in os.environ:
        rank = int(os.environ['RANK'])
        world_size = int(os.environ['WORLD_SIZE'])
        local_rank = int(os.environ.get('LOCAL_RANK', 0))
    else:
        # Fallback for single GPU
        rank = 0
        world_size = 1
        local_rank = 0

    # Initialize process group
    if world_size > 1:
        if not dist.is_initialized():
            dist.init_process_group(backend='nccl', rank=rank, world_size=world_size)

    # Set device
    if torch.cuda.is_available():
        device = torch.device(f'cuda:{local_rank}')
        torch.cuda.set_device(device)
    else:
        device = torch.device('cpu')

    return rank, world_size, device

def cleanup():
    """Clean up the distributed training process group"""
    if dist.is_initialized():
        dist.destroy_process_group()

class SyntheticDataset(Dataset):
    """Simple synthetic dataset for demo purposes"""
    def __init__(self, size=10000, input_dim=512, num_classes=10):
        self.size = size
        self.input_dim = input_dim
        self.num_classes = num_classes

        # Generate synthetic data
        np.random.seed(42)  # For reproducible results
        self.data = torch.randn(size, input_dim)
        # Create labels with some pattern
        self.labels = torch.randint(0, num_classes, (size,))

    def __len__(self):
        return self.size

    def __getitem__(self, idx):
        return self.data[idx], self.labels[idx]


# COMMAND ----------

# MAGIC %md
# MAGIC ### Prepare models 
# MAGIC
# MAGIC FSDP is designed for LLMs with more than 7 billion parameters. 
# MAGIC
# MAGIC This notebook demonstrates as a proof-of-concept distributed training using FSDP on a transformer model with 10 million parameters and shards the model across two A10 GPUs.

# COMMAND ----------

class TransformerBlock(nn.Module):
    """Simple transformer block for testing FSDP2"""
    def __init__(self, dim=512, num_heads=8, mlp_ratio=4):
        super().__init__()
        self.attention = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)

        mlp_dim = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_dim),
            nn.GELU(),
            nn.Linear(mlp_dim, dim),
        )

    def forward(self, x):
        # Self-attention
        attn_out, _ = self.attention(x, x, x)
        x = self.norm1(x + attn_out)

        # MLP
        mlp_out = self.mlp(x)
        x = self.norm2(x + mlp_out)

        return x

class SimpleTransformer(nn.Module):
    """Simple transformer model for classification with FSDP2"""
    def __init__(self, input_dim=512, num_layers=4, num_classes=10):
        super().__init__()
        self.input_projection = nn.Linear(input_dim, input_dim)
        self.layers = nn.ModuleList([
            TransformerBlock(dim=input_dim) for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(input_dim)
        self.classifier = nn.Linear(input_dim, num_classes)

    def forward(self, x):
        # Add sequence dimension for transformer
        x = x.unsqueeze(1)  # [batch, 1, input_dim]

        x = self.input_projection(x)

        for layer in self.layers:
            x = layer(x)

        x = self.norm(x)
        # Global average pooling
        x = x.mean(dim=1)  # [batch, input_dim]

        return self.classifier(x)

def apply_fsdp2(model, world_size):
    """Apply FSDP2 to the model"""
    if world_size > 1:
        print("Applying FSDP2 to model layers...")
        # Apply FSDP2 to each transformer layer
        for i, layer in enumerate(model.layers):
            fully_shard(layer)
            print(f"Applied FSDP2 to layer {i}")

        # Apply FSDP2 to the entire model
        fully_shard(model)
        print("Applied FSDP2 to entire model")
    else:
        print("Single GPU detected, skipping FSDP2 setup")

    return model

# COMMAND ----------

# MAGIC %md
# MAGIC ### Launch training on multiple GPU nodes remotely 
# MAGIC
# MAGIC To use the serverless GPU distributed training API, wrap the training pipeline under the `distributed` decorator. 

# COMMAND ----------

from serverless_gpu import distributed
from serverless_gpu.compute import GPUType

@distributed(gpus=2, remote=True, gpu_type=GPUType.A10)
def run_fsdp2_training():
    """
    Self-contained FSDP2 training demo using PyTorch 2.0+
    Trains a simple neural network on synthetic data using FSDP2
    """
    def main_training():
        """Main training function"""
        print("Starting FSDP2 Training Demo...")

        # Setup distributed training
        rank, world_size, device = setup()

        print(f"Rank: {rank}, World Size: {world_size}, Device: {device}")
        print(f"PyTorch version: {torch.__version__}")
        print(f"CUDA available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"CUDA device count: {torch.cuda.device_count()}")
            print(f"Current CUDA device: {torch.cuda.current_device()}")

        # Create dataset and data loader
        dataset = SyntheticDataset(size=10000, input_dim=512, num_classes=10)

        # Use DistributedSampler if we have multiple processes
        if world_size > 1:
            sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank)
            shuffle = False
        else:
            sampler = None
            shuffle = True

        dataloader = DataLoader(
            dataset,
            batch_size=32,
            shuffle=shuffle,
            sampler=sampler,
            num_workers=2,
            pin_memory=True
        )

        # Create model
        model = SimpleTransformer(input_dim=512, num_layers=4, num_classes=10).to(device)

        # Apply FSDP2
        model = apply_fsdp2(model, world_size)

        print(f"Model created and moved to device: {device}")
        if rank == 0:
            print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

        # Loss function and optimizer
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)

        # Training loop
        num_epochs = 5
        loss_history = []

        print(f"Training for {num_epochs} epochs...")

        for epoch in range(num_epochs):
            if sampler:
                sampler.set_epoch(epoch)

            model.train()
            total_loss = 0.0
            num_batches = 0

            epoch_start_time = time.time()

            for batch_idx, (data, target) in enumerate(dataloader):
                data, target = data.to(device), target.to(device)

                # Zero gradients
                optimizer.zero_grad()

                # Forward pass
                output = model(data)
                loss = criterion(output, target)

                # Backward pass
                loss.backward()

                # Update weights
                optimizer.step()

                total_loss += loss.item()
                num_batches += 1

                if batch_idx % 50 == 0 and rank == 0:
                    print(f'Epoch {epoch+1}/{num_epochs}, Batch {batch_idx}, Loss: {loss.item():.6f}')

            # Calculate average loss for this epoch
            avg_loss = total_loss / num_batches
            loss_history.append(avg_loss)

            epoch_time = time.time() - epoch_start_time

            if rank == 0:
                print(f'Epoch {epoch+1}/{num_epochs} completed in {epoch_time:.2f}s. Average Loss: {avg_loss:.6f}')

        # Verify loss is decreasing
        if rank == 0:
            print("\n=== FSDP2 Training Results ===")
            print("Loss history:")
            for i, loss in enumerate(loss_history):
                print(f"Epoch {i+1}: {loss:.6f}")

            # Check if loss is generally decreasing
            initial_loss = loss_history[0]
            final_loss = loss_history[-1]
            loss_reduction = ((initial_loss - final_loss) / initial_loss) * 100

            print(f"\nInitial Loss: {initial_loss:.6f}")
            print(f"Final Loss: {final_loss:.6f}")
            print(f"Loss Reduction: {loss_reduction:.2f}%")

            if final_loss < initial_loss:
                print("✅ SUCCESS: FSDP2 training is working! Loss is decreasing.")
            else:
                print("❌ WARNING: Loss did not decrease. Check training configuration.")

            print(f"\nFSDP2 training completed successfully on {world_size} GPU(s)")

        # Cleanup
        cleanup()

        return {
            'initial_loss': loss_history[0] if loss_history else None,
            'final_loss': loss_history[-1] if loss_history else None,
            'loss_history': loss_history,
            'world_size': world_size,
            'device': str(device),
            'fsdp2_enabled': world_size > 1
        }

    # Run the training
    return main_training()

# COMMAND ----------

print("Starting FSDP2 Demo on Databricks Serverless GPU...")
result = run_fsdp2_training.distributed()
print("FSDP2 Demo completed!")
print(f"Training Results: {result}")