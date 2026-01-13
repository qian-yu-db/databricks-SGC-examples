"""
SGC Workflow Utilities

Comprehensive utilities for Databricks serverless GPU training workflows, including:
- System information printing
- GPU memory tracking and profiling
- nvidia-smi integration
- Distributed training helpers

Usage:
    from sgc_utils import (
        print_system_info,
        MemoryTracker,
        print_gpu_memory,
        print_nvidia_smi
    )

    # System info
    print_system_info()

    # Simple memory tracking
    print_gpu_memory("After model load")

    # Comprehensive memory tracking
    tracker = MemoryTracker()
    tracker.start()
    # ... training code ...
    tracker.log("After step 5")
    tracker.summary()
"""

import os
import sys
import subprocess
import torch
import torch.distributed as dist
from typing import Optional, Dict, List
from dataclasses import dataclass
from datetime import datetime


# ============================================================================
# SYSTEM INFORMATION UTILITIES
# ============================================================================

def print_system_info():
    """
    Print comprehensive system information report

    Includes:
    - Environment variables
    - Installed Python packages
    - GPU information (nvidia-smi)
    """
    print_section("# SYSTEM INFORMATION REPORT")
    print_environment_variables()
    print_installed_packages()
    print_nvidia_smi()
    print_section("# END OF REPORT")


def print_section(title):
    """Print a formatted section header"""
    print("\n" + "="*80)
    print(f" {title}")
    print("="*80 + "\n")


def print_environment_variables():
    """Print important environment variables"""
    print_section("ENVIRONMENT VARIABLES")

    # Print important variables first
    important_vars = [
        'RANK', 'WORLD_SIZE', 'LOCAL_RANK', 'LOCAL_WORLD_SIZE',
        'MASTER_ADDR', 'MASTER_PORT', 'NCCL_DEBUG',
        'CUDA_VISIBLE_DEVICES', 'HF_TOKEN',
        'DATABRICKS_USE_RESERVED_GPU_POOL',
        'DATABRICKS_INTERNAL_MAX_H100_ALLOWED_PER_NOTEBOOK'
    ]

    print("Important Variables:")
    print("-" * 80)
    for var in important_vars:
        value = os.environ.get(var, 'Not set')
        if var == 'HF_TOKEN' and value != 'Not set':
            value = '***REDACTED***'
        print(f"{var}={value}")

    print("\nAll Environment Variables:")
    print("-" * 80)
    for key, value in sorted(os.environ.items()):
        # Redact sensitive information
        if any(sensitive in key.upper() for sensitive in ['TOKEN', 'KEY', 'SECRET', 'PASSWORD']):
            value = '***REDACTED***'
        print(f"{key}={value}")


def print_installed_packages():
    """Print installed Python packages with versions"""
    print_section("INSTALLED PYTHON PACKAGES")

    # Print key packages first
    key_packages = [
        'torch', 'transformers', 'accelerate', 'axolotl', 'trl',
        'flash-attn', 'peft', 'bitsandbytes', 'datasets'
    ]

    print("Key Packages:")
    print("-" * 80)
    for pkg in key_packages:
        try:
            result = subprocess.run(
                [sys.executable, '-m', 'pip', 'show', pkg],
                capture_output=True,
                text=True,
                check=False
            )
            if result.returncode == 0:
                lines = result.stdout.split('\n')
                for line in lines:
                    if line.startswith('Version:'):
                        version = line.split(':')[1].strip()
                        print(f"{pkg:30s} {version}")
                        break
            else:
                print(f"{pkg:30s} Not installed")
        except:
            print(f"{pkg:30s} Error checking")

    print("\nAll Packages:")
    print("-" * 80)
    try:
        result = subprocess.run(
            [sys.executable, '-m', 'pip', 'list'],
            capture_output=True,
            text=True,
            check=True
        )
        print(result.stdout)
    except subprocess.CalledProcessError as e:
        print(f"Error getting package list: {e}")
        print(e.stderr)


def print_nvidia_smi(format: str = 'full'):
    """
    Print nvidia-smi output

    Args:
        format: 'full' for complete output, 'summary' for table format
    """
    print_section("NVIDIA-SMI OUTPUT")

    try:
        if format == 'summary':
            # Compact table format
            result = subprocess.run(
                ['nvidia-smi', '--query-gpu=index,name,memory.used,memory.total,utilization.gpu',
                 '--format=csv,noheader,nounits'],
                capture_output=True,
                text=True,
                timeout=5,
                check=True
            )

            print(f"{'GPU':<5} {'Name':<25} {'Mem Used':>10} {'Mem Total':>10} {'GPU %':>8}")
            print("-" * 80)
            for line in result.stdout.strip().split('\n'):
                parts = [p.strip() for p in line.split(',')]
                if len(parts) >= 5:
                    gpu, name, used, total, util = parts[:5]
                    print(f"{gpu:<5} {name:<25} {used:>8} MB {total:>8} MB {util:>7} %")
        else:
            # Full output
            result = subprocess.run(
                ['nvidia-smi'],
                capture_output=True,
                text=True,
                timeout=5,
                check=True
            )
            print(result.stdout)

    except FileNotFoundError:
        print("nvidia-smi not found. NVIDIA drivers may not be installed.")
    except subprocess.TimeoutExpired:
        print("nvidia-smi timed out")
    except subprocess.CalledProcessError as e:
        print(f"Error running nvidia-smi: {e}")
        print(e.stderr)


# ============================================================================
# MEMORY TRACKING UTILITIES
# ============================================================================

@dataclass
class MemorySnapshot:
    """Single memory measurement snapshot"""
    timestamp: str
    label: str
    rank: int
    gpu_id: int
    allocated_gb: float
    reserved_gb: float
    peak_allocated_gb: float
    free_gb: float
    total_gb: float
    utilization_pct: float


class MemoryTracker:
    """Track GPU memory usage throughout training"""

    def __init__(self, rank: Optional[int] = None, enabled: bool = True):
        """
        Args:
            rank: Process rank (auto-detected if None)
            enabled: Enable tracking (disable for ranks > 0 to reduce noise)
        """
        self.rank = rank if rank is not None else int(os.environ.get("RANK", 0))
        self.enabled = enabled and (self.rank == 0)  # Only track on rank 0
        self.snapshots: List[MemorySnapshot] = []
        self.start_time = None

        if self.enabled and not torch.cuda.is_available():
            print("⚠️  Warning: CUDA not available, memory tracking disabled")
            self.enabled = False

    def start(self):
        """Start tracking (resets peak memory stats)"""
        if self.enabled:
            torch.cuda.reset_peak_memory_stats()
            self.start_time = datetime.now()
            self.log("Start")

    def log(self, label: str, verbose: bool = True) -> Optional[MemorySnapshot]:
        """
        Log current memory state

        Args:
            label: Description of this measurement point
            verbose: Print to console

        Returns:
            MemorySnapshot or None if disabled
        """
        if not self.enabled:
            return None

        snapshot = self._capture_snapshot(label)
        self.snapshots.append(snapshot)

        if verbose:
            self._print_snapshot(snapshot)

        return snapshot

    def _capture_snapshot(self, label: str) -> MemorySnapshot:
        """Capture current memory state"""
        gpu_id = torch.cuda.current_device()

        # PyTorch memory stats
        allocated = torch.cuda.memory_allocated(gpu_id) / 1024**3
        reserved = torch.cuda.memory_reserved(gpu_id) / 1024**3
        peak_allocated = torch.cuda.max_memory_allocated(gpu_id) / 1024**3

        # Total GPU memory
        total = torch.cuda.get_device_properties(gpu_id).total_memory / 1024**3
        free = total - allocated
        utilization = (allocated / total) * 100

        return MemorySnapshot(
            timestamp=datetime.now().isoformat(),
            label=label,
            rank=self.rank,
            gpu_id=gpu_id,
            allocated_gb=allocated,
            reserved_gb=reserved,
            peak_allocated_gb=peak_allocated,
            free_gb=free,
            total_gb=total,
            utilization_pct=utilization
        )

    def _print_snapshot(self, snapshot: MemorySnapshot):
        """Print snapshot to console"""
        print(f"\n{'='*70}")
        print(f"GPU Memory: {snapshot.label}")
        print(f"{'='*70}")
        print(f"Rank: {snapshot.rank} | GPU: {snapshot.gpu_id} | Time: {snapshot.timestamp}")
        print(f"Allocated:      {snapshot.allocated_gb:8.2f} GB")
        print(f"Reserved:       {snapshot.reserved_gb:8.2f} GB")
        print(f"Peak Allocated: {snapshot.peak_allocated_gb:8.2f} GB")
        print(f"Free:           {snapshot.free_gb:8.2f} GB")
        print(f"Total:          {snapshot.total_gb:8.2f} GB")
        print(f"Utilization:    {snapshot.utilization_pct:8.1f} %")
        print(f"{'='*70}\n")

    def summary(self) -> Dict:
        """Print summary of all measurements"""
        if not self.enabled or not self.snapshots:
            return {}

        print(f"\n{'='*70}")
        print(f"MEMORY TRACKING SUMMARY")
        print(f"{'='*70}")
        print(f"Total snapshots: {len(self.snapshots)}")

        if self.start_time:
            duration = (datetime.now() - self.start_time).total_seconds()
            print(f"Tracking duration: {duration:.1f} seconds ({duration/60:.1f} minutes)")

        print(f"\n{'Label':<30} {'Allocated':>12} {'Peak':>12} {'Utilization':>12}")
        print(f"{'-'*70}")

        for snapshot in self.snapshots:
            print(f"{snapshot.label:<30} "
                  f"{snapshot.allocated_gb:>10.2f} GB "
                  f"{snapshot.peak_allocated_gb:>10.2f} GB "
                  f"{snapshot.utilization_pct:>10.1f} %")

        # Peak usage
        peak_snapshot = max(self.snapshots, key=lambda s: s.peak_allocated_gb)
        print(f"\n{'-'*70}")
        print(f"Peak Memory Usage: {peak_snapshot.peak_allocated_gb:.2f} GB "
              f"at '{peak_snapshot.label}'")
        print(f"{'='*70}\n")

        return {
            "num_snapshots": len(self.snapshots),
            "peak_allocated_gb": peak_snapshot.peak_allocated_gb,
            "peak_label": peak_snapshot.label,
            "snapshots": self.snapshots
        }

    def reset_peak(self):
        """Reset peak memory statistics"""
        if self.enabled:
            torch.cuda.reset_peak_memory_stats()


def print_gpu_memory(
    label: str = "Current",
    rank: Optional[int] = None,
    all_gpus: bool = False
):
    """
    Simple function to print GPU memory usage

    Args:
        label: Description
        rank: Process rank (auto-detected if None)
        all_gpus: Print stats for all GPUs (default: current GPU only)
    """
    rank = rank if rank is not None else int(os.environ.get("RANK", 0))

    # Only print from rank 0 to avoid clutter
    if rank != 0:
        return

    if not torch.cuda.is_available():
        print("⚠️  CUDA not available")
        return

    print(f"\n{'='*70}")
    print(f"GPU Memory: {label}")
    print(f"{'='*70}")

    if all_gpus:
        gpu_range = range(torch.cuda.device_count())
    else:
        gpu_range = [torch.cuda.current_device()]

    for gpu_id in gpu_range:
        allocated = torch.cuda.memory_allocated(gpu_id) / 1024**3
        reserved = torch.cuda.memory_reserved(gpu_id) / 1024**3
        peak = torch.cuda.max_memory_allocated(gpu_id) / 1024**3
        total = torch.cuda.get_device_properties(gpu_id).total_memory / 1024**3
        free = total - allocated
        util = (allocated / total) * 100

        print(f"\nGPU {gpu_id}:")
        print(f"  Allocated:      {allocated:8.2f} GB ({util:5.1f}%)")
        print(f"  Reserved:       {reserved:8.2f} GB")
        print(f"  Peak Allocated: {peak:8.2f} GB")
        print(f"  Free:           {free:8.2f} GB")
        print(f"  Total:          {total:8.2f} GB")

    print(f"{'='*70}\n")


def log_memory_snapshot(
    filepath: str,
    label: str,
    rank: Optional[int] = None,
    include_nvidia_smi: bool = False
):
    """
    Log memory snapshot to file

    Args:
        filepath: Path to log file
        label: Description of this measurement
        rank: Process rank (auto-detected if None)
        include_nvidia_smi: Include nvidia-smi output
    """
    rank = rank if rank is not None else int(os.environ.get("RANK", 0))

    if rank != 0:
        return

    with open(filepath, 'a') as f:
        f.write(f"\n{'='*70}\n")
        f.write(f"Memory Snapshot: {label}\n")
        f.write(f"Timestamp: {datetime.now().isoformat()}\n")
        f.write(f"{'='*70}\n\n")

        if torch.cuda.is_available():
            gpu_id = torch.cuda.current_device()
            allocated = torch.cuda.memory_allocated(gpu_id) / 1024**3
            reserved = torch.cuda.memory_reserved(gpu_id) / 1024**3
            peak = torch.cuda.max_memory_allocated(gpu_id) / 1024**3
            total = torch.cuda.get_device_properties(gpu_id).total_memory / 1024**3

            f.write(f"GPU {gpu_id}:\n")
            f.write(f"  Allocated:      {allocated:.2f} GB\n")
            f.write(f"  Reserved:       {reserved:.2f} GB\n")
            f.write(f"  Peak Allocated: {peak:.2f} GB\n")
            f.write(f"  Total:          {total:.2f} GB\n")
            f.write(f"  Free:           {total - allocated:.2f} GB\n")
            f.write(f"  Utilization:    {(allocated/total)*100:.1f} %\n")

        if include_nvidia_smi:
            f.write(f"\nnvidia-smi output:\n")
            try:
                result = subprocess.run(
                    ['nvidia-smi'],
                    capture_output=True,
                    text=True,
                    timeout=5
                )
                f.write(result.stdout)
            except:
                f.write("nvidia-smi not available\n")

        f.write(f"\n{'='*70}\n\n")


def compare_memory_usage(
    label1: str,
    snapshot1: MemorySnapshot,
    label2: str,
    snapshot2: MemorySnapshot
):
    """
    Compare two memory snapshots

    Args:
        label1: Label for first snapshot
        snapshot1: First snapshot
        label2: Label for second snapshot
        snapshot2: Second snapshot
    """
    print(f"\n{'='*70}")
    print(f"MEMORY COMPARISON: {label1} vs {label2}")
    print(f"{'='*70}")

    diff_allocated = snapshot2.allocated_gb - snapshot1.allocated_gb
    diff_peak = snapshot2.peak_allocated_gb - snapshot1.peak_allocated_gb
    diff_util = snapshot2.utilization_pct - snapshot1.utilization_pct

    print(f"\n{'Metric':<25} {label1:>15} {label2:>15} {'Difference':>15}")
    print(f"{'-'*70}")
    print(f"{'Allocated':<25} {snapshot1.allocated_gb:>13.2f} GB {snapshot2.allocated_gb:>13.2f} GB "
          f"{diff_allocated:>+13.2f} GB")
    print(f"{'Peak Allocated':<25} {snapshot1.peak_allocated_gb:>13.2f} GB {snapshot2.peak_allocated_gb:>13.2f} GB "
          f"{diff_peak:>+13.2f} GB")
    print(f"{'Utilization':<25} {snapshot1.utilization_pct:>13.1f} % {snapshot2.utilization_pct:>13.1f} % "
          f"{diff_util:>+13.1f} %")

    print(f"\n{'='*70}\n")


# ============================================================================
# EXAMPLE USAGE AND TESTING
# ============================================================================

if __name__ == "__main__":
    print("SGC Utils Test")

    # Test system info
    print("\n" + "="*80)
    print("Testing System Info Functions")
    print("="*80)

    print_section("Environment Variables (Important Only)")
    important_vars = ['RANK', 'WORLD_SIZE', 'CUDA_VISIBLE_DEVICES']
    for var in important_vars:
        value = os.environ.get(var, 'Not set')
        print(f"{var}={value}")

    print_nvidia_smi(format='summary')

    # Test memory tracking
    if torch.cuda.is_available():
        print("\n" + "="*80)
        print("Testing Memory Tracking Functions")
        print("="*80)

        # Test simple print
        print_gpu_memory("Test 1: Simple Print")

        # Test tracker
        tracker = MemoryTracker()
        tracker.start()

        # Allocate some memory
        x = torch.randn(1000, 1000, 1000, device='cuda')
        tracker.log("After allocation")

        del x
        torch.cuda.empty_cache()
        tracker.log("After deletion")

        tracker.summary()
    else:
        print("\nCUDA not available - skipping memory tests")
