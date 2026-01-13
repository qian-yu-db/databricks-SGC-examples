# Databricks notebook source
# MAGIC %md
# MAGIC # WhisperX with Ray on Databricks Serverless GPU Clusters
# MAGIC
# MAGIC - User A10 Cluster of SGC
# MAGIC - Serverles GPU Env version: 3
# MAGIC - Additional Packges Requirements Compare to Ray on Spark:
# MAGIC   - `ffmpeg`
# MAGIC   - `ray>=2.49.1`

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Install Required Libraries

# COMMAND ----------

# MAGIC %pip install ffmpeg-binaries==1.0.1
# MAGIC %pip install pyannote.audio>=3.3.2
# MAGIC %pip install faster-whisper==1.1.0
# MAGIC %pip install whisperx==3.3.1
# MAGIC %pip install torch==2.3.1 torchvision==0.18.1 torchaudio==2.3.1 --index-url https://download.pytorch.org/whl/cu121 --force-reinstall
# MAGIC %pip install ray==2.49.1
# MAGIC %pip install numpy==1.26.4
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Configurations

# COMMAND ----------

import yaml

with open("config.yaml", "r") as f:
    config = yaml.safe_load(f)

CATALOG = config["catalog"]
SCHEMA = config["schema"]
VOLUME = config["volume"]
AUDIO_FILE_PATH = config["audio_file_path"]
MODEL_PATH  = config["model_path"]
DIARIZAZE_MODEL = config["diarize_model"]
ALIGNMENT_MODEL_PATH = config["alignment_model_path"]
COMPUTE_TYPE = config["compute_type"]

TRANSCRIPTION_RESULTS = f"{CATALOG}.{SCHEMA}.ray_transcription_whisperx_sgc"
OUTPUT_PATH = f"/Volumes/{CATALOG}/{SCHEMA}/{VOLUME}/transcriptions"
HF_TOKEN = dbutils.secrets.get(scope='LLM_tokens_qyu', key='huggingface')

# Display configuration summary
print("=" * 60)
print("CONFIGURATION SUMMARY")
print("=" * 60)
print(f"\nUnity Catalog:")
print(f"   Catalog:            {CATALOG}")
print(f"   Schema:             {SCHEMA}")
print(f"   Volume:             {VOLUME}")
print(f"\nFile Paths:")
print(f"   Audio files:        {AUDIO_FILE_PATH}")
print(f"   Model path:         {MODEL_PATH}")
print(f"\nModels:")
print(f"   Diarization:        {DIARIZAZE_MODEL}")
print(f"   Alignment:          {ALIGNMENT_MODEL_PATH}")
print(f"   Compute type:       {COMPUTE_TYPE}")
print(f"\nOutput Tables:")
print(f"   Results table:      {TRANSCRIPTION_RESULTS}")
print(f"   Output path:        {OUTPUT_PATH}")
print("=" * 60)

# COMMAND ----------

dbutils.widgets.text("reset", "false")

# COMMAND ----------

# Determine if we should reset (full reprocess) or run incrementally
reset = dbutils.widgets.get("reset") == "true"

if reset:
    print("RESET MODE: Dropping existing transcription results table...")
    spark.sql(f"DROP TABLE IF EXISTS {TRANSCRIPTION_RESULTS}")
    print(f"   Table '{TRANSCRIPTION_RESULTS}' dropped. All files will be reprocessed.")
else:
    print("INCREMENTAL MODE: Will only process new/unprocessed audio files.")
    print(f"   Existing results in '{TRANSCRIPTION_RESULTS}' will be preserved.")

# COMMAND ----------

# MAGIC %md
# MAGIC ##3. Define Utility functions 
# MAGIC
# MAGIC #### print ray resources
# MAGIC
# MAGIC **Purpose**: Utility function to inspect Ray cluster resources and debug distributed setups
# MAGIC
# MAGIC * `print_ray_resources()`: Reports cluster resources and node details
# MAGIC * Shows GPU allocation per node with specific GPU IDs
# MAGIC * Graceful error handling for debugging

# COMMAND ----------

import json
import ray

def print_ray_resources():
    try:
        cluster_resources = ray.cluster_resources()
        print(f"Ray Cluster Resources: {json.dumps(cluster_resources, indent=2)}")

        nodes = ray.nodes()
        print(f"\nDetected {len(nodes)} Ray nodes:")
        for node in nodes:
            node_id = node.get("NodeID", "N/A")
            ip_address = node.get("NodeManagerAddress", "N/A")
            resources = node.get("Resources", {})
            num_gpus_ray = resources.get("GPU", 0.0) # GPU resource is typically a float

            print(f"  Node ID: {node_id}, IP: {ip_address}")
            print(f"    Ray-reported GPUs: {int(num_gpus_ray)}") # Convert float to int for display
            if "GPU" in resources and num_gpus_ray > 0:
                # If specific GPU IDs are reported, show them
                gpu_ids_on_node = [k for k, v in resources.items() if k.startswith("GPU_ID_")]
                if gpu_ids_on_node:
                    print(f"    Specific GPU IDs detected by Ray: {', '.join(gpu_ids_on_node)}")
            else:
                print(f"    No GPUs reported by Ray for this node.")

    except Exception as e:
        print(f"An error occurred while querying Ray cluster resources: {e}")

print_ray_resources()

# COMMAND ----------

# MAGIC %md
# MAGIC #### Discover Audio Files (with Incremental Processing)
# MAGIC
# MAGIC **Purpose**: data incrementality - only unprocessed files are selected for transcription.
# MAGIC
# MAGIC **Key Functions**:
# MAGIC The `get_audio_files_incremental()` function:
# MAGIC 1. Scans the Unity Catalog Volume for all audio files
# MAGIC 2. Queries the transcription results table to find already-processed files
# MAGIC 3. Returns only the files that haven't been successfully processed yet
# MAGIC 4. Optionally reprocesses files that failed in previous runs

# COMMAND ----------

from typing import Dict, List, Any
from pathlib import Path
from pyspark.sql import functions as F


def get_audio_files_from_volume(
    volume_path: str,
    extensions: List[str] = [".mp3", ".wav", ".m4a", ".flac"]
) -> List[str]:
    """
    Get all audio files from a Unity Catalog Volume (no filtering).

    Args:
        volume_path: Path to the Unity Catalog Volume
        extensions: List of audio file extensions to include

    Returns:
        List of all audio file paths in the volume
    """
    audio_files = []
    volume_path_obj = Path(volume_path)

    if not volume_path_obj.exists():
        raise ValueError(f"Volume path does not exist: {volume_path}")

    for ext in extensions:
        audio_files.extend([str(p) for p in volume_path_obj.glob(f"**/*{ext}")])

    return audio_files


def get_audio_files_incremental(
    volume_path: str,
    transcription_table: str,
    extensions: List[str] = [".mp3", ".wav", ".m4a", ".flac"],
    reprocess_failed: bool = True
) -> List[str]:
    """
    Get only unprocessed audio files by comparing against the transcription results table.

    This function implements data incrementality by:
    1. Scanning all audio files in the volume
    2. Querying the existing transcription table for processed files
    3. Returning only files that need processing

    Args:
        volume_path: Path to the Unity Catalog Volume containing audio files
        transcription_table: Fully qualified name of the Delta table with transcription results
        extensions: List of audio file extensions to include
        reprocess_failed: If True, reprocess files that failed in previous runs

    Returns:
        List of audio file paths that need to be processed
    """
    print("=" * 60)
    print("INCREMENTAL FILE DISCOVERY")
    print("=" * 60)

    # Step 1: Get all audio files from volume
    all_audio_files = get_audio_files_from_volume(volume_path, extensions)
    total_files = len(all_audio_files)
    print(f"\nTotal audio files in volume: {total_files}")

    if total_files == 0:
        print("No audio files found in volume!")
        return []

    # Step 2: Create DataFrame of all files for comparison
    all_files_df = spark.createDataFrame(
        [(f,) for f in all_audio_files],
        ["file_path"]
    )

    # Step 3: Check if transcription table exists and get processed files
    if spark.catalog.tableExists(transcription_table):
        print(f"\nChecking existing results in: {transcription_table}")

        # Parse the JSON results column to extract file paths and success status
        # The 'results' column contains JSON like: {"file": "...", "success": true/false, ...}
        processed_df = (
            spark.table(transcription_table)
            .select(
                F.get_json_object(F.col("results"), "$.file").alias("file_path"),
                F.get_json_object(F.col("results"), "$.success").cast("boolean").alias("success")
            )
        )

        # Count processed files by status
        total_processed = processed_df.count()
        successful_count = processed_df.filter(F.col("success") == True).count()
        failed_count = total_processed - successful_count

        print(f"   Successfully processed: {successful_count}")
        print(f"   Failed previously:      {failed_count}")

        # Determine which files to exclude from processing
        if reprocess_failed:
            # Only exclude successfully processed files (retry failed ones)
            exclude_df = processed_df.filter(F.col("success") == True).select("file_path")
            print(f"\nReprocess failed files: ENABLED")
        else:
            # Exclude all processed files (successful and failed)
            exclude_df = processed_df.select("file_path")
            print(f"\nReprocess failed files: DISABLED")

        # Step 4: Anti-join to find unprocessed files
        unprocessed_df = all_files_df.join(
            exclude_df,
            on="file_path",
            how="left_anti"
        )

        unprocessed_files = [row.file_path for row in unprocessed_df.collect()]
    else:
        # Table doesn't exist yet - this is the first run
        print(f"\nTranscription table does not exist yet (first run)")
        print(f"   Table will be created: {transcription_table}")
        unprocessed_files = all_audio_files

    # Step 5: Summary
    skipped_count = total_files - len(unprocessed_files)
    print(f"\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"   Total files in volume:    {total_files}")
    print(f"   Skipping (already done):  {skipped_count}")
    print(f"   Files to process:         {len(unprocessed_files)}")
    print("=" * 60)

    return unprocessed_files

# COMMAND ----------

# MAGIC %md
# MAGIC ### Estimate the number of A10 GPU needed to complete the workload
# MAGIC
# MAGIC - Rough estimation based on per task runtime, expected SLA, and overhead buffer
# MAGIC

# COMMAND ----------

import math

def calculate_gpu_requirements(
    num_files: int,
    processing_time_per_file: float,
    target_completion_time: float,
    num_gpus_per_task: float = 1.0,
    overhead_buffer: float = 0.10
) -> dict:
    """
    Calculate required GPU cluster size for WhisperX batch processing.
    
    Parameters:
    -----------
    num_files : int
        Total number of audio files to process
    processing_time_per_file : float
        Time (in minutes) to process one file on one GPU
    target_completion_time : float
        Desired completion time (in minutes) for all files
    num_gpus_per_task : float
        Fractional GPU allocation per task (e.g., 0.5, 0.8, 1.0)
    overhead_buffer : float
        Additional buffer percentage for overhead (e.g., 0.15 for 15%)
    
    Returns:
    --------
    dict : Contains physical GPUs needed, effective task slots, and utilization metrics
    """
    # Calculate total processing time needed
    total_processing_time = num_files * processing_time_per_file
    
    # Calculate effective task slots needed (without buffer)
    effective_slots_needed = total_processing_time / target_completion_time
    
    # Apply overhead buffer
    effective_slots_with_buffer = effective_slots_needed * (1 + overhead_buffer)
    
    # Calculate physical GPUs needed
    physical_gpus_needed = math.ceil(effective_slots_with_buffer * num_gpus_per_task)
    
    # Calculate actual effective slots available
    actual_effective_slots = physical_gpus_needed / num_gpus_per_task
    
    # Calculate expected completion time
    expected_completion_time = total_processing_time / actual_effective_slots
    
    # Calculate GPU utilization
    gpu_utilization = (effective_slots_needed * num_gpus_per_task) / physical_gpus_needed
    
    return {
        'physical_gpus_needed': physical_gpus_needed,
        'effective_task_slots': int(actual_effective_slots),
        'expected_completion_time_mins': round(expected_completion_time, 2),
        'gpu_utilization_percent': round(gpu_utilization * 100, 2),
        'total_processing_time_mins': total_processing_time,
        'tasks_per_gpu': round(1 / num_gpus_per_task, 2)
    }

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Config Job Parameters

# COMMAND ----------

import datetime

# Generate unique run ID to prevent Parquet overwrites
run_id = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
output_path_run = f"{OUTPUT_PATH}/run_{run_id}"

print(f"Run ID: {run_id}")
print(f"Output path: {output_path_run}")

# COMMAND ----------

# MAGIC %md
# MAGIC ### How to estimate GPU count?
# MAGIC
# MAGIC - set per task duration which is model and audio length dependent
# MAGIC - set target total job SLA
# MAGIC - set num gpus per task
# MAGIC   - For transcription only, use 0.5 or 1
# MAGIC   - For diarization + transcription use 1 
# MAGIC - overhead buffer is optional

# COMMAND ----------

AUDIO_PATHS = get_audio_files_incremental(
    volume_path=AUDIO_FILE_PATH,
    transcription_table=TRANSCRIPTION_RESULTS,
    reprocess_failed=True  # Set to False to skip failed files too
)

est = calculate_gpu_requirements(
    num_files=len(AUDIO_PATHS),
    processing_time_per_file=3,  # minutes
    target_completion_time=30,   # minutes
    num_gpus_per_task=0.5,       # 0.5 GPU per task
    overhead_buffer=0.1          # 10% buffer
)

print("GPU Cluster Requirements:")
print(f"Physical GPUs needed: {est['physical_gpus_needed']}")
print(f"Effective task slots: {est['effective_task_slots']}")
print(f"Expected completion time: {est['expected_completion_time_mins']} mins")
print(f"GPU utilization: {est['gpu_utilization_percent']}%")


# Configuration parameters
CONFIG = {
    # WhisperX model configuration
    "model_path": MODEL_PATH,
    "compute_type": "int8",
    "batch_size": 16,
    "device": "cuda",
    "enable_diarization": False,
    "gpu_per_task": 0.5,

    # audio file path
    "audio_paths": AUDIO_PATHS,
    "effective_task_slots": est['effective_task_slots'],

    # Output configuration - use unique run path
    "output_path": output_path_run,

    # Speaker diarization
    "diarization_model": DIARIZAZE_MODEL,
}

print(f"Total audio files: {len(CONFIG['audio_paths'])}")
print(f"Task slots: {CONFIG['effective_task_slots']}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Define whisperX task runner

# COMMAND ----------

class TaskRunner:
    def run():

        import ray
        from ray import tune
        from ray.util.multiprocessing import Pool
        import whisperx
        import torch
        import os
        import json
        from typing import Dict, List, Any
        import gc
        import pandas as pd
        from pyannote.audio import Pipeline
        import whisperx

        # Print ray resources
        print_ray_resources()

        class WhisperXProcessor:
            """
            Ray Data callable class for processing audio files with WhisperX.
            Designed to work with map_batches() API.
            """
            
            def __init__(self, config: Dict[str, Any], hf_token: str = None):
                """
                Initialize the WhisperX processor with models.
                This runs once per actor when the actor is created.
                
                Args:
                    config: Configuration dictionary with model settings
                """
                self.config = config
                self.device = config.get("device", "cuda" if torch.cuda.is_available() else "cpu")
                self.compute_type = config.get("compute_type", "float16")
                
                # Load Whisper model
                print(f"[Actor {self.device}] Loading Whisper model: {config.get('model_path')}")
                import whisperx
                self.model = whisperx.load_model(
                    config.get("model_path"),
                    self.device,
                    compute_type=self.compute_type
                )
                
                # Initialize alignment model (loaded lazily per language)
                self.align_model = None
                self.align_metadata = None
                self.current_language = None
                
                # Initialize diarization model if enabled
                self.diarize_model = None
                if self.config.get("enable_diarization", True):
                    if HF_TOKEN:
                        print(f"[Actor {self.device}] Loading diarization model...")
                        from whisperx.diarize import DiarizationPipeline
                        self.diarize_model = Pipeline.from_pretrained(
                            self.config.get("diarization_model"),
                            use_auth_token=hf_token
                        ).to(torch.device(self.device))
                    else:
                        print("[Warning] Diarization enabled but no HF token provided")

                    self.align_model, self.align_metadata = whisperx.load_align_model(
                            language_code="en",
                            device=self.device
                        )
                
                print(f"[Actor {self.device}] WhisperX processor initialized successfully")
            
            def __call__(self, batch: Dict[str, List]) -> Dict[str, List]:
                """
                Process a batch of audio files. This is called by Ray Data's map_batches().
                
                Args:
                    batch: Dictionary with 'path' key containing list of audio file paths
                        Example: {"path": ["/path/to/file1.mp3", "/path/to/file2.mp3"]}
                
                Returns:
                    Dictionary with processed results for the batch
                    Example: {
                        "audio_path": [...],
                        "status": [...],
                        "language": [...],
                        "segments": [...],
                        "word_segments": [...]
                    }
                """
                audio_paths = batch["path"]
                
                # Initialize result containers
                results =[]
                
                # Process each audio file in the batch
                for audio_path in audio_paths:
                    try:
                        print(f"[Processing] {audio_path}")
                        
                        # Load audio
                        audio = whisperx.load_audio(audio_path)
                        
                        # Step 1: Transcribe with Whisper (batched internally)
                        result = self.model.transcribe(
                            audio,
                            batch_size=self.config.get("batch_size", 8)
                        )
                        
                        if self.config.get("enable_diarization", True):
                            aligned_result = whisperx.align(
                                result["segments"],
                                self.align_model,
                                self.align_metadata,
                                audio,
                                self.device
                            )
                        
                            diarize_segments = self.diarize_model(audio_path)
                            diarize_df = pd.DataFrame(diarize_segments.itertracks(yield_label=True), columns=['segment', 'label', 'speaker'])
                            diarize_df['start'] = diarize_df['segment'].apply(lambda x: x.start)
                            diarize_df['end'] = diarize_df['segment'].apply(lambda x: x.end)
                            diarize_result = whisperx.assign_word_speakers(diarize_df, aligned_result)
                            transcribed_segments = {"file": audio_path, "transcription": diarize_result["segments"], "success": True}
                            results.append(json.dumps(transcribed_segments))
                        else:
                            transcribed_segments = {"file": audio_path, "transcription": result["segments"], "success": True}
                            results.append(json.dumps(transcribed_segments))
                        
                        # Clean up audio from memory
                        del audio
                        gc.collect()
                        torch.cuda.empty_cache()
                        
                    except Exception as e:
                        print(f"[Error] Failed to process {audio_path}: {str(e)}")
                        # Append error result
                        error_payload = {"file": audio_path, "transcription": None, "success": False}
                        results.append(json.dumps(error_payload))
                
                return {"results": results}
            

        # Check if there are any files to process
        if len(CONFIG['audio_paths']) == 0:
            print("\nAll files have been processed! Nothing to do.")
            print("   Set reset=true to reprocess all files.")
            return  # Early exit - no files to process

        print(f"\nStarting distributed transcription with Ray...")
        print(f"   Files to process: {len(CONFIG['audio_paths'])}")
        print(f"   Batch size per GPU: 2")

        ds = ray.data.from_items([{"path": p} for p in CONFIG['audio_paths']])
        results_ds = ds.map_batches(
            WhisperXProcessor,
            fn_constructor_kwargs={"config": CONFIG, "hf_token": HF_TOKEN},
            batch_size=2,
            num_gpus=CONFIG['gpu_per_task'],
            concurrency=CONFIG['effective_task_slots'],
        )

        # Write results to Parquet (unique path per run)
        print(f"\nWriting results to: {CONFIG['output_path']}")
        results_ds.write_parquet(CONFIG['output_path'])
        print("Ray job completed successfully!")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Launch Ray Job on SGC

# COMMAND ----------

from serverless_gpu.ray import ray_launch 
import os 

@ray_launch(gpus=est['physical_gpus_needed'], gpu_type='a10', remote=True)
def run() -> None:
    runner = TaskRunner.run()

os.environ['RAY_TEMP_DIR'] = '/tmp/ray'

# COMMAND ----------

run.distributed()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Write Results to Delta Table and Verify
# MAGIC
# MAGIC Using MERGE INTO for idempotent writes - prevents duplicates on job restarts.
# MAGIC Results are merged based on file path as the unique key.

# COMMAND ----------

def transcription_result_summary() -> None:
    """Display transcription results summary."""
    # Load and display results
    if spark.catalog.tableExists(TRANSCRIPTION_RESULTS):
        df = spark.table(TRANSCRIPTION_RESULTS)
        total_rows = df.count()

        # Parse JSON to get success/failure counts
        results_summary = (
            df.select(
                F.get_json_object(F.col("results"), "$.success").cast("boolean").alias("success")
            )
            .groupBy("success")
            .count()
            .collect()
        )

        success_count = sum(r["count"] for r in results_summary if r["success"] == True)
        failure_count = sum(r["count"] for r in results_summary if r["success"] == False)

        print("=" * 60)
        print("TRANSCRIPTION RESULTS SUMMARY")
        print("=" * 60)
        print(f"   Total records:      {total_rows}")
        print(f"   Successful:         {success_count}")
        print(f"   Failed:             {failure_count}")
        print(f"   Success rate:       {success_count/total_rows*100:.1f}%" if total_rows > 0 else "   N/A")
        print("=" * 60)
    else:
        print(f"Table does not exist: {TRANSCRIPTION_RESULTS}")

# COMMAND ----------

# Read all Parquet results (from all runs)
df_results = (
    spark.read.parquet(CONFIG['output_path'])
    .withColumn("file_path", F.get_json_object(F.col("results"), "$.file"))
)

print(f"Read {df_results.count()} results from Parquet")

# Create temp view for MERGE operation
df_results.createOrReplaceTempView("new_results")

# COMMAND ----------

print("========= Transcription Result Table Status: Before Merge ============")
transcription_result_summary()

# COMMAND ----------

# Use MERGE INTO for idempotent upsert based on file path
# This prevents duplicates if the same file is processed multiple times
if spark.catalog.tableExists(TRANSCRIPTION_RESULTS):
    print(f"Merging results into existing table: {TRANSCRIPTION_RESULTS}")

    # MERGE using file_path as the unique key
    spark.sql(f"""
        MERGE INTO {TRANSCRIPTION_RESULTS} AS target
        USING (
            SELECT results, file_path
            FROM new_results
        ) AS source
        ON get_json_object(target.results, '$.file') = source.file_path
        WHEN MATCHED THEN
            UPDATE SET target.results = source.results
        WHEN NOT MATCHED THEN
            INSERT (results) VALUES (source.results)
    """)

    print("Merge completed successfully!")
else:
    print(f"Creating new table: {TRANSCRIPTION_RESULTS}")
    df_results.select("results").write.saveAsTable(TRANSCRIPTION_RESULTS)
    print("Table created successfully!")

# COMMAND ----------

print("========= Transcription Result Table Status: After Merge ============")
transcription_result_summary()