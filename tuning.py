#!/usr/bin/env python3
"""
Script to fine-tune Gemini model using Vertex AI.
Picks all configuration from config.py for consistency.
"""

from google.cloud import aiplatform
import time
import json
import vertexai
from vertexai.tuning import sft
from config import *


def fine_tune_gemini_model(
    project_id=None,
    location=None,
    bucket_name=None,
    jsonl_folder=None,
    train_file=None,
    val_file=None,
    source_model=None,
    verbose=True
):
    """
    Fine-tune a Gemini model using Vertex AI.
    
    Args:
        project_id (str, optional): GCP project ID. Defaults to config value.
        location (str, optional): GCP location. Defaults to config value or 'us-central1'.
        bucket_name (str, optional): GCS bucket name. Defaults to config value.
        jsonl_folder (str, optional): JSONL folder path. Defaults to config value.
        train_file (str, optional): Training file name. Defaults to config value.
        val_file (str, optional): Validation file name. Defaults to config value.
        source_model (str, optional): Source model name. Defaults to config value or 'gemini-2.0-flash-001'.
        verbose (bool, optional): Print progress messages. Defaults to True.
    
    Returns:
        dict: Dictionary containing tuning job results with keys:
            - 'tuned_model_name': Name of the tuned model
            - 'endpoint_name': Endpoint name for the tuned model
            - 'experiment': Experiment information
            - 'state': Final state of the job
            - 'resource_name': Resource name of the tuning job
            - 'job': The sft_tuning_job object itself
    
    Raises:
        ImportError: If config.py is missing required variables
        Exception: If fine-tuning job fails
    """
    
    # Import configuration
    try:
        from config import (
            GCS_BUCKET_NAME,
            GCS_PROJECT_ID,
            GCS_JSONL_FOLDER,
            DEFAULT_TRAIN_FILE,
            DEFAULT_VAL_FILE,
        )
    except ImportError:
        print("❌ Error: config.py not found or missing required variables.")
        print("Please ensure config.py contains:")
        print("  - GCS_BUCKET_NAME")
        print("  - GCS_PROJECT_ID")
        print("  - GCS_JSONL_FOLDER")
        print("  - DEFAULT_TRAIN_FILE")
        print("  - DEFAULT_VAL_FILE")
        raise

    # Try to import optional config values with fallbacks
    try:
        from config import GCP_LOCATION
    except ImportError:
        GCP_LOCATION = 'us-central1'
    
    try:
        from config import SOURCE_MODEL
    except ImportError:
        SOURCE_MODEL = 'gemini-2.0-flash-001'

    # ==========================================
    # Configuration with parameter overrides
    # ==========================================
    
    # Use provided parameters or fall back to config values
    PROJECT_ID = project_id or GCS_PROJECT_ID
    LOCATION = location or GCP_LOCATION
    BUCKET_NAME = bucket_name or GCS_BUCKET_NAME
    JSONL_FOLDER = jsonl_folder or GCS_JSONL_FOLDER
    TRAIN_FILE = train_file or DEFAULT_TRAIN_FILE
    VAL_FILE = val_file or DEFAULT_VAL_FILE
    MODEL_NAME = source_model or SOURCE_MODEL
    
    # Build GCS URIs
    train_dataset_gcs = f"gs://{BUCKET_NAME}/{JSONL_FOLDER}/{TRAIN_FILE}"
    val_dataset_gcs = f"gs://{BUCKET_NAME}/{JSONL_FOLDER}/{VAL_FILE}"

    # ==========================================
    # Initialize Vertex AI
    # ==========================================
    
    if verbose:
        print("=" * 70)
        print("🔧 Initializing Vertex AI")
        print("=" * 70)
        print(f"   Project ID:  {PROJECT_ID}")
        print(f"   Location:    {LOCATION}")
        print(f"   Bucket:      {BUCKET_NAME}")
        print(f"   Model:       {MODEL_NAME}")
        print(f"   Train data:  {train_dataset_gcs}")
        print(f"   Val data:    {val_dataset_gcs}")
        print("=" * 70)

    aiplatform.init(project=PROJECT_ID, location=LOCATION)
    vertexai.init(project=PROJECT_ID, location=LOCATION)

    # ==========================================
    # Create Fine-Tuning Job
    # ==========================================

    if verbose:
        print("\n🚀 Starting supervised fine-tuning job...")

    try:
        sft_tuning_job = sft.train(
            source_model=MODEL_NAME,
            train_dataset=train_dataset_gcs,
            validation_dataset=val_dataset_gcs,
        )

        if verbose:
            print(f"\n✅ Job created successfully!")
            print(f"   Resource name: {sft_tuning_job.resource_name}")
            print(f"   Initial state: {sft_tuning_job.state}")

        # ==========================================
        # Monitor Job Progress
        # ==========================================

        if verbose:
            print("\n⏳ Monitoring job progress...")
            print("   (This may take 30-60 minutes depending on dataset size)")
            print("-" * 70)

        iteration = 0
        while not sft_tuning_job.has_ended:
            time.sleep(60)
            sft_tuning_job.refresh()
            iteration += 1
            if verbose:
                print(f"   [{iteration} min] State: {sft_tuning_job.state}")

        # ==========================================
        # Job Completion
        # ==========================================

        if verbose:
            print("\n" + "=" * 70)
            print("✅ Training completed!")
            print("=" * 70)
            print(f"   📦 Tuned model name: {sft_tuning_job.tuned_model_name}")
            print(f"   🔗 Endpoint name:    {sft_tuning_job.tuned_model_endpoint_name}")
            print(f"   🧪 Experiment:       {sft_tuning_job.experiment}")
            print(f"   📊 Final state:      {sft_tuning_job.state}")
            print("=" * 70)

        # Return results as a dictionary
        return {
                'tuned_model_name': sft_tuning_job.tuned_model_name,
                'endpoint_name': sft_tuning_job.tuned_model_endpoint_name,
                'experiment': str(sft_tuning_job.experiment),  # Convert to string
                'state': str(sft_tuning_job.state),
                'resource_name': sft_tuning_job.resource_name,
                # Remove 'job' or convert it:
                'job_info': {
                    'name': sft_tuning_job.resource_name,
                    'state': str(sft_tuning_job.state),
                    'has_ended': sft_tuning_job.has_ended
                }
            }

    except Exception as e:
        if verbose:
            print(f"\n❌ Error during fine-tuning: {str(e)}")
            print("\n🔍 Troubleshooting:")
            print("   1. Verify JSONL files exist at:")
            print(f"      {train_dataset_gcs}")
            print(f"      {val_dataset_gcs}")
            print("   2. Check that files are valid JSONL format")
            print("   3. Ensure you have proper GCP permissions")
            print("   4. Verify the model name is correct")
        raise

def run_fine_tuning():

    result = fine_tune_gemini_model()

    with open("model_output.json","w") as f:
        json.dump(result, f, indent=2, default=str)

    return result
# if __name__ == "__main__":
#     run_fine_tuning()

