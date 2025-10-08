# src/config.py
# This file contains all the configuration variables for the project.

import os
import torch

# !! IMPORTANT !!
# UPDATE THIS PATH to the root directory of your dataset on your new machine.
BASE_DATA_PATH = "./data/MSR-VTT"

# --- Paths ---
VIDEO_DIR = os.path.join(BASE_DATA_PATH, "TrainValVideo")
ANNOTATIONS_PATH = os.path.join(BASE_DATA_PATH, "train_val_annotation/train_val_videodatainfo.json")

# --- Model Saving & Loading ---
CHECKPOINT_DIR = "checkpoints"
MODEL_SAVE_PATH = os.path.join(CHECKPOINT_DIR, "vjepa_finetuned.pth")

# --- Model & Training Parameters ---
VIDEO_ENCODER_MODEL = "facebook/vjepa2-vitl-fpc64-256"
TEXT_ENCODER_MODEL = "openai/clip-vit-base-patch32"

# NEW: Define the dimension of the shared embedding space
PROJECTION_DIM = 768

BATCH_SIZE = 2
NUM_FRAMES = 32
NUM_EPOCHS = 10
LEARNING_RATE = 1e-5

SIMILARITY_THRESHOLD = 0.25 

# --- Device Configuration ---
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
NUM_WORKERS = 2