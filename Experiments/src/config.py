# src/config.py

import os
import torch

# --- Paths ---
BASE_DATA_PATH = "/home/csebtp/Surya-Home/Main/data/MSR-VTT"
VIDEO_DIR = os.path.join(BASE_DATA_PATH, "TrainValVideo")
ANNOTATIONS_PATH = os.path.join(BASE_DATA_PATH, "train_val_annotation/train_val_videodatainfo.json")
CHECKPOINT_DIR = "checkpoints"

# --- Pre-computation & Model Paths ---
VIDEO_ENCODER_MODEL = "facebook/vjepa2-vitl-fpc64-256"
TEXT_ENCODER_MODEL = "openai/clip-vit-base-patch32"
EMBEDDINGS_SAVE_PATH = os.path.join(CHECKPOINT_DIR, "embeddings.pth")

# --- PKN Mapper Architecture & Training ---
MAPPER_SAVE_PATH = os.path.join(CHECKPOINT_DIR, "pkn_mapper.pth")
NUM_CONTROL_POINTS = 64
RBF_GAMMA = 1.0
PROJECTION_DIM = 768

# --- Training Parameters ---
NUM_FRAMES = 32
BATCH_SIZE = 16
NUM_EPOCHS = 35 # Train for a fixed number of epochs
LEARNING_RATE = 1e-4

# --- Testing Parameter ---
SIMILARITY_THRESHOLD = 0.5 # The cutoff for considering a pair a "match"
TEMPERATURE = 0.07

# --- Device Configuration ---
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
NUM_WORKERS = 2

