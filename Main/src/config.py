import os
import torch

# Dataset root
BASE_DATA_PATH = "./data/MSR-VTT"

# --- Paths ---
VIDEO_DIR = os.path.join(BASE_DATA_PATH, "TrainValVideo")
ANNOTATIONS_PATH = os.path.join(BASE_DATA_PATH, "train_val_annotation/train_val_videodatainfo.json")

# --- Model Saving & Loading ---
CHECKPOINT_DIR = "checkpoints"
MODEL_SAVE_PATH = os.path.join(CHECKPOINT_DIR, "blip2_video_qformer.pth")

# --- BLIP2 checkpoint (image variant) & text encoder ---
VIDEO_BLIP_CHECKPOINT = "Salesforce/instructblip-flan-t5-xl"
TEXT_ENCODER_MODEL = "openai/clip-vit-base-patch32"

# Shared projection dim (not used directly now)
PROJECTION_DIM = 768

# --- Training / Eval ---
BATCH_SIZE = 16
NUM_FRAMES = 8       # number of frames sampled per video (tuneable)
NUM_EPOCHS = 10

# Staged learning rates
LEARNING_RATE_VIDEO = 1e-5
LEARNING_RATE_QFORMER = 1e-4
LEARNING_RATE_TEXT = 1e-5

NUM_WORKERS = 4

# Device
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
