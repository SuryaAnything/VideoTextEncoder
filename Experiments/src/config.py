import os
import torch

# --- Paths ---
BASE_DATA_PATH = "/home/csebtp/Surya-Home/Main/data/VATEX"
VIDEO_DIR = os.path.join(BASE_DATA_PATH, "videos")  # VATEX videos folder
CHECKPOINT_DIR = "checkpoints"

# --- JSON splits ---
JSON_PATHS = {
    "train": os.path.join(BASE_DATA_PATH, "json/train/vatex_training_v1.0.json"),
    "validation": os.path.join(BASE_DATA_PATH, "json/validation/vatex_validation_v1.0.json"),
    "public_test": os.path.join(BASE_DATA_PATH, "json/public_test/vatex_public_test_english_v1.1.json")
}


# --- Pre-computation & Model Paths ---
VIDEO_ENCODER_MODEL = "facebook/vjepa2-vitl-fpc64-256"
TEXT_ENCODER_MODEL = "openai/clip-vit-base-patch32"
EMBEDDINGS_SAVE_PATH = os.path.join(CHECKPOINT_DIR, "embeddings_vatex.pth")

# --- PKN Mapper Architecture & Training ---
MAPPER_SAVE_PATH = os.path.join(CHECKPOINT_DIR, "pkn_mapper_vatex.pth")
NUM_CONTROL_POINTS = 64
RBF_GAMMA = 1.0
PROJECTION_DIM = 768

# --- Training Parameters ---
NUM_FRAMES = 32
BATCH_SIZE = 16
NUM_EPOCHS = 35
LEARNING_RATE = 1e-4

# --- Testing Parameter ---
SIMILARITY_THRESHOLD = 0.5
TEMPERATURE = 0.07

# --- Device Configuration ---
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
NUM_WORKERS = 2
