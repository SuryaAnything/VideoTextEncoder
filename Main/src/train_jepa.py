# src/train.py
import os
import torch
from torch.utils.data import DataLoader
from torch.optim import AdamW
from transformers import AutoTokenizer, AutoVideoProcessor
from tqdm.autonotebook import tqdm
from torch.amp import autocast, GradScaler
import torch.nn.functional as F

from src.dataset import MSRVTTDataset
from src.model import JEPA_VideoTextModel  # use the new V-JEPA model without Q-Former
from src.config import *

CHECKPOINT_DIR = "checkpoints2"

def train_model():
    print(f"Using device: {DEVICE}")

    # Processor & tokenizer
    video_processor = AutoVideoProcessor.from_pretrained(VIDEO_ENCODER_MODEL)
    tokenizer = AutoTokenizer.from_pretrained(TEXT_ENCODER_MODEL)

    # Model (no Q-Former)
    model = JEPA_VideoTextModel(VIDEO_ENCODER_MODEL, TEXT_ENCODER_MODEL).to(DEVICE)

    # Freeze early video encoder layers (optional)
    for name, param in model.video_encoder.named_parameters():
        if "encoder.layer." in name:
            layer_num = int(name.split("encoder.layer.")[1].split(".")[0])
            if layer_num < 4:
                param.requires_grad = False

    # Optimizer
    param_groups = [
        {"params": model.video_encoder.parameters(), "lr": LEARNING_RATE_VIDEO},
        {"params": model.text_encoder.parameters(), "lr": LEARNING_RATE_TEXT},
        {"params": model.video_predictor.parameters(), "lr": LEARNING_RATE_QFORMER}
    ]
    optimizer = AdamW(param_groups, lr=1e-5)
    scaler = GradScaler()

    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    start_epoch = 0
    if os.path.exists(MODEL_SAVE_PATH):
        checkpoint = torch.load(MODEL_SAVE_PATH, map_location=DEVICE)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch'] + 1

    # Dataset & dataloader
    train_dataset = MSRVTTDataset(
        annotations_path=ANNOTATIONS_PATH,
        video_dir=VIDEO_DIR,
        processor=video_processor,
        split='train',
        num_frames=NUM_FRAMES,
        debug_subset_size=5000
    )
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS)

    # Training loop
    for epoch in range(start_epoch, NUM_EPOCHS):
        print(f"\nEpoch {epoch+1}/{NUM_EPOCHS}")
        model.train()
        progress_bar = tqdm(train_loader, desc="Training", leave=False)

        for batch in progress_bar:
            pixel_values_videos = batch['pixel_values_videos'].to(DEVICE)
            captions = batch['caption']
            text_tokens = tokenizer(captions, padding=True, truncation=True, return_tensors="pt")
            text_tokens = {k: v.to(DEVICE) for k, v in text_tokens.items()}

            with autocast("cuda"):
                # Get embeddings
                video_features = model.get_video_features(pixel_values_videos)
                text_features = model.get_text_features(
                    input_ids=text_tokens['input_ids'],
                    attention_mask=text_tokens['attention_mask']
                )

                # V-JEPA latent prediction
                predicted_text_emb = model.predict_text_from_video(video_features)

                # Cosine similarity loss
                loss = 1 - (predicted_text_emb * text_features).sum(dim=-1).mean()

            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            progress_bar.set_postfix({"loss": f"{loss.item():.4f}"})

        # Save checkpoint
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict()
        }, MODEL_SAVE_PATH)
        print(f"Epoch {epoch+1} done, last loss: {loss.item():.4f}")

if __name__ == "__main__":
    train_model()
