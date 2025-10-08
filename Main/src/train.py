# src/train.py
# This file contains the main training loop for fine-tuning the V-JEPA model.

import os
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.optim import AdamW
from transformers import AutoTokenizer, AutoVideoProcessor
from tqdm.autonotebook import tqdm

from src.dataset import MSRVTTDataset
from src.model import VideoTextModel
from src.config import (
    ANNOTATIONS_PATH, VIDEO_DIR, NUM_FRAMES,
    VIDEO_ENCODER_MODEL, TEXT_ENCODER_MODEL,
    BATCH_SIZE, NUM_WORKERS, DEVICE, NUM_EPOCHS, LEARNING_RATE,
    CHECKPOINT_DIR, MODEL_SAVE_PATH
)

def train_model():
    print(f"Using device: {DEVICE}")

    print("Loading video processor and text tokenizer...")
    video_processor = AutoVideoProcessor.from_pretrained(VIDEO_ENCODER_MODEL)
    tokenizer = AutoTokenizer.from_pretrained(TEXT_ENCODER_MODEL)

    print("Loading custom VideoTextModel...")
    model = VideoTextModel(
        video_model_name=VIDEO_ENCODER_MODEL,
        text_model_name=TEXT_ENCODER_MODEL
    )

    model.text_encoder.to(DEVICE)
    model.video_projection.to(DEVICE)
    model.text_projection.to(DEVICE)

    optimizer = AdamW(model.parameters(), lr=LEARNING_RATE)
    loss_fn = torch.nn.CrossEntropyLoss()
    start_epoch = 0

    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    if os.path.exists(MODEL_SAVE_PATH):
        print(f"Resuming from checkpoint: {MODEL_SAVE_PATH}")
        checkpoint = torch.load(MODEL_SAVE_PATH)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
    else:
        print("No checkpoint found. Starting from scratch.")

    print("\nInitializing dataset and dataloader...")
    train_dataset = MSRVTTDataset(
        annotations_path=ANNOTATIONS_PATH,
        video_dir=VIDEO_DIR,
        processor=video_processor,
        split='train',
        num_frames=NUM_FRAMES,
        debug_subset_size=100
    )

    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS
    )

    print("\n--- Starting Training ---")
    for epoch in range(start_epoch, NUM_EPOCHS):
        print(f"\nEpoch {epoch + 1}/{NUM_EPOCHS}")
        model.train()
        progress_bar = tqdm(train_loader, desc="Training", leave=False)
        
        for batch in progress_bar:
            # --- CORRECTED: Removed 'dtype=torch.float16' to use default float32 ---
            pixel_values_videos = batch['pixel_values_videos'].to(DEVICE)
            
            captions = batch['caption']
            text_tokens = tokenizer(
                captions, padding=True, truncation=True, return_tensors="pt"
            ).to(DEVICE)

            video_features = model.get_video_features(pixel_values_videos=pixel_values_videos)
            text_features = model.get_text_features(
                input_ids=text_tokens['input_ids'],
                attention_mask=text_tokens['attention_mask']
            )

            video_features = F.normalize(video_features, p=2, dim=-1)
            text_features = F.normalize(text_features, p=2, dim=-1)

            logit_scale = model.logit_scale.exp()
            logits_per_video = torch.matmul(video_features, text_features.t()) * logit_scale
            logits_per_text = logits_per_video.t()

            labels = torch.arange(len(captions), device=DEVICE)
            loss_video = loss_fn(logits_per_video, labels)
            loss_text = loss_fn(logits_per_text, labels)
            total_loss = (loss_video + loss_text) / 2

            optimizer.zero_grad()
            total_loss.backward()
            optimizer.step()

            progress_bar.set_postfix({"loss": f"{total_loss.item():.4f}"})

        print(f"End of Epoch {epoch + 1} - Average Training Loss: {total_loss.item():.4f}")

        print("Saving checkpoint...")
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
        }, MODEL_SAVE_PATH)

    print("\n--- Training Complete ---")