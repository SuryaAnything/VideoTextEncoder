# src/train_blip2.py
import os
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.optim import AdamW
from tqdm.autonotebook import tqdm
from torch.amp import autocast, GradScaler

from src.dataset import MSRVTTDataset  # your existing dataset
from src.model_blip2 import VideoTextModelBLIP2
from src.config import DEVICE, VIDEO_BLIP_CHECKPOINT, TEXT_ENCODER_MODEL, BATCH_SIZE, NUM_WORKERS, NUM_EPOCHS, MODEL_SAVE_PATH, CHECKPOINT_DIR, NUM_FRAMES

from transformers import AutoTokenizer

def train_model():
    print("Device:", DEVICE)
    tokenizer = AutoTokenizer.from_pretrained(TEXT_ENCODER_MODEL)

    model = VideoTextModelBLIP2(blip_checkpoint=VIDEO_BLIP_CHECKPOINT, text_model_name=TEXT_ENCODER_MODEL).to(DEVICE)

    # Freeze vision (warmup) - recommended
    model.freeze_vision()

    # Build optimizer
    param_groups = model.parameters_for_optimizer()
    optimizer = AdamW(param_groups, lr=1e-5)
    scaler = GradScaler()
    loss_fn = torch.nn.CrossEntropyLoss()

    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    start_epoch = 0
    if os.path.exists(MODEL_SAVE_PATH):
        ckpt = torch.load(MODEL_SAVE_PATH, map_location=DEVICE)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_epoch = ckpt["epoch"] + 1

    # Dataset: your MSRVTTDataset must return either:
    # - 'pixel_values_videos' : tensor (B, T, C, H, W) already processed (AutoVideoProcessor style)
    # OR
    # - 'video_frames' : list of length B where each element is a list of T PIL images / numpy arrays
    train_dataset = MSRVTTDataset(
        annotations_path=None,  # keep your dataset's init args (it should accept processor / paths)
        video_dir=None,
        processor=None,
        split='train',
        num_frames=NUM_FRAMES,
        debug_subset_size=5000
    )
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS)

    print("Starting training...")
    for epoch in range(start_epoch, NUM_EPOCHS):
        model.train()
        total_loss_epoch = 0.0
        progress = tqdm(train_loader, desc=f"Epoch {epoch+1}/{NUM_EPOCHS}", leave=False)
        for batch in progress:
            # support both keys
            if "pixel_values_videos" in batch:
                pv = batch["pixel_values_videos"]  # expect tensor (B, T, C, H, W)
                pixel_values_videos = pv.to(DEVICE)
                video_input_kwargs = {"pixel_values_videos": pixel_values_videos}
            elif "video_frames" in batch:
                # video_frames: list of length B, each a list of T PIL images or numpy arrays
                video_input_kwargs = {"videos": batch["video_frames"]}
            else:
                raise RuntimeError("Dataset must return 'pixel_values_videos' or 'video_frames' in each batch.")

            captions = batch["caption"]
            text_tokens = tokenizer(captions, padding=True, truncation=True, return_tensors="pt")
            input_ids = text_tokens["input_ids"].to(DEVICE)
            attention_mask = text_tokens["attention_mask"].to(DEVICE)

            with autocast(device_type="cuda" if DEVICE.startswith("cuda") else "cpu"):
                # call model.get_video_features with appropriate arg
                if "pixel_values_videos" in batch:
                    video_feats = model.get_video_features(pixel_values_videos=pixel_values_videos)
                else:
                    video_feats = model.get_video_features(videos=batch["video_frames"])
                text_feats = model.get_text_features(input_ids=input_ids, attention_mask=attention_mask)

                logit_scale = model.logit_scale.exp()
                logits_per_video = torch.matmul(video_feats, text_feats.t()) * logit_scale
                logits_per_text = logits_per_video.t()
                labels = torch.arange(len(captions), device=DEVICE)

                loss_v = loss_fn(logits_per_video, labels)
                loss_t = loss_fn(logits_per_text, labels)
                loss = (loss_v + loss_t) / 2

            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            total_loss_epoch += loss.item()
            progress.set_postfix({"loss": f"{loss.item():.4f}"})

        avg_loss = total_loss_epoch / len(train_loader)
        print(f"Epoch {epoch+1} finished. Avg loss: {avg_loss:.4f}")

        torch.save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict()
        }, MODEL_SAVE_PATH)

        # After a warmup (e.g., 1-2 epochs) you may unfreeze the vision tower:
        # if epoch == 1:
        #     model.unfreeze_vision()

    print("Training complete.")


if __name__ == "__main__":
    train_model()
