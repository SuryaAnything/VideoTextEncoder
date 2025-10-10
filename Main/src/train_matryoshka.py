"""
src/train_matryoshka.py

Trains a V-JEPA Base student model to produce Matryoshka embeddings
using distillation from a larger teacher model. This script follows the
project conventions (uses `MSRVTTDataset`, `VideoTextModel` and `src.config`).

The distillation objective implemented here is a simple multi-scale L2 +
cosine matching between student and teacher video embeddings (Matryoshka style):
the teacher produces embeddings at several temporal scales (simulated by
pooling different layers/positions) and the student is trained to match them.

This file is intentionally self-contained and conservative: it avoids any
automatic mixed precision or complex optimizers so it can run on most setups.
"""

import os
import sys
# Add the parent directory to Python path to find src module
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.optim import AdamW
from tqdm.autonotebook import tqdm

from transformers import AutoVideoProcessor

from src.dataset import MSRVTTDataset

from src.model import VideoTextModel
from src.config import(
    ANNOTATIONS_PATH, VIDEO_DIR, NUM_FRAMES,
    VIDEO_ENCODER_MODEL, TEXT_ENCODER_MODEL,
    BATCH_SIZE, NUM_WORKERS, DEVICE, NUM_EPOCHS, LEARNING_RATE_VIDEO,
    CHECKPOINT_DIR, MODEL_SAVE_PATH, PROJECTION_DIM
)


def build_teacher_student(teacher_name, student_name, device):
    """Load teacher and student VideoTextModel instances.

    The teacher is loaded in eval mode and moved to device. The student is
    returned in training mode.
    """
    print(f"Loading teacher model: {teacher_name}")
    teacher = VideoTextModel(video_model_name=teacher_name, text_model_name=TEXT_ENCODER_MODEL)
    teacher.video_encoder.to(device)
    teacher.video_projection.to(device)
    teacher.text_encoder.to(device)
    teacher.text_projection.to(device)
    teacher.eval()

    print(f"Loading student model: {student_name}")
    student = VideoTextModel(video_model_name=student_name, text_model_name=TEXT_ENCODER_MODEL)
    student.video_encoder.to(device)
    student.video_projection.to(device)
    student.text_encoder.to(device)
    student.text_projection.to(device)
    student.train()

    return teacher, student


def matryoshka_teacher_embeddings(teacher, pixel_values):
    """Produce a list of teacher embeddings at multiple temporal scales.

    This is a simple heuristic: we extract the last_hidden_state from the
    teacher video encoder and then produce pooled embeddings at different
    temporal pooling sizes to simulate multi-scale "matryoshka" targets.
    Returns a list of tensors [scale_1_emb, scale_2_emb, ...]
    """
    with torch.no_grad():
        outputs = teacher.video_encoder(pixel_values_videos=pixel_values)
        # last_hidden_state shape: (B, T, D)
        last_hidden = outputs.last_hidden_state

        scales = [1, 2, 4]
        emb_list = []
        B, T, D = last_hidden.shape
        for s in scales:
            # pool by chunking the temporal axis into s segments and mean-pooling
            if s == 1:
                pooled = last_hidden.mean(dim=1)
            else:
                # reshape to (B, s, T//s, D) then mean over the middle axis
                chunk_size = max(1, T // s)
                trimmed_T = chunk_size * s
                truncated = last_hidden[:, :trimmed_T, :]
                reshaped = truncated.view(B, s, chunk_size, D)
                pooled = reshaped.mean(dim=2).mean(dim=1)

            # project to shared space using teacher projection (already present)
            projected = teacher.video_projection(pooled)
            emb_list.append(F.normalize(projected, p=2, dim=-1))

        return emb_list


def train_matryoshka(teacher_name=VIDEO_ENCODER_MODEL, student_name="facebook/vjepa2-vitb-fpc64-128"):
    device = DEVICE
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    # Load processors and dataset
    print("Loading video processor and dataset...")
    video_processor = AutoVideoProcessor.from_pretrained(teacher_name)

    train_dataset = MSRVTTDataset(
        annotations_path=ANNOTATIONS_PATH,
        video_dir=VIDEO_DIR,
        processor=video_processor,
        split='train',
        num_frames=NUM_FRAMES,
        debug_subset_size=200
    )

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS)

    # Build teacher and student
    teacher, student = build_teacher_student(teacher_name, student_name, device)

    optimizer = AdamW(student.parameters(), lr=LEARNING_RATE_VIDEO)

    # Loss weights
    mse_weight = 1.0
    cos_weight = 0.5

    print("Starting Matryoshka distillation training...")

    for epoch in range(NUM_EPOCHS):
        print(f"Epoch {epoch+1}/{NUM_EPOCHS}")
        student.train()
        prog = tqdm(train_loader, desc="Matryoshka Training", leave=False)

        for batch in prog:
            pixel_values = batch['pixel_values_videos'].to(device)

            # Teacher multi-scale embeddings
            teacher_embs = matryoshka_teacher_embeddings(teacher, pixel_values)

            # Student embedding (single scale)
            student_emb = student.get_video_features(pixel_values_videos=pixel_values)
            student_emb = F.normalize(student_emb, p=2, dim=-1)

            # Compute loss across teacher scales
            total_loss = torch.tensor(0.0, device=device)
            for t_emb in teacher_embs:
                # t_emb shape: (B, C)
                mse = F.mse_loss(student_emb, t_emb)
                cos_sim = (1 - F.cosine_similarity(student_emb, t_emb, dim=-1)).mean()
                total_loss = total_loss + mse_weight * mse + cos_weight * cos_sim

            optimizer.zero_grad()
            total_loss.backward()
            optimizer.step()

            prog.set_postfix({'loss': f"{total_loss.item():.4f}"})

        # Save checkpoint at epoch end
        ckpt_path = os.path.join(CHECKPOINT_DIR, f"matryoshka_student_epoch{epoch}.pth")
        torch.save({
            'epoch': epoch,
            'student_state_dict': student.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
        }, ckpt_path)
        print(f"Saved checkpoint: {ckpt_path}")

    # Save final student to MODEL_SAVE_PATH (overwrites existing save)
    torch.save({
        'epoch': NUM_EPOCHS - 1,
        'student_state_dict': student.state_dict(),
    }, os.path.join(CHECKPOINT_DIR, "matryoshka_student_final.pth"))

    print("Matryoshka distillation training complete.")


if __name__ == '__main__':
    train_matryoshka()
