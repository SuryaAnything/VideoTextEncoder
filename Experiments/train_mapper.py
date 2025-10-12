# train_mapper.py
# This script trains the mapper using state-of-the-art InfoNCE Loss.

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset, random_split
from torch.optim import AdamW
import os
import numpy as np
from tqdm.autonotebook import tqdm

from src.mapper import FourierMapper # Or your preferred mapper
from src.config import *

def train():
    if not os.path.exists(EMBEDDINGS_SAVE_PATH):
        print("Error: Embeddings file not found.")
        return

    print("--- Training the Mapper with InfoNCE Loss ---")
    
    data = torch.load(EMBEDDINGS_SAVE_PATH)
    train_video_embeds = data['train_video_embeddings']
    train_text_embeds = data['train_text_embeddings']
    val_video_embeds = data['test_video_embeddings']
    val_text_embeds = data['test_text_embeddings']
    
    train_dataset = TensorDataset(train_video_embeds, train_text_embeds)
    val_dataset = TensorDataset(val_video_embeds, val_text_embeds)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE)
    
    print(f"Loaded {len(train_dataset)} training and {len(val_dataset)} validation samples.")

    model = FourierMapper(
        video_dim=train_video_embeds.shape[1],
        text_dim=train_text_embeds.shape[1],
        num_control_points=NUM_CONTROL_POINTS,
        gamma=RBF_GAMMA
    ).to(DEVICE)
    
    optimizer = AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    
    # The loss function is now CrossEntropy
    loss_fn = torch.nn.CrossEntropyLoss()
    
    best_val_loss = np.inf
    patience_counter = 0
    
    for epoch in range(NUM_EPOCHS):
        model.train()
        total_train_loss = 0
        train_progress_bar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{NUM_EPOCHS} [Train]")
        for v_batch, t_batch in train_progress_bar:
            v_batch, t_batch = v_batch.to(DEVICE), t_batch.to(DEVICE)
            
            aligned_v = model.forward_video(v_batch)
            aligned_t = model.forward_text(t_batch)
            
            # --- NEW: InfoNCE Loss Calculation ---
            # Normalize embeddings
            aligned_v = F.normalize(aligned_v, p=2, dim=-1)
            aligned_t = F.normalize(aligned_t, p=2, dim=-1)
            
            # Calculate the (batch_size, batch_size) similarity matrix
            logits = (aligned_v @ aligned_t.T) / TEMPERATURE
            
            # Create labels for the cross-entropy loss. The correct match for item 'i' is at index 'i'.
            labels = torch.arange(len(v_batch)).to(DEVICE)
            
            # Calculate symmetric loss
            loss_v2t = loss_fn(logits, labels) # Video-to-Text
            loss_t2v = loss_fn(logits.T, labels) # Text-to-Video
            loss = (loss_v2t + loss_t2v) / 2
            # --- END NEW SECTION ---
            
            total_train_loss += loss.item()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_progress_bar.set_postfix({"loss": f"{loss.item():.6f}"})
        
        avg_train_loss = total_train_loss / len(train_loader)

        # Validation
        model.eval()
        total_val_loss = 0
        with torch.no_grad():
            for v_batch, t_batch in val_loader:
                v_batch, t_batch = v_batch.to(DEVICE), t_batch.to(DEVICE)
                aligned_v = model.forward_video(v_batch)
                aligned_t = model.forward_text(t_batch)
                
                aligned_v = F.normalize(aligned_v, p=2, dim=-1)
                aligned_t = F.normalize(aligned_t, p=2, dim=-1)
                
                logits = (aligned_v @ aligned_t.T) / TEMPERATURE
                labels = torch.arange(len(v_batch)).to(DEVICE)
                
                loss_v2t = loss_fn(logits, labels)
                loss_t2v = loss_fn(logits.T, labels)
                loss = (loss_v2t + loss_t2v) / 2
                total_val_loss += loss.item()
        
        avg_val_loss = total_val_loss / len(val_loader)
        print(f"Epoch {epoch + 1}: Train Loss = {avg_train_loss:.6f}, Val Loss = {avg_val_loss:.6f}")
        
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            patience_counter = 0
            print(f"  -> New best validation loss. Saving model to {MAPPER_SAVE_PATH}")
            torch.save(model.state_dict(), MAPPER_SAVE_PATH)

    print(f"\nTraining complete. Best validation loss achieved: {best_val_loss:.6f}")

if __name__ == "__main__":
    train()