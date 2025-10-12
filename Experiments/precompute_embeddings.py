# precompute_embeddings.py
# This script extracts embeddings, shuffles them, and then splits into train/test.

import torch
from torch.utils.data import DataLoader
from transformers import AutoModel, CLIPTextModel, AutoTokenizer, AutoVideoProcessor
from tqdm.autonotebook import tqdm
import os

from src.dataset import MSVDDataset
from src.config import *

NUM_TRAIN_SAMPLES = 5000
NUM_TEST_SAMPLES = 1000

def precompute():
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    
    print("--- Stage 1: Pre-computing and Shuffling Embeddings ---")
    
    video_encoder = AutoModel.from_pretrained(VIDEO_ENCODER_MODEL, device_map="auto")
    text_encoder = CLIPTextModel.from_pretrained(TEXT_ENCODER_MODEL).to(DEVICE)
    tokenizer = AutoTokenizer.from_pretrained(TEXT_ENCODER_MODEL)
    video_processor = AutoVideoProcessor.from_pretrained(VIDEO_ENCODER_MODEL)
    video_encoder.eval(); text_encoder.eval()

    total_samples = NUM_TRAIN_SAMPLES + NUM_TEST_SAMPLES
    dataset = MSVDDataset(
        annotations_path=ANNOTATIONS_PATH, video_dir=VIDEO_DIR,
        processor=video_processor, split='train',
        num_frames=NUM_FRAMES, debug_subset_size=total_samples
    )
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)

    all_video_embeds, all_text_embeds = [], []
    with torch.no_grad():
        for batch in tqdm(loader, desc=f"Extracting {total_samples} embeddings"):
            # Ensure the tensor key matches the encoder expectation
            # You previously used 'pixel_values_videos' as the input key
            video_inputs = batch['pixel_values_videos'].to(DEVICE)
            # Some AutoModel video encoders accept 'pixel_values' or 'pixel_values_videos' naming;
            # we'll try both by passing as kwargs where possible.
            try:
                video_outputs = video_encoder(pixel_values_videos=video_inputs)
            except TypeError:
                video_outputs = video_encoder(pixel_values=video_inputs)
            # take [CLS] / first token
            all_video_embeds.append(video_outputs.last_hidden_state[:, 0, :].cpu())
            
            text_tokens = tokenizer(batch['caption'], padding=True, truncation=True, return_tensors="pt").to(DEVICE)
            text_outputs = text_encoder(**text_tokens)
            # CLIPTextModel uses pooler_output; keep same as before
            all_text_embeds.append(text_outputs.pooler_output.cpu())
    
    final_video_embeds = torch.cat(all_video_embeds, dim=0)
    final_text_embeds = torch.cat(all_text_embeds, dim=0)

    # --- CRUCIAL STEP: Shuffle the data before splitting ---
    print("\nShuffling data before splitting...")
    indices = torch.randperm(total_samples)
    shuffled_video_embeds = final_video_embeds[indices]
    shuffled_text_embeds = final_text_embeds[indices]
    
    # --- Split the SHUFFLED data ---
    train_video_embeds = shuffled_video_embeds[:NUM_TRAIN_SAMPLES]
    train_text_embeds = shuffled_text_embeds[:NUM_TRAIN_SAMPLES]
    test_video_embeds = shuffled_video_embeds[NUM_TRAIN_SAMPLES:]
    test_text_embeds = shuffled_text_embeds[NUM_TRAIN_SAMPLES:]
    
    print(f"Total embeddings: {len(final_video_embeds)}")
    print(f"Training set size: {len(train_video_embeds)}")
    print(f"Testing set size: {len(test_video_embeds)}")
    
    torch.save({
        'train_video_embeddings': train_video_embeds,
        'train_text_embeddings': train_text_embeds,
        'test_video_embeddings': test_video_embeds,
        'test_text_embeddings': test_text_embeds,
    }, EMBEDDINGS_SAVE_PATH)
    
    print(f"\nShuffled Train/Test embeddings saved successfully to {EMBEDDINGS_SAVE_PATH}")

if __name__ == "__main__":
    precompute()
