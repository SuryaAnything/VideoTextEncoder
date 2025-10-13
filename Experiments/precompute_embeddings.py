import torch
from torch.utils.data import DataLoader
from transformers import AutoModel, CLIPTextModel, AutoTokenizer, AutoVideoProcessor
from tqdm.autonotebook import tqdm
import os

from src.dataset import VATEXDataset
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
    dataset = VATEXDataset(
        split='train',  # now compatible with fixed dataset
        debug_subset_size=total_samples
    )
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)

    all_video_embeds, all_text_embeds = [], []
    with torch.no_grad():
        for batch in tqdm(loader, desc=f"Extracting {total_samples} embeddings"):
            # video path -> processed tensor
            video_paths = batch['pixel_values_videos']
            video_inputs = video_processor(video_paths, return_tensors="pt").pixel_values.to(DEVICE)

            try:
                video_outputs = video_encoder(pixel_values_videos=video_inputs)
            except TypeError:
                video_outputs = video_encoder(pixel_values=video_inputs)
            all_video_embeds.append(video_outputs.last_hidden_state[:, 0, :].cpu())

            # text
            text_tokens = tokenizer(batch['caption'], padding=True, truncation=True, return_tensors="pt").to(DEVICE)
            text_outputs = text_encoder(**text_tokens)
            all_text_embeds.append(text_outputs.pooler_output.cpu())
    
    final_video_embeds = torch.cat(all_video_embeds, dim=0)
    final_text_embeds = torch.cat(all_text_embeds, dim=0)

    # Shuffle
    indices = torch.randperm(total_samples)
    shuffled_video_embeds = final_video_embeds[indices]
    shuffled_text_embeds = final_text_embeds[indices]
    
    train_video_embeds = shuffled_video_embeds[:NUM_TRAIN_SAMPLES]
    train_text_embeds = shuffled_text_embeds[:NUM_TRAIN_SAMPLES]
    test_video_embeds = shuffled_video_embeds[NUM_TRAIN_SAMPLES:]
    test_text_embeds = shuffled_text_embeds[NUM_TRAIN_SAMPLES:]
    
    torch.save({
        'train_video_embeddings': train_video_embeds,
        'train_text_embeddings': train_text_embeds,
        'test_video_embeddings': test_video_embeds,
        'test_text_embeddings': test_text_embeds,
    }, EMBEDDINGS_SAVE_PATH)
    
    print(f"Shuffled Train/Test embeddings saved to {EMBEDDINGS_SAVE_PATH}")

if __name__ == "__main__":
    precompute()
