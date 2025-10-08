# evaluate.py (Reframed Logic)
# This script loads the fine-tuned V-JEPA model and evaluates it with explicit negative pairing.

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoVideoProcessor
from tqdm.autonotebook import tqdm
import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"

from src.dataset import MSRVTTDataset
from src.model import VideoTextModel
from src.config import (
    ANNOTATIONS_PATH, VIDEO_DIR, NUM_FRAMES,
    VIDEO_ENCODER_MODEL, TEXT_ENCODER_MODEL,
    BATCH_SIZE, NUM_WORKERS, DEVICE, MODEL_SAVE_PATH, SIMILARITY_THRESHOLD
)

def evaluate_model():
    """
    Loads the fine-tuned V-JEPA model and evaluates its performance
    using explicit positive and negative pairs.
    """
    if not os.path.exists(MODEL_SAVE_PATH):
        print(f"Error: Model checkpoint not found at {MODEL_SAVE_PATH}")
        return

    print(f"Using device: {DEVICE}")

    # 1. Load Model and Processors (same as before)
    print("Loading processors and fine-tuned VideoTextModel...")
    video_processor = AutoVideoProcessor.from_pretrained(VIDEO_ENCODER_MODEL)
    tokenizer = AutoTokenizer.from_pretrained(TEXT_ENCODER_MODEL)
    
    model = VideoTextModel(
        video_model_name=VIDEO_ENCODER_MODEL,
        text_model_name=TEXT_ENCODER_MODEL
    )
    
    checkpoint = torch.load(MODEL_SAVE_PATH)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    model.text_encoder.to(DEVICE)
    model.video_projection.to(DEVICE)
    model.text_projection.to(DEVICE)
    print("Model loaded successfully from checkpoint.")

    # 2. Create Dataset and DataLoader
    print("\nInitializing dataset from 'train' split for evaluation...")
    eval_dataset = MSRVTTDataset(
        annotations_path=ANNOTATIONS_PATH,
        video_dir=VIDEO_DIR,
        processor=video_processor,
        split='train',
        num_frames=NUM_FRAMES,
        debug_subset_size=500
    )

    eval_loader = DataLoader(
        eval_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False, # Set to False for consistent evaluation
        num_workers=NUM_WORKERS
    )

    # 3. Evaluation Loop (New Logic)
    print("\n--- Starting Evaluation with Reframed Logic ---")
    model.eval()
    
    total_samples = 0
    correct_predictions = 0

    with torch.no_grad():
        progress_bar = tqdm(eval_loader, desc="Evaluating", leave=False)
        
        for batch in progress_bar:
            pixel_values_videos = batch['pixel_values_videos'].to(DEVICE)
            captions = batch['caption']
            text_tokens = tokenizer(
                captions, padding=True, truncation=True, return_tensors="pt"
            ).to(DEVICE)
            
            if pixel_values_videos.shape[0] < 2:
                continue

            # Get model features
            video_features = model.get_video_features(pixel_values_videos=pixel_values_videos)
            text_features = model.get_text_features(
                input_ids=text_tokens['input_ids'],
                attention_mask=text_tokens['attention_mask']
            )

            # Normalize features
            video_features = F.normalize(video_features, p=2, dim=-1)
            text_features = F.normalize(text_features, p=2, dim=-1)
            
            # --- Calculate Positive Scores ---
            # We calculate the dot product similarity for the correct pairs.
            positive_scores = (video_features * text_features).sum(dim=1)

            # --- Create Explicit Negative Pairs and Calculate Scores ---
            # We "roll" the text features tensor by 1 position.
            # This pairs video_1 with text_2, video_2 with text_3, etc.
            # This guarantees every video is paired with a mismatched text.
            shuffled_text_features = torch.roll(text_features, shifts=1, dims=0)
            negative_scores = (video_features * shuffled_text_features).sum(dim=1)
            
            # --- A prediction is correct if the positive score is higher than the negative score ---
            # This is a more direct measure of retrieval quality.
            preds = (positive_scores > negative_scores)
            correct_predictions += preds.sum().item()
            total_samples += len(positive_scores)

    # 4. Final Results
    accuracy = (correct_predictions / total_samples) * 100 if total_samples > 0 else 0
    
    print("\n--- Evaluation Complete ---")
    print("This evaluation measures if the correct video-text pair has a higher")
    print("similarity score than an incorrect pair from the same batch.")
    print(f"\nCorrectly Discriminated Pairs: {correct_predictions}/{total_samples}")
    print(f"Pair Discrimination Accuracy: {accuracy:.2f}%")

if __name__ == "__main__":
    evaluate_model()