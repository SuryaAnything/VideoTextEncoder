# evaluate_accuracy.py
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
    BATCH_SIZE, NUM_WORKERS, DEVICE, MODEL_SAVE_PATH
)

def evaluate_model_accuracy():
    if not os.path.exists(MODEL_SAVE_PATH):
        print(f"Error: Model checkpoint not found at {MODEL_SAVE_PATH}")
        return

    print(f"Using device: {DEVICE}")
    video_processor = AutoVideoProcessor.from_pretrained(VIDEO_ENCODER_MODEL)
    tokenizer = AutoTokenizer.from_pretrained(TEXT_ENCODER_MODEL)
    
    model = VideoTextModel(
        video_model_name=VIDEO_ENCODER_MODEL,
        text_model_name=TEXT_ENCODER_MODEL
    )
    
    checkpoint = torch.load(MODEL_SAVE_PATH, map_location=DEVICE)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    model.to(DEVICE)
    model.eval()

    # Use a subset for testing if needed
    eval_dataset = MSRVTTDataset(
        annotations_path=ANNOTATIONS_PATH,
        video_dir=VIDEO_DIR,
        processor=video_processor,
        split='train',  # or 'val' if available
        num_frames=NUM_FRAMES,
        debug_subset_size=1000  # adjust to limit number of videos
    )

    eval_loader = DataLoader(
        eval_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS
    )

    total_samples = 0
    correct_predictions = 0

    print("\n--- Starting Evaluation ---")
    with torch.no_grad(), torch.amp.autocast("cuda"):
        progress_bar = tqdm(eval_loader, desc="Evaluating", leave=False)
        for batch in progress_bar:
            pixel_values_videos = batch['pixel_values_videos'].to(DEVICE)
            captions = batch['caption']

            text_tokens = tokenizer(
                captions, padding=True, truncation=True, return_tensors="pt"
            )
            text_tokens = {k: v.to(DEVICE) for k, v in text_tokens.items()}

            if pixel_values_videos.shape[0] < 2:
                continue

            # Model features
            video_features = model.get_video_features(pixel_values_videos=pixel_values_videos)
            text_features = model.get_text_features(
                input_ids=text_tokens['input_ids'],
                attention_mask=text_tokens['attention_mask']
            )

            video_features = F.normalize(video_features, p=2, dim=-1)
            text_features = F.normalize(text_features, p=2, dim=-1)

            # Positive and negative comparison
            positive_scores = (video_features * text_features).sum(dim=1)
            negative_scores = (video_features * torch.roll(text_features, shifts=1, dims=0)).sum(dim=1)
            
            correct_predictions += (positive_scores > negative_scores).sum().item()
            total_samples += len(positive_scores)

    accuracy = (correct_predictions / total_samples) * 100 if total_samples > 0 else 0
    print(f"\nEvaluation Accuracy: {accuracy:.2f}% ({correct_predictions}/{total_samples} correct pairs)")

if __name__ == "__main__":
    evaluate_model_accuracy()
