# main.py
import os
import logging
from dotenv import load_dotenv
from videoseg import VideoSegmenter

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def parse_bool(value: str) -> bool:
    return str(value).lower() in ("1", "true", "yes", "y", "on")

def main():
    # Load environment variables from .env file
    load_dotenv()

    video_path = os.getenv("VIDEO_PATH")
    num_clips = int(os.getenv("NUM_CLIPS", "4"))
    parallel = parse_bool(os.getenv("PARALLEL", "false"))
    store_on_disk = parse_bool(os.getenv("STORE_ON_DISK", "true"))
    out_dir = os.getenv("OUTPUT_DIR", "out_clips")

    if not video_path:
        logger.error("Please set VIDEO_PATH in your .env file.")
        return

    os.makedirs(out_dir, exist_ok=True)

    logger.info("Loading video: %s", video_path)
    seg = VideoSegmenter(
        video_path=video_path,
        num_clips=num_clips,
        parallel=parallel,
        store_on_disk=store_on_disk,
    )

    logger.info("✅ Created %d segments", len(seg))
    for i, s in enumerate(seg):
        logger.info("[%d] %s", i, repr(s))

    # Example: set random scores (you can replace with your scoring logic)
    for i in range(len(seg)):
        seg.set_score(i, float(i + 1))

    # Save the first segment
    if len(seg) > 0:
        clip_path = os.path.join(out_dir, "clip_0.mp4")
        seg.save_clip(0, clip_path)
        logger.info("💾 Saved first clip to: %s", clip_path)

    # Cleanup temporary clips
    removed = seg.cleanup_temp_files()
    if removed:
        logger.info("🧹 Cleaned up temp files: %s", removed)
    else:
        logger.info("No temp files to clean.")

if __name__ == "__main__":
    main()
