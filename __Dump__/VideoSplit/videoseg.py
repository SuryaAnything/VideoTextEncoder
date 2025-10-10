"""
Video segmentation utilities.

Key features:
- Safe sequential and parallel clipping (top-level worker functions for picklability)
- Memory-safe "store_on_disk" option (workers write temp mp4 clips, main keeps paths)
- Validations for fps/frame sizes, robust handling of EOF / partial reads
- Simple API: VideoSegmenter(...).segments -> list of MediaSegment or MediaSegmentRef
"""

from __future__ import annotations
import cv2
import math
import os
import tempfile
import shutil
import logging
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from typing import List, Callable, Optional, Iterator
import numpy as np
import itertools
import operator

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())

# -----------------------------
# Top-level worker functions (must be module-level for ProcessPoolExecutor pickling)
# -----------------------------
def _read_frames_worker(path: str, start: int, end: int) -> List[np.ndarray]:
    """Read frames [start, end) and return them as a list of numpy arrays."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise IOError(f"Worker: cannot open video {path}")
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, float(start))
        frames = []
        pos = start
        while pos < end:
            ret, frame = cap.read()
            if not ret or frame is None:
                break
            frames.append(frame)
            pos += 1
        return frames
    finally:
        cap.release()


def _write_clip_worker(
    path: str,
    start: int,
    end: int,
    fps: float,
    width: int,
    height: int,
) -> str:
    """
    Read frames [start, end) and write them to a temp mp4 file.
    Return the temp file path. This avoids transferring huge arrays
    between processes and is more memory friendly.
    """
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise IOError(f"Worker (write): cannot open video {path}")
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
    tmp_path = tmp.name
    tmp.close()

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(
        tmp_path, fourcc, float(fps), (int(width), int(height))
    )
    if not out.isOpened():
        cap.release()
        raise IOError(
            f"Worker (write): Failed to open VideoWriter for {tmp_path}"
        )

    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, float(start))
        pos = start
        while pos < end:
            ret, frame = cap.read()
            if not ret or frame is None:
                break
            if frame.shape[0] != height or frame.shape[1] != width:
                frame = cv2.resize(frame, (width, height))
            out.write(frame)
            pos += 1
    finally:
        out.release()
        cap.release()

    return tmp_path


# -----------------------------
# Data classes
# -----------------------------
@dataclass
class MediaSegment:
    frames: List[np.ndarray] = field(repr=False)
    score: float = 0.0

    def __repr__(self) -> str:
        return (
            f"MediaSegment(score={self.score:.2f}, "
            f"frames_count={len(self.frames)})"
        )

    def save(self, output_path: str, fps: float, frame_size: tuple[int, int]):
        if not self.frames:
            raise ValueError("MediaSegment.save: no frames to save")

        if fps <= 0:
            raise ValueError(f"MediaSegment.save: invalid fps {fps}")

        w, h = frame_size
        for i, f in enumerate(self.frames):
            if f is None:
                raise ValueError(f"MediaSegment.save: frame {i} is None")
            if f.shape[1] != w or f.shape[0] != h:
                raise ValueError(
                    f"MediaSegment.save: frame {i} size mismatch: "
                    f"got {(f.shape[1], f.shape[0])}, expected {(w, h)}"
                )

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out = cv2.VideoWriter(output_path, fourcc, float(fps), (w, h))
        if not out.isOpened():
            raise IOError(
                f"MediaSegment.save: could not open VideoWriter for "
                f"{output_path}"
            )

        try:
            for frame in self.frames:
                out.write(frame)
        finally:
            out.release()


@dataclass
class MediaSegmentRef:
    start: int
    end: int
    path: str
    score: float = 0.0

    def __repr__(self) -> str:
        return (
            f"MediaSegmentRef(score={self.score:.2f}, "
            f"frames={(self.end - self.start)}, "
            f"path={os.path.basename(self.path)})"
        )

    def save(self, output_path: str):
        if not os.path.exists(self.path):
            raise FileNotFoundError(
                f"MediaSegmentRef.save: temp clip missing: {self.path}"
            )
        shutil.copy2(self.path, output_path)

# -----------------------------
# TemporalIntervalLocator (with clamping fix)
# -----------------------------
class TemporalIntervalLocator:
    STATIC_RANGE = (0, 108000)

    @classmethod
    def get_range(
        cls,
        start_frame: Optional[int] = None,
        end_frame: Optional[int] = None,
        total_frames: Optional[int] = None,
    ) -> tuple[int, int]:
        s_val = cls._resolve_boundary(
            start_frame, "START_FRAME", cls.STATIC_RANGE[0]
        )
        e_val = cls._resolve_boundary(
            end_frame, "END_FRAME", cls.STATIC_RANGE[1]
        )

        # Clamp to total frames if provided
        if total_frames is not None:
            e_val = min(e_val, total_frames)
            s_val = min(s_val, total_frames - 1) if total_frames > 0 else 0

        if s_val >= e_val:
            raise ValueError(f"Invalid range: start {s_val} must be < end {e_val}")
        return s_val, e_val


    @staticmethod
    def _resolve_boundary(val: Optional[int], name: str, default: int) -> int:
        if val is not None:
            return val
        env_val = os.environ.get(name)
        if env_val:
            try:
                return int(env_val)
            except ValueError:
                raise ValueError(
                    f"Env var '{name}' is not a valid int: '{env_val}'"
                )
        return default
    
    
    def __call__(
        self,
        start_frame: Optional[int] = None,
        end_frame: Optional[int] = None,
        total_frames: Optional[int] = None,
    ) -> tuple[int, int]:
        return self.get_range(
            start_frame=start_frame,
            end_frame=end_frame,
            total_frames=total_frames,
        )

# -----------------------------
# VideoSegmenter main class
# -----------------------------
class VideoSegmenter:
    def __init__(
        self,
        video_path: str,
        num_clips: int,
        min_frame: Optional[int] = None,
        max_frame: Optional[int] = None,
        parallel: bool = False,
        store_on_disk: bool = False,
        tmp_dir: Optional[str] = None,
    ):
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"Video file not found at: {video_path}")

        self.video_path = video_path
        self.parallel = bool(parallel)
        self.store_on_disk = bool(store_on_disk)
        self.tmp_dir = tmp_dir

        cap = cv2.VideoCapture(self.video_path)
        if not cap.isOpened():
            raise IOError(f"Could not open video file: {video_path}")

        try:
            total_frames_raw = cap.get(cv2.CAP_PROP_FRAME_COUNT)
            self.video_total_frames = (
                int(total_frames_raw) if total_frames_raw not in (None, 0) else 0
            )
            self.fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            self.width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            self.height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

            if self.video_total_frames <= 0:
                raise ValueError("Could not determine total frames from video.")
            if self.fps <= 0:
                raise ValueError("Invalid FPS value.")
            if self.width <= 0 or self.height <= 0:
                raise ValueError("Could not determine frame size.")

            s, e = TemporalIntervalLocator.get_range(
                min_frame, max_frame, total_frames=self.video_total_frames
            )

            self.min_frame = s
            self.max_frame = e
            self.range_len = self.max_frame - self.min_frame

            if not isinstance(num_clips, int) or num_clips <= 0:
                raise ValueError("Number of clips must be a positive integer")
            if self.range_len < num_clips:
                raise ValueError(
                    "More clips requested than available frames in range"
                )

            self.segments: List[object] = []
            if self.parallel:
                self._preprocess_clips_parallel(num_clips)
            else:
                self._preprocess_clips_sequential(cap, num_clips)
        finally:
            cap.release()

    # ---------- iteration ----------
    def __len__(self) -> int:
        return len(self.segments)

    def __getitem__(self, index: int):
        return self.segments[index]

    def __iter__(self) -> Iterator:
        return iter(self.segments)

    # ---------- internal helpers ----------
    def _compute_clip_boundaries(self, num_clips: int) -> List[tuple[int, int]]:
        clip_boundaries = []
        frames_per_clip = self.range_len / num_clips
        for i in range(num_clips):
            rel_start = math.floor(i * frames_per_clip)
            rel_end = (
                self.range_len
                if i == num_clips - 1
                else math.floor((i + 1) * frames_per_clip)
            )
            abs_start = self.min_frame + rel_start
            abs_end = self.min_frame + rel_end
            clip_boundaries.append((abs_start, abs_end))
        return clip_boundaries

    # ---------- preprocess ----------
    def _preprocess_clips_parallel(self, num_clips: int):
        clip_boundaries = self._compute_clip_boundaries(num_clips)
        if self.store_on_disk:
            with ProcessPoolExecutor() as executor:
                fps, w, h = self.fps, self.width, self.height
                self.segments = []
                for tmp_path, (s, e) in zip(
                    executor.map(
                        _write_clip_worker,
                        [self.video_path] * len(clip_boundaries),
                        [s for s, _ in clip_boundaries],
                        [e for _, e in clip_boundaries],
                        [fps] * len(clip_boundaries),
                        [w] * len(clip_boundaries),
                        [h] * len(clip_boundaries),
                    ),
                    clip_boundaries,
                ):
                    self.segments.append(
                        MediaSegmentRef(start=s, end=e, path=tmp_path)
                    )
        else:
            with ProcessPoolExecutor() as executor:
                self.segments = [
                    MediaSegment(frames=f)
                    for f in executor.map(
                        _read_frames_worker,
                        [self.video_path] * num_clips,
                        [s for s, _ in clip_boundaries],
                        [e for _, e in clip_boundaries],
                    )
                ]

    def _preprocess_clips_sequential(
        self, cap: cv2.VideoCapture, num_clips: int
    ):
        clip_boundaries = self._compute_clip_boundaries(num_clips)

        if self.store_on_disk:
            self.segments = []
            for s, e in clip_boundaries:
                tmp_path = _write_clip_worker(
                    self.video_path, s, e, self.fps, self.width, self.height
                )
                self.segments.append(
                    MediaSegmentRef(start=s, end=e, path=tmp_path)
                )
        else:
            cap.set(cv2.CAP_PROP_POS_FRAMES, float(self.min_frame))
            all_frames = []
            while len(all_frames) < self.range_len:
                ret, frame = cap.read()
                if not ret or frame is None:
                    break
                all_frames.append(frame)
            self.range_len = len(all_frames)
            self.segments = []
            for s, e in clip_boundaries:
                rel_start = max(0, min(s - self.min_frame, self.range_len))
                rel_end = max(0, min(e - self.min_frame, self.range_len))
                self.segments.append(
                    MediaSegment(frames=all_frames[rel_start:rel_end])
                )

    # ---------- scoring & saving ----------
    def set_score(self, index: int, score: float):
        self.segments[index].score = score

    def save_clip(self, index: int, output_path: str):
        seg = self.segments[index]
        if isinstance(seg, MediaSegmentRef):
            seg.save(output_path)
        else:
            seg.save(
                output_path, fps=self.fps, frame_size=(self.width, self.height)
            )

    def cleanup_temp_files(self):
        removed = []
        for seg in self.segments:
            if isinstance(seg, MediaSegmentRef) and os.path.exists(seg.path):
                os.remove(seg.path)
                removed.append(seg.path)
        return removed
