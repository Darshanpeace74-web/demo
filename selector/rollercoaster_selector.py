#!/usr/bin/env python3
"""
Roller Coaster Photo Selection Pipeline

High-precision biometric-focused system that filters 600+ frames
into the 10 most impactful moments per rider.

Pipeline:
1. Load all frames from input directory
2. For each frame:
   - Run FaceAnalyzer with strict biometric checks
   - Reject if eyes < 0.85 openness
   - Reject if face too small (< 15% frame)
   - Reject if face is blurred (strict_focus_mode)
   - Assign person_id via PersonTracker
3. Apply EMA smoothing within each person's frames
4. Rank and select top 10 per person
5. Save to person-specific directories
"""

from pathlib import Path
import logging
import shutil
import argparse
from typing import Dict, List, Optional, Any

import cv2
import numpy as np

from selector.src.face_analyzer import FaceAnalyzer, FaceConfig
from selector.src.deep_models.nima_predictor import NIMAPredictor
from selector.src.deep_models.score_fusion import fuse_scores_rollercoaster
from selector.src.person_tracker import PersonTracker, TrackedFrame
from selector.src.rollercoaster_config import RollerCoasterConfig, get_rollercoaster_config
from selector.src.temporal_filters import TemporalFilterStack
from selector.src.duplicate_filter import DuplicateFilter, ScoredFrame


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)


class RollerCoasterSelector:
    """
    Main entry point for roller coaster photo selection.
    
    Combines biometric strictness with identity tracking to produce
    the best 10 images per rider from 600+ frames.
    """
    
    def __init__(self, config: Optional[RollerCoasterConfig] = None):
        """
        Initialize the selector with configuration.
        
        Args:
            config: RollerCoasterConfig instance (uses defaults if None)
        """
        self.config = config or get_rollercoaster_config()
        
        # Initialize FaceAnalyzer with roller coaster settings
        face_config = {
            "min_detection_confidence": 0.4,  # Lower for better detection
            "max_num_faces": 5,  # Support multiple riders
            "min_eye_openness": self.config.min_eye_openness,
            "min_face_size_ratio": self.config.min_face_size_ratio,
            "max_yaw_threshold": self.config.max_yaw_threshold / 100,  # Convert to normalized
            "max_pitch_threshold": self.config.max_pitch_threshold / 100,
            "max_roll_threshold": self.config.max_roll_threshold / 100,
            "min_sharpness": self.config.min_face_sharpness,
            "strict_focus_mode": self.config.strict_focus_mode,
            "enable_centering_penalty": True,
            "centering_penalty_weight": self.config.centering_penalty_weight,
        }
        self.face_analyzer = FaceAnalyzer(face_config)
        
        # Initialize NIMA for aesthetic scoring
        self.nima = NIMAPredictor()
        
        # Initialize person tracker with seat-locked tracking
        self.tracker = PersonTracker(
            iou_threshold=self.config.iou_track_threshold,
            seat_bucket_width_ratio=self.config.seat_bucket_width_ratio,
            ema_alpha=self.config.ema_alpha,
            seat_locked_tracking=self.config.seat_locked_tracking,
        )
        
        # 🔥 Initialize temporal filter stack
        self.temporal_filters = TemporalFilterStack(
            enable_emotion_peak=self.config.enable_emotion_peak_boost,
            emotion_peak_threshold=self.config.emotion_peak_threshold,
            emotion_peak_multiplier=self.config.emotion_peak_multiplier,
            enable_anti_blink=True,
            anti_blink_window=self.config.anti_blink_window,
            min_eye_openness=self.config.min_eye_openness,
            enable_motion_shock=self.config.enable_motion_shock_filter,
            max_displacement=self.config.max_face_displacement,
            motion_penalty=self.config.motion_shock_penalty,
        )
        
        # 🔥 Initialize duplicate filter for visual diversity
        self.duplicate_filter = DuplicateFilter(
            min_difference=self.config.min_visual_difference,
        ) if self.config.enforce_visual_diversity else None
        
        logger.info("🎢 RollerCoasterSelector initialized")
        logger.info(f"   Eye openness threshold: {self.config.min_eye_openness}")
        logger.info(f"   Face size ratio: {self.config.min_face_size_ratio}")
        logger.info(f"   Output per person: {self.config.output_limit_per_person}")
        logger.info(f"   🔥 Emotion Peak Detection: {self.config.enable_emotion_peak_boost}")
        logger.info(f"   🔥 Anti-Blink Guard: window={self.config.anti_blink_window}")
        logger.info(f"   🔥 Motion Shock Filter: {self.config.enable_motion_shock_filter}")
        logger.info(f"   🔥 Visual Diversity: {self.config.enforce_visual_diversity}")
        logger.info(f"   🔥 Seat-Locked Tracking: {self.config.seat_locked_tracking}")
    
    def process_directory(
        self,
        input_dir: Path,
        output_dir: Path,
    ) -> Dict[str, Any]:
        """
        Process all frames in input directory and save best per-person images.
        
        Args:
            input_dir: Directory containing roller coaster frames
            output_dir: Output directory for person-specific results
            
        Returns:
            Summary dict with statistics
        """
        input_dir = Path(input_dir).resolve()
        output_dir = Path(output_dir).resolve()
        
        if not input_dir.exists():
            raise FileNotFoundError(f"Input directory not found: {input_dir}")
        
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Gather all image files
        image_extensions = {".jpg", ".jpeg", ".png", ".webp"}
        image_files = sorted([
            f for f in input_dir.rglob("*")
            if f.suffix.lower() in image_extensions
        ])
        
        total_frames = len(image_files)
        logger.info(f"📷 Found {total_frames} frames to process")
        
        # Statistics
        stats = {
            "total_frames": total_frames,
            "processed": 0,
            "valid": 0,
            "rejected_no_face": 0,
            "rejected_eyes_closed": 0,
            "rejected_face_small": 0,
            "rejected_blur": 0,
            "rejected_pose": 0,
            "rejected_low_score": 0,
            "rejected_archived": 0,
            "persons_detected": 0,
        }
        
        # Process each frame
        for frame_idx, img_path in enumerate(image_files):
            result = self._process_frame(img_path, frame_idx, stats)
            stats["processed"] += 1
            
            if stats["processed"] % 100 == 0:
                logger.info(f"   Processed {stats['processed']}/{total_frames} frames...")
        
        # Get top N per person
        stats["persons_detected"] = self.tracker.get_person_count()
        top_per_person = self.tracker.get_top_n_per_person(
            n=self.config.output_limit_per_person * 2  # Get more to filter duplicates
        )
        
        # 🔥 Apply duplicate filtering for visual diversity
        if self.duplicate_filter is not None:
            filtered_top_per_person = {}
            for person_id, frames in top_per_person.items():
                # Convert to ScoredFrame objects with face crops
                scored_frames = []
                for frame in frames:
                    # Load image and extract face crop
                    img = cv2.imread(frame.file_path)
                    face_crop = None
                    if img is not None and frame.face_box is not None:
                        x, y, w, h = frame.face_box
                        face_crop = img[max(0, y):y+h, max(0, x):x+w]
                    
                    scored_frames.append(ScoredFrame(
                        frame_index=frame.frame_index,
                        score=frame.smoothed_score,
                        file_path=frame.file_path,
                        face_crop=face_crop,
                    ))
                
                # Filter duplicates
                filtered = self.duplicate_filter.filter_duplicates(
                    scored_frames,
                    max_output=self.config.output_limit_per_person,
                )
                
                # Convert back to TrackedFrame references
                filtered_indices = {f.frame_index for f in filtered}
                filtered_frames = [f for f in frames if f.frame_index in filtered_indices]
                filtered_top_per_person[person_id] = filtered_frames[:self.config.output_limit_per_person]
            
            top_per_person = filtered_top_per_person
            logger.info("🔥 Applied duplicate filtering for visual diversity")
        
        # 🔥 Apply min_final_score threshold
        if hasattr(self.config, 'min_final_score') and self.config.min_final_score > 0:
            for person_id, frames in top_per_person.items():
                original_count = len(frames)
                frames[:] = [f for f in frames if f.smoothed_score >= self.config.min_final_score]
                rejected_count = original_count - len(frames)
                stats["rejected_low_score"] += rejected_count
                if rejected_count > 0:
                    logger.info(f"   Person {person_id:02d}: Filtered {rejected_count} frames below score {self.config.min_final_score}")
        
        # Save outputs (with rejection archiving)
        logger.info(f"\n👥 Detected {stats['persons_detected']} unique riders")
        self._save_outputs(top_per_person, output_dir, stats)
        
        # Log summary
        logger.info("\n" + "=" * 60)
        logger.info("📊 PROCESSING SUMMARY")
        logger.info("=" * 60)
        logger.info(f"   Total frames:       {stats['total_frames']}")
        logger.info(f"   Valid frames:       {stats['valid']}")
        logger.info(f"   Rejected (no face): {stats['rejected_no_face']}")
        logger.info(f"   Rejected (eyes):    {stats['rejected_eyes_closed']}")
        logger.info(f"   Rejected (small):   {stats['rejected_face_small']}")
        logger.info(f"   Rejected (blur):    {stats['rejected_blur']}")
        logger.info(f"   Rejected (pose):    {stats['rejected_pose']}")
        logger.info(f"   Rejected (score<{self.config.min_final_score}): {stats['rejected_low_score']}")
        logger.info(f"   Archived rejected:  {stats['rejected_archived']}")
        logger.info(f"   Unique riders:      {stats['persons_detected']}")
        logger.info("=" * 60)
        
        return stats
    
    def _process_frame(
        self,
        img_path: Path,
        frame_idx: int,
        stats: Dict,
    ) -> Optional[int]:
        """Process a single frame with temporal intelligence."""
        
        image = cv2.imread(str(img_path))
        if image is None:
            stats["rejected_no_face"] += 1
            return None
        
        h, w = image.shape[:2]
        
        # Run face analysis
        face_result = self.face_analyzer.analyze_face_quality(image)
        
        # Check rejection reasons
        if not face_result.face_detected:
            stats["rejected_no_face"] += 1
            return None
        
        error_msg = face_result.error_message or ""
        
        if "Eyes" in error_msg:
            stats["rejected_eyes_closed"] += 1
            return None
        
        if "small" in error_msg.lower():
            stats["rejected_face_small"] += 1
            return None
        
        if "blur" in error_msg.lower():
            stats["rejected_blur"] += 1
            return None
        
        if "turned" in error_msg.lower() or "tilt" in error_msg.lower():
            stats["rejected_pose"] += 1
            return None
        
        if not face_result.is_valid:
            return None
        
        # Get aesthetic score
        aesthetic_score = self.nima.predict(image)
        
        # Compute technical score (face sharpness normalized)
        technical_score = min(1.0, face_result.sharpness / 200.0)
        
        # Compute eye openness average for temporal filters
        eye_openness = (face_result.eye_openness_left + face_result.eye_openness_right) / 2
        
        # 🔥 Pre-assign person_id for temporal filter tracking
        # We need person_id before score fusion to track per-person state
        temp_person_id = self.tracker.assign_person_id(
            face_box=face_result.face_box,
            frame_index=frame_idx,
            image_width=w,
            raw_score=0.5,  # Placeholder, will update
            file_path=str(img_path),
            face_result=face_result,
            aesthetic_score=aesthetic_score,
            technical_score=technical_score,
        )
        
        # 🔥 Apply temporal filters
        adjusted_score, is_valid, debug_info = self.temporal_filters.process_frame(
            person_id=temp_person_id,
            frame_index=frame_idx,
            base_score=face_result.quality_score,
            face_score=face_result.quality_score,
            aesthetic_score=aesthetic_score,
            eye_openness=eye_openness,
            face_box=face_result.face_box,
            image_width=w,
        )
        
        # 🔥 Anti-blink rejection
        if not is_valid:
            stats["rejected_eyes_closed"] += 1
            return None
        
        # Get emotion peak boost from temporal filter
        emotion_boost = debug_info.get("emotion_peak_boost", 1.0)
        motion_penalty = debug_info.get("motion_penalty", 0.0)
        
        # Compute fused score with all enhancements
        fused_score = fuse_scores_rollercoaster(
            face_score=face_result.quality_score,
            technical_score=technical_score,
            aesthetic_score=aesthetic_score,
            centering_penalty=face_result.centering_penalty,
            emotion_peak_boost=emotion_boost,
        )
        
        # Apply motion shock penalty
        fused_score = max(0.0, fused_score - motion_penalty)
        
        # Update the frame in tracker with correct score
        if temp_person_id in self.tracker.persons:
            person = self.tracker.persons[temp_person_id]
            if person.frames:
                person.frames[-1].raw_score = fused_score
                person.frames[-1].smoothed_score = self.tracker._ema(
                    person.ema_score, fused_score
                )
                person.ema_score = person.frames[-1].smoothed_score
        
        stats["valid"] += 1
        return temp_person_id
    
    def _save_outputs(
        self,
        top_per_person: Dict[int, List[TrackedFrame]],
        output_dir: Path,
        stats: Dict = None,
    ):
        """
        Save top images for each person and archive rejected frames.
        
        Uses:
        - cv2 + letterboxing for best images (Standardized 720p)
        - shutil.move for rejected (save storage space)
        """
        # Lazy import to avoid circular dependencies if any (though utils should be fine)
        from selector.src.image_utils import apply_letterbox
        
        for person_id, frames in top_per_person.items():
            # Define directory paths for this rider
            best_dir = output_dir / f"person_{person_id:02d}"
            rejected_dir = output_dir / "rejected" / f"person_{person_id:02d}"
            
            # Ensure directories exist
            best_dir.mkdir(parents=True, exist_ok=True)
            if self.config.separate_rejections:
                rejected_dir.mkdir(parents=True, exist_ok=True)
            
            # Filter superb candidates (score >= min_final_score AND valid)
            superb_candidates = [
                f for f in frames 
                if f.smoothed_score >= self.config.min_final_score
            ]
            
            # Rejected = frames not meeting superb criteria
            rejected_frames = [f for f in frames if f not in superb_candidates]
            
            # Select top N by score
            top_n = sorted(
                superb_candidates, 
                key=lambda x: x.smoothed_score, 
                reverse=True
            )[:self.config.output_limit_per_person]
            
            logger.info(f"\n👤 Person {person_id:02d}: {len(top_n)} superb images")
            
            # Save best images (Letterboxed)
            for rank, frame in enumerate(top_n, 1):
                src = Path(frame.file_path)
                # Include score in filename for easy sorting later: score_0.876_...
                score_str = f"{frame.smoothed_score:.3f}"
                dst = best_dir / f"score_{score_str}_rank_{rank:02d}_{src.name}"
                
                try:
                    # Load original
                    img = cv2.imread(str(src))
                    if img is None:
                        logger.warning(f"   Failed to read {src.name} for letterboxing")
                        continue
                        
                    # Apply standardization (840x480 FWVGA+)
                    standardized_img = apply_letterbox(img, target_width=840, target_height=480)
                    
                    # Save with high quality
                    cv2.imwrite(str(dst), standardized_img, [cv2.IMWRITE_JPEG_QUALITY, 95])
                    
                    logger.info(
                        f"   #{rank:02d} | Score: {frame.smoothed_score:.3f} | {src.name} (840x480)"
                    )
                except Exception as e:
                    logger.error(f"   Failed to process {src.name} to {dst.name}: {e}")
            
            # Move rejected frames to archive (save storage) - KEEP ORIGINAL format/size
            if self.config.separate_rejections and rejected_frames:
                logger.info(f"   📦 Archiving {len(rejected_frames)} rejected frames")
                
                for frame in rejected_frames:
                    src = Path(frame.file_path)
                    dst = rejected_dir / f"rejected_{src.name}"
                    
                    try:
                        shutil.move(str(src), str(dst))
                        if stats:
                            stats["rejected_archived"] += 1
                    except Exception as e:
                        logger.warning(f"   Failed to archive {src.name}: {e}")


def main():
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Roller Coaster Photo Selection System"
    )
    parser.add_argument(
        "--input", "-i",
        type=Path,
        required=True,
        help="Input directory containing frames"
    )
    parser.add_argument(
        "--output", "-o",
        type=Path,
        required=True,
        help="Output directory for results"
    )
    parser.add_argument(
        "--top-n", "-n",
        type=int,
        default=None,
        help="Number of top images per person (default: from config)"
    )
    parser.add_argument(
        "--eye-threshold",
        type=float,
        default=None,
        help="Minimum eye openness threshold (default: from config)"
    )
    parser.add_argument(
        "--face-size",
        type=float,
        default=None,
        help="Minimum face size ratio (default: from config)"
    )
    parser.add_argument(
        "--min-score",
        type=float,
        default=None,
        help="Minimum final score to save (default: from config)"
    )
    parser.add_argument(
        "--min-sharpness",
        type=float,
        default=None,
        help="Minimum face sharpness (default: from config)"
    )
    parser.add_argument(
        "--max-yaw",
        type=float,
        default=None,
        help="Maximum yaw in degrees (default: from config)"
    )
    parser.add_argument(
        "--max-pitch",
        type=float,
        default=None,
        help="Maximum pitch in degrees (default: from config)"
    )
    
    args = parser.parse_args()
    
    # Build config - start with defaults, override only if CLI args provided
    config = get_rollercoaster_config()
    if args.eye_threshold is not None:
        config.min_eye_openness = args.eye_threshold
    if args.face_size is not None:
        config.min_face_size_ratio = args.face_size
    if args.top_n is not None:
        config.output_limit_per_person = args.top_n
    if args.min_score is not None:
        config.min_final_score = args.min_score
    if args.min_sharpness is not None:
        config.min_face_sharpness = args.min_sharpness
    if args.max_yaw is not None:
        config.max_yaw_threshold = args.max_yaw
    if args.max_pitch is not None:
        config.max_pitch_threshold = args.max_pitch
    
    # Run selector
    selector = RollerCoasterSelector(config)
    stats = selector.process_directory(args.input, args.output)
    
    print(f"\n✅ Complete! Saved {config.output_limit_per_person} images per rider to {args.output}")


if __name__ == "__main__":
    main()
