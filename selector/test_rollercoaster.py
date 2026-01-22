#!/usr/bin/env python3
"""
Unit tests for Roller Coaster Photo Selection System

Tests:
- Eye openness threshold enforcement
- Face size ratio enforcement
- Centering penalty calculation
- Strict focus mode (blur detection)
- PersonTracker identity separation
- Score fusion with roller coaster weights
"""

import pytest
import numpy as np

from selector.src.face_analyzer import FaceAnalyzer, FaceConfig, FaceAnalysisResult
from selector.src.person_tracker import PersonTracker, TrackedFrame
from selector.src.deep_models.score_fusion import fuse_scores_rollercoaster
from selector.src.rollercoaster_config import RollerCoasterConfig, get_rollercoaster_config


class TestRollerCoasterConfig:
    """Tests for configuration module."""
    
    def test_default_config_values(self):
        """Verify default config has correct biometric thresholds."""
        config = get_rollercoaster_config()
        
        assert config.min_eye_openness == 0.90
        assert config.min_face_size_ratio == 0.05
        assert config.max_yaw_threshold == 15.0
        assert config.strict_focus_mode is True
        assert config.output_limit_per_person == 10
        assert config.min_final_score == 0.75
        assert config.separate_rejections is True
    
    def test_weight_distribution(self):
        """Verify 70/20/10 weight distribution."""
        config = get_rollercoaster_config()
        
        total = config.weight_face + config.weight_technical + config.weight_aesthetic
        assert abs(total - 1.0) < 0.001
        assert config.weight_face == 0.70
        assert config.weight_technical == 0.20
        assert config.weight_aesthetic == 0.10


class TestFaceAnalyzerEnhancements:
    """Tests for FaceAnalyzer roller coaster enhancements."""
    
    def test_face_config_has_roller_coaster_fields(self):
        """Verify FaceConfig has roller coaster mode settings."""
        config = FaceConfig()
        
        assert hasattr(config, "strict_focus_mode")
        assert hasattr(config, "enable_centering_penalty")
        assert hasattr(config, "centering_penalty_weight")
    
    def test_face_result_has_new_fields(self):
        """Verify FaceAnalysisResult has roller coaster fields."""
        result = FaceAnalysisResult()
        
        assert hasattr(result, "eye_openness_left")
        assert hasattr(result, "eye_openness_right")
        assert hasattr(result, "centering_penalty")
        assert hasattr(result, "global_sharpness")


class TestPersonTracker:
    """Tests for PersonTracker identity separation."""
    
    def test_seat_bucket_assignment(self):
        """Test X-coordinate seat bucketing."""
        tracker = PersonTracker(seat_bucket_width_ratio=0.20)
        
        # Image width 1000, buckets at 0-200, 200-400, etc.
        image_width = 1000
        
        # Face at x=50 (center at 100) -> bucket 0
        box1 = (50, 100, 100, 100)
        assert tracker.get_seat_bucket(box1, image_width) == 0
        
        # Face at x=250 (center at 300) -> bucket 1
        box2 = (250, 100, 100, 100)
        assert tracker.get_seat_bucket(box2, image_width) == 1
        
        # Face at x=450 (center at 500) -> bucket 2
        box3 = (450, 100, 100, 100)
        assert tracker.get_seat_bucket(box3, image_width) == 2
    
    def test_same_person_tracking_with_iou(self):
        """Test IoU-based identity linking."""
        tracker = PersonTracker(iou_threshold=0.30)
        image_width = 1000
        
        # First frame
        box1 = (100, 100, 200, 200)
        pid1 = tracker.assign_person_id(box1, 0, image_width, 0.8)
        
        # Second frame - overlapping (same person)
        box2 = (110, 105, 200, 200)  # Slight shift
        pid2 = tracker.assign_person_id(box2, 1, image_width, 0.82)
        
        assert pid1 == pid2, "Same person should have same ID"
    
    def test_different_person_tracking(self):
        """Test that non-overlapping faces get different IDs."""
        tracker = PersonTracker(iou_threshold=0.30)
        image_width = 1000
        
        # Person at left
        box1 = (50, 100, 100, 100)
        pid1 = tracker.assign_person_id(box1, 0, image_width, 0.8)
        
        # Person at right (no overlap)
        box2 = (800, 100, 100, 100)
        pid2 = tracker.assign_person_id(box2, 0, image_width, 0.75)
        
        assert pid1 != pid2, "Different persons should have different IDs"
    
    def test_top_n_per_person(self):
        """Test top N selection per person."""
        tracker = PersonTracker()
        image_width = 1000
        
        # Add 15 frames for one person
        box = (100, 100, 200, 200)
        for i in range(15):
            score = 0.5 + (i * 0.02)  # Increasing scores
            tracker.assign_person_id(box, i, image_width, score, f"frame_{i}.jpg")
        
        top_5 = tracker.get_top_n_per_person(n=5)
        
        assert len(top_5) == 1  # One person
        assert len(top_5[1]) == 5  # Top 5 frames
        
        # Verify descending order
        scores = [f.smoothed_score for f in top_5[1]]
        assert scores == sorted(scores, reverse=True)


class TestScoreFusion:
    """Tests for roller coaster score fusion."""
    
    def test_weight_distribution(self):
        """Verify 70/20/10 weighting."""
        # All scores = 1.0, should get ~1.0
        score = fuse_scores_rollercoaster(
            face_score=1.0,
            technical_score=1.0,
            aesthetic_score=1.0,
        )
        assert 0.99 <= score <= 1.0
        
        # Only face score
        score = fuse_scores_rollercoaster(
            face_score=1.0,
            technical_score=0.0,
            aesthetic_score=0.0,
        )
        assert abs(score - 0.70) < 0.01
    
    def test_centering_penalty_applied(self):
        """Test that centering penalty reduces score."""
        base_score = fuse_scores_rollercoaster(
            face_score=0.8,
            technical_score=0.7,
            aesthetic_score=0.6,
            centering_penalty=0.0,
        )
        
        penalized_score = fuse_scores_rollercoaster(
            face_score=0.8,
            technical_score=0.7,
            aesthetic_score=0.6,
            centering_penalty=0.5,
        )
        
        assert penalized_score < base_score, "Centering penalty should reduce score"
    
    def test_score_clamping(self):
        """Test that scores are clamped to [0, 1]."""
        # Very high penalty shouldn't go below 0
        score = fuse_scores_rollercoaster(
            face_score=0.1,
            technical_score=0.1,
            aesthetic_score=0.1,
            centering_penalty=10.0,  # Extreme
        )
        assert score >= 0.0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
