"""
Person Tracker for Roller Coaster Photo Selection

Tracks multiple riders across frames using:
- IoU-based frame-to-frame linking
- Seat anchoring (X-coordinate buckets)

Prevents identity cross-mixing between riders even during high-motion segments.
"""

from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, field
from collections import defaultdict

from .utils.tracking import iou


@dataclass
class TrackedFrame:
    """A single frame associated with a tracked person."""
    frame_index: int
    face_box: Tuple[int, int, int, int]
    raw_score: float
    smoothed_score: float = 0.0
    file_path: str = ""
    face_result: Optional[object] = None  # FaceAnalysisResult
    aesthetic_score: float = 0.0
    technical_score: float = 0.0
    is_valid: bool = True


@dataclass
class TrackedPerson:
    """Represents a tracked person (rider)."""
    person_id: int
    seat_bucket: int
    frames: List[TrackedFrame] = field(default_factory=list)
    last_face_box: Optional[Tuple[int, int, int, int]] = None
    last_frame_index: int = -1
    ema_score: Optional[float] = None


class PersonTracker:
    """
    Multi-rider identity tracking for roller coaster scenarios.
    
    Uses spatial anchoring and IoU tracking to maintain stable
    person identities across 600+ frames with 5+ concurrent riders.
    
    Features:
    - Seat-Aware Identity Lock: Initial seat assignment is locked
    - Displacement tracking for Motion Shock Filter
    """
    
    def __init__(
        self,
        iou_threshold: float = 0.30,
        seat_bucket_width_ratio: float = 0.20,
        ema_alpha: float = 0.3,
        max_frame_gap: int = 10,
        seat_locked_tracking: bool = True,
    ):
        """
        Args:
            iou_threshold: Minimum IoU to consider same person
            seat_bucket_width_ratio: Width of each seat zone as ratio of image
            ema_alpha: Smoothing factor for temporal averaging
            max_frame_gap: Maximum frames between detections to maintain identity
            seat_locked_tracking: If True, reject reassignment unless IoU AND seat agree
        """
        self.iou_threshold = iou_threshold
        self.seat_bucket_width_ratio = seat_bucket_width_ratio
        self.ema_alpha = ema_alpha
        self.max_frame_gap = max_frame_gap
        self.seat_locked_tracking = seat_locked_tracking
        
        # Active tracked persons
        self.persons: Dict[int, TrackedPerson] = {}
        self.next_person_id = 1
        
        # Index by seat bucket for faster matching
        self._bucket_index: Dict[int, List[int]] = defaultdict(list)
        
        # 🔥 Locked initial seat per person (for seat-aware identity lock)
        self._initial_seat: Dict[int, int] = {}
    
    def get_seat_bucket(self, face_box: Tuple[int, int, int, int], image_width: int) -> int:
        """
        Assigns face to seat bucket based on X-coordinate center.
        
        E.g., with 5 buckets (ratio 0.20):
        - Bucket 0: 0-20% of image width
        - Bucket 1: 20-40%
        - Bucket 2: 40-60%
        - Bucket 3: 60-80%
        - Bucket 4: 80-100%
        """
        x, y, w, h = face_box
        face_center_x = x + w / 2
        
        bucket_width = image_width * self.seat_bucket_width_ratio
        bucket = int(face_center_x / bucket_width)
        
        return bucket
    
    def assign_person_id(
        self,
        face_box: Tuple[int, int, int, int],
        frame_index: int,
        image_width: int,
        raw_score: float,
        file_path: str = "",
        face_result: object = None,
        aesthetic_score: float = 0.0,
        technical_score: float = 0.0,
    ) -> int:
        """
        Assigns a stable person_id for the detected face.
        
        Logic:
        1. Get seat bucket for spatial anchoring
        2. Search for existing person with high IoU in same/adjacent buckets
        3. If found, update existing person; else create new
        
        Returns:
            person_id (int): Stable ID for this rider
        """
        seat_bucket = self.get_seat_bucket(face_box, image_width)
        
        # Candidate buckets (same + adjacent for robustness)
        candidate_buckets = [seat_bucket - 1, seat_bucket, seat_bucket + 1]
        
        best_match_id = None
        best_iou = 0.0
        
        # Search existing persons in candidate buckets
        for bucket in candidate_buckets:
            if bucket < 0:
                continue
            for pid in self._bucket_index.get(bucket, []):
                person = self.persons.get(pid)
                if person is None:
                    continue
                
                # Skip if too many frames since last detection
                if frame_index - person.last_frame_index > self.max_frame_gap:
                    continue
                
                # Calculate IoU with last known position
                if person.last_face_box is not None:
                    overlap = iou(person.last_face_box, face_box)
                    if overlap > self.iou_threshold and overlap > best_iou:
                        # 🔥 Seat-Aware Identity Lock
                        # Reject reassignment if seat has drifted too far from initial
                        if self.seat_locked_tracking and pid in self._initial_seat:
                            initial_seat = self._initial_seat[pid]
                            # Allow ±1 seat drift maximum
                            if abs(seat_bucket - initial_seat) > 1:
                                continue  # Reject: seat drift too large
                        
                        best_iou = overlap
                        best_match_id = pid
        
        # Match found - update existing person
        if best_match_id is not None:
            person = self.persons[best_match_id]
            smoothed = self._ema(person.ema_score, raw_score)
            person.ema_score = smoothed
            
            frame = TrackedFrame(
                frame_index=frame_index,
                face_box=face_box,
                raw_score=raw_score,
                smoothed_score=smoothed,
                file_path=file_path,
                face_result=face_result,
                aesthetic_score=aesthetic_score,
                technical_score=technical_score,
            )
            person.frames.append(frame)
            person.last_face_box = face_box
            person.last_frame_index = frame_index
            
            # Update bucket index if seat changed (but keep initial seat locked)
            if person.seat_bucket != seat_bucket:
                if best_match_id in self._bucket_index.get(person.seat_bucket, []):
                    self._bucket_index[person.seat_bucket].remove(best_match_id)
                self._bucket_index[seat_bucket].append(best_match_id)
                person.seat_bucket = seat_bucket
            
            return best_match_id
        
        # No match - create new person
        person_id = self.next_person_id
        self.next_person_id += 1
        
        smoothed = raw_score  # First frame, no smoothing yet
        
        frame = TrackedFrame(
            frame_index=frame_index,
            face_box=face_box,
            raw_score=raw_score,
            smoothed_score=smoothed,
            file_path=file_path,
            face_result=face_result,
            aesthetic_score=aesthetic_score,
            technical_score=technical_score,
        )
        
        person = TrackedPerson(
            person_id=person_id,
            seat_bucket=seat_bucket,
            frames=[frame],
            last_face_box=face_box,
            last_frame_index=frame_index,
            ema_score=smoothed,
        )
        
        self.persons[person_id] = person
        self._bucket_index[seat_bucket].append(person_id)
        
        # 🔥 Lock initial seat for seat-aware identity tracking
        if self.seat_locked_tracking:
            self._initial_seat[person_id] = seat_bucket
        
        return person_id
    
    def _ema(self, prev: Optional[float], curr: float) -> float:
        """Exponential Moving Average for temporal smoothing."""
        if prev is None:
            return curr
        return self.ema_alpha * curr + (1 - self.ema_alpha) * prev
    
    def finalize_all(self) -> Dict[int, List[TrackedFrame]]:
        """
        Returns all frames grouped by person_id.
        
        Returns:
            Dict mapping person_id to list of TrackedFrame objects
        """
        return {
            pid: person.frames 
            for pid, person in self.persons.items()
        }
    
    def get_person_count(self) -> int:
        """Returns the number of unique persons tracked."""
        return len(self.persons)
    
    def get_top_n_per_person(self, n: int = 10) -> Dict[int, List[TrackedFrame]]:
        """
        Returns the top N frames per person, ranked by smoothed score.
        
        Args:
            n: Number of top frames to return per person
            
        Returns:
            Dict mapping person_id to top N TrackedFrame objects
        """
        result = {}
        
        for pid, person in self.persons.items():
            # Sort by smoothed score (descending)
            sorted_frames = sorted(
                person.frames,
                key=lambda f: f.smoothed_score,
                reverse=True
            )
            result[pid] = sorted_frames[:n]
        
        return result
