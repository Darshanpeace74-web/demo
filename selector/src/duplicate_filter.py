"""
Duplicate Frame Suppression for Roller Coaster Photo Selection

Ensures visual diversity in the final output by computing similarity
metrics between face crops and enforcing minimum difference thresholds.

Uses perceptual hashing (pHash) for fast, robust similarity detection.
"""

import cv2
import numpy as np
from typing import List, Tuple, Optional
from dataclasses import dataclass


@dataclass
class ScoredFrame:
    """A candidate frame with its score and face crop data."""
    frame_index: int
    score: float
    file_path: str
    face_crop: Optional[np.ndarray] = None
    phash: Optional[str] = None


def compute_phash(image: np.ndarray, hash_size: int = 8) -> str:
    """
    Compute perceptual hash (pHash) of an image.
    
    pHash is robust to minor changes in:
    - Brightness/contrast
    - Slight rotations
    - Minor scaling
    
    Args:
        image: Input image (BGR format)
        hash_size: Size of the hash (default 8 = 64-bit hash)
        
    Returns:
        Binary hash string of length hash_size^2
    """
    # Convert to grayscale
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
    
    # Resize to (hash_size + 1, hash_size) for DCT
    resized = cv2.resize(gray, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    
    # Compute differences between adjacent pixels (horizontal gradient)
    diff = resized[:, 1:] > resized[:, :-1]
    
    # Convert to binary string
    return ''.join('1' if b else '0' for b in diff.flatten())


def hamming_distance(hash1: str, hash2: str) -> int:
    """
    Compute Hamming distance between two binary hash strings.
    
    Args:
        hash1: First binary hash string
        hash2: Second binary hash string
        
    Returns:
        Number of differing bits
    """
    if len(hash1) != len(hash2):
        raise ValueError("Hashes must be same length")
    
    return sum(c1 != c2 for c1, c2 in zip(hash1, hash2))


def normalized_hamming_distance(hash1: str, hash2: str) -> float:
    """
    Compute normalized Hamming distance (0-1 range).
    
    Args:
        hash1: First binary hash string
        hash2: Second binary hash string
        
    Returns:
        Normalized distance where 0 = identical, 1 = completely different
    """
    if not hash1 or not hash2:
        return 1.0  # Assume different if missing
    
    return hamming_distance(hash1, hash2) / len(hash1)


def compute_ssim(image1: np.ndarray, image2: np.ndarray) -> float:
    """
    Compute Structural Similarity Index (SSIM) between two images.
    
    SSIM is more perceptually accurate than MSE but slower than pHash.
    Use for final validation if needed.
    
    Args:
        image1: First image (BGR format)
        image2: Second image (BGR format)
        
    Returns:
        SSIM value in range [0, 1] where 1 = identical
    """
    # Resize to same dimensions if needed
    if image1.shape != image2.shape:
        h = min(image1.shape[0], image2.shape[0])
        w = min(image1.shape[1], image2.shape[1])
        image1 = cv2.resize(image1, (w, h))
        image2 = cv2.resize(image2, (w, h))
    
    # Convert to grayscale
    if len(image1.shape) == 3:
        gray1 = cv2.cvtColor(image1, cv2.COLOR_BGR2GRAY)
        gray2 = cv2.cvtColor(image2, cv2.COLOR_BGR2GRAY)
    else:
        gray1, gray2 = image1, image2
    
    # SSIM constants
    C1 = (0.01 * 255) ** 2
    C2 = (0.03 * 255) ** 2
    
    # Compute means
    mu1 = cv2.GaussianBlur(gray1.astype(np.float64), (11, 11), 1.5)
    mu2 = cv2.GaussianBlur(gray2.astype(np.float64), (11, 11), 1.5)
    
    mu1_sq = mu1 ** 2
    mu2_sq = mu2 ** 2
    mu1_mu2 = mu1 * mu2
    
    # Compute variances and covariance
    sigma1_sq = cv2.GaussianBlur(gray1.astype(np.float64) ** 2, (11, 11), 1.5) - mu1_sq
    sigma2_sq = cv2.GaussianBlur(gray2.astype(np.float64) ** 2, (11, 11), 1.5) - mu2_sq
    sigma12 = cv2.GaussianBlur(gray1.astype(np.float64) * gray2.astype(np.float64), (11, 11), 1.5) - mu1_mu2
    
    # Compute SSIM
    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / \
               ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
    
    return float(np.mean(ssim_map))


class DuplicateFilter:
    """
    Filters duplicate/near-duplicate frames to ensure visual diversity.
    
    Uses perceptual hashing for fast comparison, with optional SSIM
    validation for borderline cases.
    """
    
    def __init__(
        self,
        min_difference: float = 0.15,
        hash_size: int = 8,
        use_ssim_validation: bool = False,
        ssim_threshold: float = 0.95,
    ):
        """
        Args:
            min_difference: Minimum normalized Hamming distance (0-1) for diversity
            hash_size: Size of pHash (default 8 = 64-bit)
            use_ssim_validation: Whether to use SSIM for borderline cases
            ssim_threshold: SSIM threshold above which images are duplicates
        """
        self.min_difference = min_difference
        self.hash_size = hash_size
        self.use_ssim_validation = use_ssim_validation
        self.ssim_threshold = ssim_threshold
    
    def compute_hash(self, face_crop: np.ndarray) -> str:
        """Compute pHash for a face crop."""
        return compute_phash(face_crop, self.hash_size)
    
    def is_diverse(
        self,
        candidate_hash: str,
        selected_hashes: List[str],
        candidate_crop: Optional[np.ndarray] = None,
        selected_crops: Optional[List[np.ndarray]] = None,
    ) -> bool:
        """
        Check if candidate is visually diverse from already selected frames.
        
        Args:
            candidate_hash: pHash of candidate frame
            selected_hashes: List of pHashes of already selected frames
            candidate_crop: Optional face crop for SSIM validation
            selected_crops: Optional list of face crops for SSIM validation
            
        Returns:
            True if candidate is sufficiently different from all selected frames
        """
        for i, sel_hash in enumerate(selected_hashes):
            distance = normalized_hamming_distance(candidate_hash, sel_hash)
            
            if distance < self.min_difference:
                # Too similar based on pHash
                
                # Optional SSIM validation for borderline cases
                if self.use_ssim_validation and candidate_crop is not None:
                    if selected_crops and i < len(selected_crops):
                        ssim = compute_ssim(candidate_crop, selected_crops[i])
                        if ssim < self.ssim_threshold:
                            # SSIM says they're different enough
                            continue
                
                return False
        
        return True
    
    def filter_duplicates(
        self,
        candidates: List[ScoredFrame],
        max_output: int = 10,
    ) -> List[ScoredFrame]:
        """
        Filter candidate frames to ensure visual diversity.
        
        Candidates should already be sorted by score (descending).
        
        Args:
            candidates: List of ScoredFrame objects, sorted by score (descending)
            max_output: Maximum number of frames to return
            
        Returns:
            List of diverse ScoredFrame objects, up to max_output
        """
        if not candidates:
            return []
        
        selected: List[ScoredFrame] = []
        selected_hashes: List[str] = []
        selected_crops: List[np.ndarray] = []
        
        for candidate in candidates:
            if len(selected) >= max_output:
                break
            
            # Compute hash if not already computed
            if candidate.phash is None and candidate.face_crop is not None:
                candidate.phash = self.compute_hash(candidate.face_crop)
            
            # Skip if no hash available
            if candidate.phash is None:
                continue
            
            # Check diversity
            if not selected_hashes:
                # First frame always selected
                selected.append(candidate)
                selected_hashes.append(candidate.phash)
                if candidate.face_crop is not None:
                    selected_crops.append(candidate.face_crop)
            elif self.is_diverse(
                candidate.phash,
                selected_hashes,
                candidate.face_crop,
                selected_crops if self.use_ssim_validation else None,
            ):
                selected.append(candidate)
                selected_hashes.append(candidate.phash)
                if candidate.face_crop is not None:
                    selected_crops.append(candidate.face_crop)
        
        return selected
    
    def batch_compute_hashes(
        self,
        frames: List[ScoredFrame],
    ) -> List[ScoredFrame]:
        """
        Compute pHashes for all frames that have face crops.
        
        Modifies frames in-place and returns the same list.
        """
        for frame in frames:
            if frame.face_crop is not None and frame.phash is None:
                frame.phash = self.compute_hash(frame.face_crop)
        
        return frames
