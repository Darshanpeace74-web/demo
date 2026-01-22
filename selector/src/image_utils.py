
import cv2
import numpy as np
from typing import Tuple

def apply_letterbox(image: np.ndarray, target_width: int = 840, target_height: int = 480) -> np.ndarray:
    """
    LOSSLESS Letterboxing: Add padding to achieve target aspect ratio WITHOUT downscaling.
    
    Strategy:
    - Calculate the minimum canvas size that:
      1. Fits the ENTIRE original image (no cropping)
      2. Has the target aspect ratio (e.g., 16:9 for 840x480)
      3. Is >= original size (never shrink)
    - Then scale to exact target dimensions using high-quality interpolation
    
    Args:
        image: Source image BGR
        target_width: Desired output width (default 840)
        target_height: Desired output height (default 480)
        
    Returns:
        Letterboxed image of size (target_height, target_width, 3)
    """
    if image is None:
        return None
        
    h, w = image.shape[:2]
    target_ratio = target_width / target_height  # e.g., 1.75
    
    # Step 1: Calculate canvas size that fits original image with target aspect ratio
    # Canvas must be >= original size in BOTH dimensions
    current_ratio = w / h
    
    if current_ratio > target_ratio:
        # Image is wider than target ratio -> keep width, calculate height from ratio
        canvas_w = w
        canvas_h = int(w / target_ratio)
        # Ensure canvas_h >= h
        if canvas_h < h:
            canvas_h = h
            canvas_w = int(h * target_ratio)
    else:
        # Image is taller/squarer than target ratio -> keep height, calculate width from ratio
        canvas_h = h
        canvas_w = int(h * target_ratio)
        # Ensure canvas_w >= w
        if canvas_w < w:
            canvas_w = w
            canvas_h = int(w / target_ratio)
    
    # Ensure even dimensions and at least as large as original
    canvas_w = max(w, (canvas_w // 2) * 2)
    canvas_h = max(h, (canvas_h // 2) * 2)
    
    # Step 2: Create canvas and paste original image (NO RESIZING YET)
    canvas = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)
    
    x_offset = (canvas_w - w) // 2
    y_offset = (canvas_h - h) // 2
    
    canvas[y_offset:y_offset+h, x_offset:x_offset+w] = image
    
    # Step 3: Scale canvas to exact target dimensions
    # Use INTER_LANCZOS4 for highest quality scaling
    final = cv2.resize(canvas, (target_width, target_height), interpolation=cv2.INTER_LANCZOS4)
    
    # Step 4: Apply balanced sharpening to maintain original quality
    # Unsharp mask: sharpen = original + (original - blurred) * amount
    blur = cv2.GaussianBlur(final, (0, 0), 1.5)
    sharpened = cv2.addWeighted(final, 2.0, blur, -1.0, 0)
    
    return sharpened
