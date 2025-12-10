#!/usr/bin/env python3
"""
Test script to verify full-resolution image loading for bucket calibration
Compares OpenCV vs PIL loading to show resolution differences
"""

import cv2
import numpy as np
from PIL import Image
from pathlib import Path

def test_image_loading_methods(image_path):
    """Test different image loading methods to show resolution differences"""
    
    if not Path(image_path).exists():
        print(f"Image not found: {image_path}")
        return
    
    print(f"Testing image loading methods for: {Path(image_path).name}")
    print("=" * 60)
    
    # Method 1: OpenCV loading (problematic for DNG)
    try:
        img_cv = cv2.imread(str(image_path))
        if img_cv is not None:
            height_cv, width_cv = img_cv.shape[:2]
            print(f"OpenCV cv2.imread():     {width_cv} x {height_cv} pixels")
        else:
            print("OpenCV cv2.imread():     Failed to load")
    except Exception as e:
        print(f"OpenCV cv2.imread():     Error - {e}")
    
    # Method 2: PIL loading (full resolution)
    try:
        pil_image = Image.open(image_path)
        width_pil, height_pil = pil_image.size
        print(f"PIL Image.open():        {width_pil} x {height_pil} pixels")
        
        # Convert to RGB if needed
        if pil_image.mode != 'RGB':
            pil_image = pil_image.convert('RGB')
            print(f"PIL after RGB convert:   {pil_image.size[0]} x {pil_image.size[1]} pixels")
        
        # Convert to numpy array
        img_array = np.array(pil_image)
        print(f"PIL as numpy array:      {img_array.shape}")
        
    except Exception as e:
        print(f"PIL Image.open():        Error - {e}")
    
    print()

def main():
    """Test with available image files"""
    
    # Test with different image types
    test_images = [
        "high_res_stitched_mosaic.jpg",
        "professional_mosaic/satellite_quality_web.jpg",
        "advanced_mosaic_test/drone_survey_test_mosaic_web.jpg"
    ]
    
    for image_path in test_images:
        full_path = Path("/Users/aaroncelestian/Library/CloudStorage/Dropbox/Python/DroneDEM") / image_path
        if full_path.exists():
            test_image_loading_methods(full_path)
            break
    
    print("Resolution Loading Test Complete")
    print("\nKey findings:")
    print("- PIL Image.open() loads images at full resolution")
    print("- OpenCV cv2.imread() may load DNG files as thumbnails")
    print("- For bucket calibration, we need full resolution for accuracy")

if __name__ == "__main__":
    main()
