#!/usr/bin/env python3
"""
Bucket-Based Scale Validator
Uses Home Depot 5-gallon buckets as reference objects for scale validation and GSD correction
"""

import cv2
import numpy as np
import pandas as pd
from pathlib import Path
import json
import logging
from typing import List, Tuple, Optional, Dict, Any
from PIL import Image
import matplotlib.pyplot as plt
try:
    import rawpy
    RAWPY_AVAILABLE = True
except ImportError:
    RAWPY_AVAILABLE = False
    logger.warning("rawpy not available - DNG files will be loaded at reduced resolution")

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class BucketScaleValidator:
    """
    Scale validation system using Home Depot buckets as reference objects
    
    Bucket specifications:
    - Height: 14.5 inches (36.83 cm)
    - Top diameter: 11.872 inches (30.15 cm)
    - Bottom diameter: ~10.5 inches (26.67 cm)
    """
    
    def __init__(self):
        # Bucket dimensions in meters
        self.bucket_height_m = 0.3683  # 14.5 inches
        self.bucket_diameter_m = 0.3015  # 11.872 inches
        self.bucket_radius_m = self.bucket_diameter_m / 2
        
        # Detection parameters
        self.min_bucket_area_px = 50  # Minimum area in pixels
        self.max_bucket_area_px = 5000  # Maximum area in pixels
        self.circularity_threshold = 0.6  # Minimum circularity for bucket detection
        
        logger.info(f"Bucket reference dimensions: {self.bucket_diameter_m:.3f}m diameter, {self.bucket_height_m:.3f}m height")
    
    def detect_buckets_in_image(self, image_path: str, debug_output: bool = True) -> List[Dict]:
        """
        Detect orange Home Depot buckets in the image using color and shape analysis
        
        Returns:
            List of detected buckets with their pixel coordinates and estimated sizes
        """
        logger.info(f"Analyzing image for bucket detection: {image_path}")
        
        # Load image
        if not Path(image_path).exists():
            logger.error(f"Image file not found: {image_path}")
            return []
        
        try:
            # Check if this is a DNG file that needs rawpy processing
            if str(image_path).lower().endswith('.dng') and RAWPY_AVAILABLE:
                logger.info("Loading DNG file with rawpy for full resolution")
                
                # Use rawpy to load full-resolution DNG data
                with rawpy.imread(str(image_path)) as raw:
                    # Process the raw data to RGB
                    img_rgb = raw.postprocess()
                    logger.info(f"Raw DNG image shape: {img_rgb.shape}")
                    
            else:
                # Use PIL for regular image files
                pil_image = Image.open(image_path)
                logger.info(f"PIL image size: {pil_image.size}")
                
                # Convert to RGB if necessary
                if pil_image.mode != 'RGB':
                    pil_image = pil_image.convert('RGB')
                
                # Convert PIL to numpy array (RGB format)
                img_rgb = np.array(pil_image)
            
            logger.info(f"Final image array shape: {img_rgb.shape}")
            
            # Convert RGB to BGR for OpenCV processing
            img = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
            
            # Convert to HSV for color detection
            img_hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
            
        except Exception as e:
            logger.error(f"Error loading image: {e}")
            return []
        
        # Define orange color range for Home Depot buckets
        # Home Depot orange is typically HSV: H=10-25, S=200-255, V=200-255
        lower_orange = np.array([5, 150, 150])
        upper_orange = np.array([25, 255, 255])
        
        # Create mask for orange colors
        orange_mask = cv2.inRange(img_hsv, lower_orange, upper_orange)
        
        # Apply morphological operations to clean up the mask
        kernel = np.ones((3, 3), np.uint8)
        orange_mask = cv2.morphologyEx(orange_mask, cv2.MORPH_OPEN, kernel)
        orange_mask = cv2.morphologyEx(orange_mask, cv2.MORPH_CLOSE, kernel)
        
        # Find contours
        contours, _ = cv2.findContours(orange_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        detected_buckets = []
        
        for i, contour in enumerate(contours):
            # Calculate contour properties
            area = cv2.contourArea(contour)
            
            # Filter by area
            if area < self.min_bucket_area_px or area > self.max_bucket_area_px:
                continue
            
            # Calculate circularity (4π*area/perimeter²)
            perimeter = cv2.arcLength(contour, True)
            if perimeter == 0:
                continue
            
            circularity = 4 * np.pi * area / (perimeter * perimeter)
            
            # Filter by circularity (buckets should be roughly circular from above)
            if circularity < self.circularity_threshold:
                continue
            
            # Get bounding rectangle and center
            x, y, w, h = cv2.boundingRect(contour)
            center_x = x + w // 2
            center_y = y + h // 2
            
            # Estimate bucket diameter in pixels (use average of width and height)
            estimated_diameter_px = (w + h) / 2
            
            bucket_info = {
                'id': i,
                'center_x': center_x,
                'center_y': center_y,
                'area_px': area,
                'diameter_px': estimated_diameter_px,
                'width_px': w,
                'height_px': h,
                'circularity': circularity,
                'contour': contour
            }
            
            detected_buckets.append(bucket_info)
            
            logger.info(f"Bucket {i}: center=({center_x}, {center_y}), diameter={estimated_diameter_px:.1f}px, "
                       f"area={area:.0f}px², circularity={circularity:.2f}")
        
        logger.info(f"Detected {len(detected_buckets)} potential buckets")
        
        # Create debug visualization if requested
        if debug_output and detected_buckets:
            self._create_bucket_detection_visualization(img_rgb, orange_mask, detected_buckets, image_path)
        
        return detected_buckets
    
    def calculate_gsd_from_buckets(self, detected_buckets: List[Dict]) -> Optional[float]:
        """
        Calculate Ground Sample Distance (GSD) using detected bucket sizes
        
        Returns:
            GSD in meters per pixel, or None if calculation fails
        """
        if not detected_buckets:
            logger.warning("No buckets detected for GSD calculation")
            return None
        
        gsd_estimates = []
        
        for bucket in detected_buckets:
            # Calculate GSD based on bucket diameter
            diameter_px = bucket['diameter_px']
            gsd = self.bucket_diameter_m / diameter_px
            gsd_estimates.append(gsd)
            
            logger.info(f"Bucket {bucket['id']}: {diameter_px:.1f}px diameter → GSD = {gsd:.4f} m/px")
        
        # Use median GSD to be robust against outliers
        median_gsd = np.median(gsd_estimates)
        std_gsd = np.std(gsd_estimates)
        
        logger.info(f"GSD estimates: median={median_gsd:.4f} m/px, std={std_gsd:.4f} m/px")
        
        # Check for consistency (standard deviation should be small)
        if std_gsd > median_gsd * 0.2:  # More than 20% variation
            logger.warning(f"High variation in GSD estimates (std={std_gsd:.4f}). Results may be unreliable.")
        
        return median_gsd
    
    def validate_existing_gsd(self, image_path: str, calculated_gsd: float, altitude_m: float) -> Dict[str, Any]:
        """
        Validate existing GSD calculation against bucket measurements
        
        Returns:
            Dictionary with validation results and correction factors
        """
        logger.info(f"Validating GSD: calculated={calculated_gsd:.4f} m/px at altitude={altitude_m:.1f}m")
        
        # Detect buckets in the image
        detected_buckets = self.detect_buckets_in_image(image_path)
        
        if not detected_buckets:
            return {
                'validation_successful': False,
                'error': 'No buckets detected for validation',
                'bucket_count': 0
            }
        
        # Calculate GSD from buckets
        bucket_gsd = self.calculate_gsd_from_buckets(detected_buckets)
        
        if bucket_gsd is None:
            return {
                'validation_successful': False,
                'error': 'Could not calculate GSD from buckets',
                'bucket_count': len(detected_buckets)
            }
        
        # Compare calculated vs bucket-derived GSD
        gsd_ratio = bucket_gsd / calculated_gsd
        gsd_error_percent = abs(1 - gsd_ratio) * 100
        
        # Calculate corrected altitude if needed
        corrected_altitude = altitude_m * gsd_ratio
        
        validation_result = {
            'validation_successful': True,
            'bucket_count': len(detected_buckets),
            'calculated_gsd': calculated_gsd,
            'bucket_gsd': bucket_gsd,
            'gsd_ratio': gsd_ratio,
            'gsd_error_percent': gsd_error_percent,
            'original_altitude_m': altitude_m,
            'corrected_altitude_m': corrected_altitude,
            'altitude_correction_factor': gsd_ratio,
            'buckets': detected_buckets
        }
        
        # Log results
        logger.info(f"GSD Validation Results:")
        logger.info(f"  Calculated GSD: {calculated_gsd:.4f} m/px")
        logger.info(f"  Bucket GSD: {bucket_gsd:.4f} m/px")
        logger.info(f"  Error: {gsd_error_percent:.1f}%")
        logger.info(f"  Correction factor: {gsd_ratio:.3f}")
        
        if gsd_error_percent > 10:
            logger.warning(f"Significant GSD error detected ({gsd_error_percent:.1f}%). Consider using bucket-corrected values.")
        else:
            logger.info(f"GSD validation successful (error: {gsd_error_percent:.1f}%)")
        
        return validation_result
    
    def _create_bucket_detection_visualization(self, img_rgb: np.ndarray, orange_mask: np.ndarray, 
                                             detected_buckets: List[Dict], image_path: str):
        """Create visualization showing detected buckets"""
        
        # Create figure with subplots
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle(f'Bucket Detection Analysis - {Path(image_path).name}', fontsize=14)
        
        # Original image
        axes[0, 0].imshow(img_rgb)
        axes[0, 0].set_title('Original Image')
        axes[0, 0].axis('off')
        
        # Orange mask
        axes[0, 1].imshow(orange_mask, cmap='gray')
        axes[0, 1].set_title('Orange Color Mask')
        axes[0, 1].axis('off')
        
        # Detected buckets overlay
        img_with_buckets = img_rgb.copy()
        for bucket in detected_buckets:
            # Draw circle at bucket center
            center = (bucket['center_x'], bucket['center_y'])
            radius = int(bucket['diameter_px'] / 2)
            
            cv2.circle(img_with_buckets, center, radius, (0, 255, 0), 3)
            cv2.circle(img_with_buckets, center, 5, (255, 0, 0), -1)
            
            # Add label
            label = f"B{bucket['id']}: {bucket['diameter_px']:.0f}px"
            cv2.putText(img_with_buckets, label, (center[0] - 50, center[1] - radius - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        axes[1, 0].imshow(img_with_buckets)
        axes[1, 0].set_title(f'Detected Buckets ({len(detected_buckets)} found)')
        axes[1, 0].axis('off')
        
        # Bucket size distribution
        if detected_buckets:
            diameters = [b['diameter_px'] for b in detected_buckets]
            axes[1, 1].hist(diameters, bins=10, alpha=0.7, color='orange')
            axes[1, 1].set_xlabel('Bucket Diameter (pixels)')
            axes[1, 1].set_ylabel('Count')
            axes[1, 1].set_title('Bucket Size Distribution')
            axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # Save visualization
        output_path = Path(image_path).parent / f"bucket_detection_{Path(image_path).stem}.png"
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Bucket detection visualization saved: {output_path}")

def main():
    """Test the bucket scale validator"""
    
    # Example usage
    validator = BucketScaleValidator()
    
    # Test image path (update with actual path)
    test_image = "/path/to/DJI_20250910081136_0057_D.DNG"
    
    if Path(test_image).exists():
        # Detect buckets
        buckets = validator.detect_buckets_in_image(test_image)
        
        # Calculate GSD from buckets
        if buckets:
            bucket_gsd = validator.calculate_gsd_from_buckets(buckets)
            print(f"Bucket-derived GSD: {bucket_gsd:.4f} m/px")
            
            # Validate against theoretical GSD
            theoretical_gsd = 0.029  # Example from previous calculations
            altitude = 25.0  # Example altitude
            
            validation = validator.validate_existing_gsd(test_image, theoretical_gsd, altitude)
            print(f"Validation results: {validation}")
    else:
        print(f"Test image not found: {test_image}")

if __name__ == "__main__":
    main()
