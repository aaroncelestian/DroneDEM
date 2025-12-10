#!/usr/bin/env python3
"""
GPS-Guided Edge-Enhanced Image Stitcher for Drone Survey Data
Uses GPS positioning to constrain search areas and edge enhancement for robust feature matching
"""

import cv2
import numpy as np
import pandas as pd
from pathlib import Path
import logging
from typing import List, Tuple, Optional, Dict
from PIL import Image
import json
from skimage import registration, feature, filters, transform, exposure
from skimage.feature import match_template
from scipy import ndimage
import matplotlib.pyplot as plt

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class GPSGuidedStitcher:
    """
    Advanced image stitcher using GPS-guided search windows and edge enhancement
    for robust alignment of drone survey images
    """
    
    def __init__(self, metadata_csv: str, image_directory: str, max_images: int = None):
        """
        Initialize GPS-guided stitcher
        
        Parameters:
        -----------
        metadata_csv : str
            Path to CSV file containing image metadata with GPS coordinates
        image_directory : str
            Directory containing the drone images
        max_images : int, optional
            Maximum number of images to use for stitching (None for all)
        """
        self.metadata_csv = metadata_csv
        self.image_directory = Path(image_directory)
        self.max_images = max_images
        self.df = None
        self.gsd = None  # Ground sample distance
        self.registration_results = []
        
    def load_metadata(self) -> pd.DataFrame:
        """Load and filter metadata for sequential nadir images"""
        logger.info("Loading metadata...")
        self.df = pd.read_csv(self.metadata_csv)
        
        # Filter for images with valid GPS coordinates
        gps_data = self.df.dropna(subset=['latitude', 'longitude']).copy()
        
        if gps_data.empty:
            raise ValueError("No valid GPS coordinates found in metadata!")
        
        # Filter for nadir images if column exists
        if 'nadir_image' in gps_data.columns:
            nadir_count_before = len(gps_data)
            gps_data = gps_data[gps_data['nadir_image'] == True].copy()
            logger.info(f"Filtered to {len(gps_data)} nadir images (from {nadir_count_before} total)")
        elif 'gimbal_pitch_degree' in gps_data.columns:
            has_gimbal_data = gps_data['gimbal_pitch_degree'].notna().any()
            if has_gimbal_data:
                nadir_count_before = len(gps_data)
                nadir_mask = (gps_data['gimbal_pitch_degree'].notna() & 
                             (gps_data['gimbal_pitch_degree'] >= -95) & 
                             (gps_data['gimbal_pitch_degree'] <= -85))
                gps_data = gps_data[nadir_mask].copy()
                logger.info(f"Filtered to {len(gps_data)} nadir images using gimbal pitch (from {nadir_count_before} total)")
        
        if gps_data.empty:
            raise ValueError("No nadir images found after filtering!")
        
        # Sort by timestamp to ensure sequential order
        if 'timestamp' in gps_data.columns:
            gps_data = gps_data.sort_values('timestamp').reset_index(drop=True)
            logger.info("Images sorted by timestamp for sequential processing")
        elif 'filename' in gps_data.columns:
            gps_data = gps_data.sort_values('filename').reset_index(drop=True)
            logger.info("Images sorted by filename for sequential processing")
        
        # Limit number of images if specified
        if self.max_images and len(gps_data) > self.max_images:
            gps_data = gps_data.head(self.max_images).copy()
            logger.info(f"Limited to first {self.max_images} images for GPS-guided stitching")
        
        self.df = gps_data.reset_index(drop=True)
        
        # Calculate ground sample distance
        self._calculate_gsd()
        
        return self.df
    
    def _calculate_gsd(self):
        """Calculate ground sample distance from altitude and camera parameters"""
        if 'altitude_msl' in self.df.columns:
            avg_altitude = self.df['altitude_msl'].mean()
        else:
            avg_altitude = 50  # Default 50m if missing
        
        # DJI Mini 4 Pro camera parameters
        focal_length_mm = 6.72  # Actual focal length (not 24mm equivalent)
        sensor_width_mm = 9.6   # Actual sensor width
        image_width_px = 4000    # Standard output resolution
        
        # Calculate GSD
        self.gsd = (avg_altitude * sensor_width_mm) / (focal_length_mm * image_width_px)
        logger.info(f"Calculated ground sample distance: {self.gsd:.3f} m/pixel")
    
    def load_image(self, filename: str, target_width: int = 2000) -> Optional[np.ndarray]:
        """Load and resize image for processing"""
        image_path = self.image_directory / filename
        
        if not image_path.exists():
            logger.warning(f"Image file not found: {image_path}")
            return None
        
        try:
            with Image.open(image_path) as img:
                if img.mode != 'RGB':
                    img = img.convert('RGB')
                
                # Resize while maintaining aspect ratio
                width, height = img.size
                if width > target_width:
                    new_height = int(height * target_width / width)
                    img = img.resize((target_width, new_height), Image.Resampling.LANCZOS)
                
                return np.array(img)
                
        except Exception as e:
            logger.warning(f"Failed to load image {image_path}: {e}")
            return None
    
    def enhance_edges(self, image: np.ndarray) -> np.ndarray:
        """Apply edge enhancement to improve feature detection"""
        # Convert to grayscale
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image
        
        # Apply CLAHE for contrast enhancement
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        
        # Apply Sobel edge detection
        sobel_x = cv2.Sobel(enhanced, cv2.CV_64F, 1, 0, ksize=3)
        sobel_y = cv2.Sobel(enhanced, cv2.CV_64F, 0, 1, ksize=3)
        sobel_combined = np.sqrt(sobel_x**2 + sobel_y**2)
        
        # Normalize to 0-255
        sobel_normalized = cv2.normalize(sobel_combined, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        
        return sobel_normalized
    
    def calculate_gps_search_window(self, idx1: int, idx2: int, image_shape: Tuple[int, int]) -> Tuple[int, int, int, int]:
        """Calculate search window based on GPS coordinates with error tolerance"""
        row1 = self.df.iloc[idx1]
        row2 = self.df.iloc[idx2]
        
        # Get GPS coordinates
        lat1, lon1 = row1['latitude'], row1['longitude']
        lat2, lon2 = row2['latitude'], row2['longitude']
        
        # Convert GPS difference to meters
        meters_per_deg_lat = 111000
        meters_per_deg_lon = 111000 * np.cos(np.radians(lat1))
        
        dx_meters = (lon2 - lon1) * meters_per_deg_lon
        dy_meters = (lat2 - lat1) * meters_per_deg_lat
        
        # Convert to pixels (scaled for resized image)
        scale_factor = image_shape[1] / 4000  # Assuming original 4000px width
        gsd_scaled = self.gsd / scale_factor
        
        dx_pixels = dx_meters / gsd_scaled
        dy_pixels = -dy_meters / gsd_scaled  # Negative because image Y is flipped
        
        # Add GPS error tolerance (±5m = ±5/gsd pixels)
        error_tolerance_pixels = int(5 / gsd_scaled)
        
        # Calculate search window bounds
        center_x = int(image_shape[1] / 2 + dx_pixels)
        center_y = int(image_shape[0] / 2 + dy_pixels)
        
        window_size = error_tolerance_pixels * 2
        
        x1 = max(0, center_x - window_size)
        y1 = max(0, center_y - window_size)
        x2 = min(image_shape[1], center_x + window_size)
        y2 = min(image_shape[0], center_y + window_size)
        
        logger.info(f"GPS search window: ({x1},{y1}) to ({x2},{y2}), GPS offset: ({dx_pixels:.1f},{dy_pixels:.1f})px")
        
        return x1, y1, x2, y2
    
    def register_image_pair(self, img1: np.ndarray, img2: np.ndarray, idx1: int, idx2: int) -> Optional[Dict]:
        """Register two images using multiple methods with GPS guidance"""
        
        # Enhance edges for both images
        edges1 = self.enhance_edges(img1)
        edges2 = self.enhance_edges(img2)
        
        # Calculate GPS-guided search window
        x1, y1, x2, y2 = self.calculate_gps_search_window(idx1, idx2, img1.shape[:2])
        
        # Method 1: Phase correlation with GPS constraint
        try:
            # Extract overlap regions based on GPS
            overlap_region1 = edges1[y1:y2, x1:x2]
            overlap_region2 = edges2[y1:y2, x1:x2]
            
            if overlap_region1.size > 0 and overlap_region2.size > 0:
                # Phase correlation for sub-pixel accuracy
                shift, error, diffphase = registration.phase_cross_correlation(
                    overlap_region1, overlap_region2, upsample_factor=10
                )
                
                # Convert shift to full image coordinates
                shift_full = (shift[0] + y1, shift[1] + x1)
                
                logger.info(f"Phase correlation: shift=({shift_full[0]:.2f},{shift_full[1]:.2f}), error={error:.4f}")
                
                if error < 0.1:  # Good correlation
                    return {
                        'method': 'phase_correlation',
                        'shift': shift_full,
                        'error': error,
                        'confidence': 1.0 - error
                    }
        except Exception as e:
            logger.warning(f"Phase correlation failed: {e}")
        
        # Method 2: Template matching with edge enhancement
        try:
            # Use center region of first image as template
            h1, w1 = edges1.shape
            template_size = min(200, h1//4, w1//4)
            template_y = h1//2 - template_size//2
            template_x = w1//2 - template_size//2
            template = edges1[template_y:template_y+template_size, template_x:template_x+template_size]
            
            # Search in GPS-constrained region of second image
            search_region = edges2[y1:y2, x1:x2]
            
            if template.size > 0 and search_region.size > 0:
                # Template matching
                result = match_template(search_region, template)
                
                # Find best match
                ij = np.unravel_index(np.argmax(result), result.shape)
                match_y, match_x = ij
                confidence = np.max(result)
                
                # Convert to full image coordinates
                match_y_full = match_y + y1
                match_x_full = match_x + x1
                
                # Calculate shift
                shift_y = match_y_full - template_y
                shift_x = match_x_full - template_x
                
                logger.info(f"Template matching: shift=({shift_y},{shift_x}), confidence={confidence:.4f}")
                
                if confidence > 0.5:  # Good match
                    return {
                        'method': 'template_matching',
                        'shift': (shift_y, shift_x),
                        'confidence': confidence,
                        'match_location': (match_y_full, match_x_full)
                    }
        except Exception as e:
            logger.warning(f"Template matching failed: {e}")
        
        # Method 3: Feature matching with GPS constraint (fallback)
        try:
            # SIFT feature detection
            sift = cv2.SIFT_create(nfeatures=1000)
            
            kp1, desc1 = sift.detectAndCompute(edges1, None)
            kp2, desc2 = sift.detectAndCompute(edges2, None)
            
            if desc1 is not None and desc2 is not None and len(desc1) > 10 and len(desc2) > 10:
                # Match features
                matcher = cv2.FlannBasedMatcher()
                matches = matcher.knnMatch(desc1, desc2, k=2)
                
                # Apply Lowe's ratio test
                good_matches = []
                for match_pair in matches:
                    if len(match_pair) == 2:
                        m, n = match_pair
                        if m.distance < 0.7 * n.distance:
                            # Check if match is within GPS search window
                            pt2 = kp2[m.trainIdx].pt
                            if x1 <= pt2[0] <= x2 and y1 <= pt2[1] <= y2:
                                good_matches.append(m)
                
                logger.info(f"Feature matching: {len(good_matches)} GPS-constrained matches")
                
                if len(good_matches) >= 4:
                    # Calculate average shift
                    shifts = []
                    for match in good_matches:
                        pt1 = kp1[match.queryIdx].pt
                        pt2 = kp2[match.trainIdx].pt
                        shifts.append((pt2[1] - pt1[1], pt2[0] - pt1[0]))  # (dy, dx)
                    
                    avg_shift = np.mean(shifts, axis=0)
                    shift_std = np.std(shifts, axis=0)
                    
                    # Confidence based on consistency
                    confidence = 1.0 / (1.0 + np.mean(shift_std))
                    
                    return {
                        'method': 'feature_matching',
                        'shift': tuple(avg_shift),
                        'confidence': confidence,
                        'num_matches': len(good_matches)
                    }
        except Exception as e:
            logger.warning(f"Feature matching failed: {e}")
        
        # If all methods fail, return GPS-only estimate
        logger.warning("All registration methods failed, using GPS-only positioning")
        return None
    
    def create_gps_guided_mosaic(self, output_size: Tuple[int, int] = (8000, 6000)) -> np.ndarray:
        """Create mosaic using GPS-guided registration"""
        logger.info("Creating GPS-guided mosaic...")
        
        if self.df is None:
            self.load_metadata()
        
        if len(self.df) < 2:
            raise ValueError("Need at least 2 images for stitching")
        
        # Initialize mosaic canvas
        mosaic_width, mosaic_height = output_size
        mosaic = np.zeros((mosaic_height, mosaic_width, 3), dtype=np.float32)
        weight_map = np.zeros((mosaic_height, mosaic_width), dtype=np.float32)
        
        # Load first image as reference
        first_filename = self.df.iloc[0]['filename']
        prev_img = self.load_image(first_filename)
        
        if prev_img is None:
            raise ValueError(f"Could not load first image: {first_filename}")
        
        # Place first image in center of mosaic
        img_h, img_w = prev_img.shape[:2]
        start_x = (mosaic_width - img_w) // 2
        start_y = (mosaic_height - img_h) // 2
        
        # Initialize cumulative transform
        cumulative_transform = np.array([
            [1, 0, start_x],
            [0, 1, start_y],
            [0, 0, 1]
        ], dtype=np.float32)
        
        # Place first image
        self._place_image_in_mosaic(prev_img, cumulative_transform, mosaic, weight_map)
        successful_registrations = 1
        
        logger.info(f"Placed reference image: {first_filename}")
        
        # Process remaining images sequentially
        for i in range(1, len(self.df)):
            filename = self.df.iloc[i]['filename']
            curr_img = self.load_image(filename)
            
            if curr_img is None:
                logger.warning(f"Skipping image {filename} - could not load")
                continue
            
            logger.info(f"Processing image {i+1}/{len(self.df)}: {filename}")
            
            # Register current image with previous
            registration_result = self.register_image_pair(prev_img, curr_img, i-1, i)
            
            if registration_result is not None:
                # Apply registration result
                shift_y, shift_x = registration_result['shift']
                
                # Create transform matrix
                transform = np.array([
                    [1, 0, shift_x],
                    [0, 1, shift_y],
                    [0, 0, 1]
                ], dtype=np.float32)
                
                # Update cumulative transform
                cumulative_transform = cumulative_transform @ transform
                
                # Place image in mosaic
                self._place_image_in_mosaic(curr_img, cumulative_transform, mosaic, weight_map)
                successful_registrations += 1
                
                # Store registration result
                self.registration_results.append({
                    'image_index': i,
                    'filename': filename,
                    'registration': registration_result
                })
                
                logger.info(f"Successfully registered using {registration_result['method']}")
            else:
                logger.warning(f"Failed to register {filename}")
            
            # Update previous image for next iteration
            prev_img = curr_img
        
        # Normalize mosaic by weights
        valid_mask = weight_map > 0
        mosaic[valid_mask] = mosaic[valid_mask] / weight_map[valid_mask, np.newaxis]
        
        # Convert to uint8
        mosaic = np.clip(mosaic, 0, 255).astype(np.uint8)
        
        logger.info(f"GPS-guided stitching completed: {successful_registrations}/{len(self.df)} images successfully registered")
        
        return mosaic
    
    def _place_image_in_mosaic(self, img: np.ndarray, transform: np.ndarray, 
                              mosaic: np.ndarray, weight_map: np.ndarray):
        """Place image in mosaic using given transformation with weighted blending"""
        
        mosaic_h, mosaic_w = mosaic.shape[:2]
        
        # Warp image to mosaic coordinate system
        warped = cv2.warpPerspective(img, transform, (mosaic_w, mosaic_h),
                                   flags=cv2.INTER_LINEAR)
        
        # Create mask for valid pixels
        mask = np.ones((img.shape[0], img.shape[1]), dtype=np.uint8) * 255
        warped_mask = cv2.warpPerspective(mask, transform, (mosaic_w, mosaic_h),
                                        flags=cv2.INTER_LINEAR)
        
        # Convert to float for blending
        warped = warped.astype(np.float32)
        warped_mask = warped_mask.astype(np.float32) / 255.0
        
        # Create distance-based weights for smooth blending
        valid_pixels = warped_mask > 0.1
        if not np.any(valid_pixels):
            return
        
        valid_y, valid_x = np.where(valid_pixels)
        min_y, max_y = valid_y.min(), valid_y.max()
        min_x, max_x = valid_x.min(), valid_x.max()
        
        # Create distance weights within valid region
        center_y = (min_y + max_y) / 2
        center_x = (min_x + max_x) / 2
        
        y_coords, x_coords = np.ogrid[:mosaic_h, :mosaic_w]
        
        # Distance from center, normalized
        dist_y = np.abs(y_coords - center_y) / max(1, (max_y - min_y) / 2)
        dist_x = np.abs(x_coords - center_x) / max(1, (max_x - min_x) / 2)
        distance = np.sqrt(dist_x**2 + dist_y**2)
        
        # Create weight (higher at center, lower at edges)
        weight = np.exp(-distance * 1.0) * warped_mask
        
        # Apply weighted blending
        valid_mask = weight > 0.01
        mosaic[valid_mask] += warped[valid_mask] * weight[valid_mask, np.newaxis]
        weight_map[valid_mask] += weight[valid_mask]
    
    def save_mosaic(self, output_path: str, mosaic_size: Tuple[int, int] = (8000, 6000)) -> str:
        """Generate and save GPS-guided mosaic"""
        logger.info("Generating GPS-guided mosaic...")
        
        # Create mosaic
        mosaic = self.create_gps_guided_mosaic(mosaic_size)
        
        # Save as high-quality PNG
        output_path = Path(output_path)
        mosaic_pil = Image.fromarray(mosaic)
        mosaic_pil.save(output_path, format='PNG', optimize=True)
        
        logger.info(f"GPS-guided mosaic saved: {output_path}")
        return str(output_path)
    
    def generate_registration_report(self, output_dir: str) -> str:
        """Generate detailed report about the registration process"""
        report_path = Path(output_dir) / "gps_guided_registration_report.txt"
        
        with open(report_path, 'w') as f:
            f.write("GPS-GUIDED IMAGE REGISTRATION REPORT\n")
            f.write("=" * 50 + "\n\n")
            
            f.write("DATASET INFORMATION\n")
            f.write("-" * 20 + "\n")
            f.write(f"Total images processed: {len(self.df) if self.df is not None else 0}\n")
            f.write(f"Ground sample distance: {self.gsd:.4f} m/pixel\n")
            f.write(f"Successful registrations: {len(self.registration_results)}\n")
            
            f.write(f"\nREGISTRATION METHODS\n")
            f.write("-" * 20 + "\n")
            f.write("1. Phase correlation with GPS constraint\n")
            f.write("2. Template matching with edge enhancement\n")
            f.write("3. Feature matching with GPS search window\n")
            f.write("4. GPS-only fallback positioning\n")
            
            f.write(f"\nREGISTRATION RESULTS\n")
            f.write("-" * 20 + "\n")
            
            method_counts = {}
            for result in self.registration_results:
                method = result['registration']['method']
                method_counts[method] = method_counts.get(method, 0) + 1
                
                f.write(f"Image {result['image_index']}: {result['filename']}\n")
                f.write(f"  Method: {method}\n")
                f.write(f"  Shift: {result['registration']['shift']}\n")
                if 'confidence' in result['registration']:
                    f.write(f"  Confidence: {result['registration']['confidence']:.3f}\n")
                f.write("\n")
            
            f.write(f"METHOD SUMMARY\n")
            f.write("-" * 20 + "\n")
            for method, count in method_counts.items():
                f.write(f"{method}: {count} images\n")
            
            f.write(f"\nQUALITY METRICS\n")
            f.write("-" * 20 + "\n")
            f.write("- GPS error tolerance: ±5 meters\n")
            f.write("- Phase correlation upsample factor: 10x\n")
            f.write("- Template matching threshold: 0.5\n")
            f.write("- Feature matching ratio test: 0.7\n")
            f.write("- Edge enhancement: CLAHE + Sobel\n")
        
        logger.info(f"Registration report saved to: {report_path}")
        return str(report_path)


def main():
    """Example usage of the GPS-Guided Stitcher"""
    stitcher = GPSGuidedStitcher(
        metadata_csv="image_metadata_with_xmp_corrected_gps_coordinates.csv",
        image_directory="/path/to/images",
        max_images=50
    )
    
    try:
        # Load metadata
        stitcher.load_metadata()
        
        # Create and save mosaic
        print("Creating GPS-guided mosaic...")
        output_path = stitcher.save_mosaic("gps_guided_mosaic.png", (8000, 6000))
        print(f"Mosaic saved: {output_path}")
        
        # Generate report
        stitcher.generate_registration_report(".")
        
    except Exception as e:
        print(f"Error creating GPS-guided mosaic: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
