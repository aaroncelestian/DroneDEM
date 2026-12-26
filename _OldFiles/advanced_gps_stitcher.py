#!/usr/bin/env python3
"""
Advanced GPS-Constrained Image Stitcher for Aerial Surveys
Combines GPS positioning with intelligent overlap detection and template matching
"""

import cv2
import numpy as np
import pandas as pd
from pathlib import Path
import logging
from typing import List, Tuple, Optional, Dict, Any
from PIL import Image
import json
from scipy.optimize import least_squares
from scipy.signal import correlate2d
from skimage import feature, filters, transform, exposure, registration
import matplotlib.pyplot as plt

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class AdvancedGPSStitcher:
    """
    Advanced GPS-constrained stitcher that uses GPS positioning to guide
    feature matching and template correlation for aerial survey images
    """
    
    def __init__(self, metadata_csv: str, image_directory: str, max_images: int = None):
        """Initialize advanced GPS stitcher"""
        self.metadata_csv = metadata_csv
        self.image_directory = Path(image_directory)
        self.max_images = max_images
        self.df = None
        self.gsd = None
        self.registration_results = []
        self.overlap_threshold = 0.3  # Minimum overlap for registration
        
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
        
        # Sort by timestamp and limit if specified
        if 'timestamp' in gps_data.columns:
            gps_data = gps_data.sort_values('timestamp').reset_index(drop=True)
        elif 'filename' in gps_data.columns:
            gps_data = gps_data.sort_values('filename').reset_index(drop=True)
        
        if self.max_images and len(gps_data) > self.max_images:
            gps_data = gps_data.head(self.max_images).copy()
            logger.info(f"Limited to first {self.max_images} images for GPS stitching")
        
        self.df = gps_data.reset_index(drop=True)
        self._calculate_gsd()
        return self.df
    
    def _calculate_gsd(self):
        """Calculate ground sample distance from altitude and camera parameters"""
        if 'altitude_msl' in self.df.columns:
            avg_altitude = self.df['altitude_msl'].mean()
        else:
            avg_altitude = 50
        
        # DJI Mini 4 Pro camera parameters
        focal_length_mm = 6.72  # Actual focal length (not 24mm equivalent)
        sensor_width_mm = 9.6   # Actual sensor width
        image_width_px = 4000    # Standard output resolution
        
        self.gsd = (avg_altitude * sensor_width_mm) / (focal_length_mm * image_width_px)
        logger.info(f"Calculated ground sample distance: {self.gsd:.3f} m/pixel")
    
    def load_image(self, filename: str, target_width: int = 1500) -> Optional[np.ndarray]:
        """Load and resize image for processing"""
        image_path = self.image_directory / filename
        
        if not image_path.exists():
            logger.warning(f"Image file not found: {image_path}")
            return None
        
        try:
            with Image.open(image_path) as img:
                if img.mode != 'RGB':
                    img = img.convert('RGB')
                
                width, height = img.size
                if width > target_width:
                    new_height = int(height * target_width / width)
                    img = img.resize((target_width, new_height), Image.Resampling.LANCZOS)
                
                return np.array(img)
                
        except Exception as e:
            logger.warning(f"Failed to load image {image_path}: {e}")
            return None
    
    def calculate_gps_overlap(self, idx1: int, idx2: int, image_shape: Tuple[int, int]) -> Dict:
        """Calculate expected overlap between two images based on GPS positions"""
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
        
        # Calculate image footprint size in meters
        scale_factor = image_shape[1] / 4000  # Assuming original 4000px width
        gsd_scaled = self.gsd / scale_factor
        
        image_width_meters = image_shape[1] * gsd_scaled
        image_height_meters = image_shape[0] * gsd_scaled
        
        # Calculate overlap percentages
        overlap_x = max(0, 1 - abs(dx_meters) / image_width_meters)
        overlap_y = max(0, 1 - abs(dy_meters) / image_height_meters)
        overlap_area = overlap_x * overlap_y
        
        # Convert GPS offset to pixels
        dx_pixels = dx_meters / gsd_scaled
        dy_pixels = -dy_meters / gsd_scaled  # Negative because image Y is flipped
        
        return {
            'overlap_x': overlap_x,
            'overlap_y': overlap_y,
            'overlap_area': overlap_area,
            'dx_pixels': dx_pixels,
            'dy_pixels': dy_pixels,
            'dx_meters': dx_meters,
            'dy_meters': dy_meters
        }
    
    def extract_overlap_regions(self, img1: np.ndarray, img2: np.ndarray, 
                               overlap_info: Dict) -> Tuple[np.ndarray, np.ndarray, Tuple, Tuple]:
        """Extract overlapping regions from two images based on GPS positioning"""
        h, w = img1.shape[:2]
        dx_px, dy_px = overlap_info['dx_pixels'], overlap_info['dy_pixels']
        
        # Calculate overlap region bounds
        if dx_px > 0:  # img2 is to the right of img1
            x1_start = int(w - w * overlap_info['overlap_x'])
            x1_end = w
            x2_start = 0
            x2_end = int(w * overlap_info['overlap_x'])
        else:  # img2 is to the left of img1
            x1_start = 0
            x1_end = int(w * overlap_info['overlap_x'])
            x2_start = int(w - w * overlap_info['overlap_x'])
            x2_end = w
        
        if dy_px > 0:  # img2 is below img1
            y1_start = int(h - h * overlap_info['overlap_y'])
            y1_end = h
            y2_start = 0
            y2_end = int(h * overlap_info['overlap_y'])
        else:  # img2 is above img1
            y1_start = 0
            y1_end = int(h * overlap_info['overlap_y'])
            y2_start = int(h - h * overlap_info['overlap_y'])
            y2_end = h
        
        # Extract overlap regions
        region1 = img1[y1_start:y1_end, x1_start:x1_end]
        region2 = img2[y2_start:y2_end, x2_start:x2_end]
        
        bounds1 = (x1_start, y1_start, x1_end, y1_end)
        bounds2 = (x2_start, y2_start, x2_end, y2_end)
        
        return region1, region2, bounds1, bounds2
    
    def enhanced_template_matching(self, region1: np.ndarray, region2: np.ndarray) -> Dict:
        """Enhanced template matching with multiple scales and methods"""
        if region1.size == 0 or region2.size == 0:
            return None
        
        # Convert to grayscale
        if len(region1.shape) == 3:
            gray1 = cv2.cvtColor(region1, cv2.COLOR_RGB2GRAY)
            gray2 = cv2.cvtColor(region2, cv2.COLOR_RGB2GRAY)
        else:
            gray1, gray2 = region1, region2
        
        best_result = None
        max_confidence = 0
        
        # Try multiple template sizes
        h1, w1 = gray1.shape
        template_sizes = [
            int(min(h1//3, w1//3, 150)),  # Small template
            int(min(h1//2, w1//2, 200)),  # Medium template
            int(min(h1//1.5, w1//1.5, 250))  # Large template
        ]
        
        for template_size in template_sizes:
            if template_size < 50:  # Skip if too small
                continue
                
            # Extract template from center of region1
            center_y, center_x = h1//2, w1//2
            t_half = int(template_size//2)
            
            if (center_y - t_half >= 0 and center_y + t_half < h1 and
                center_x - t_half >= 0 and center_x + t_half < w1):
                
                template = gray1[center_y-t_half:center_y+t_half, 
                               center_x-t_half:center_x+t_half]
                
                # Multiple matching methods
                methods = [
                    cv2.TM_CCOEFF_NORMED,
                    cv2.TM_CCORR_NORMED,
                    cv2.TM_SQDIFF_NORMED
                ]
                
                for method in methods:
                    try:
                        result = cv2.matchTemplate(gray2, template, method)
                        
                        if method == cv2.TM_SQDIFF_NORMED:
                            min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(result)
                            confidence = 1 - min_val
                            match_loc = min_loc
                        else:
                            min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(result)
                            confidence = max_val
                            match_loc = max_loc
                        
                        if confidence > max_confidence:
                            max_confidence = confidence
                            best_result = {
                                'confidence': confidence,
                                'match_location': match_loc,
                                'template_size': template_size,
                                'method': method,
                                'template_center': (center_x, center_y)
                            }
                    
                    except Exception as e:
                        logger.warning(f"Template matching failed for size {template_size}: {e}")
                        continue
        
        return best_result
    
    def phase_correlation_registration(self, region1: np.ndarray, region2: np.ndarray) -> Optional[Dict]:
        """Phase correlation for sub-pixel registration accuracy"""
        if region1.size == 0 or region2.size == 0:
            return None
        
        # Convert to grayscale
        if len(region1.shape) == 3:
            gray1 = cv2.cvtColor(region1, cv2.COLOR_RGB2GRAY)
            gray2 = cv2.cvtColor(region2, cv2.COLOR_RGB2GRAY)
        else:
            gray1, gray2 = region1, region2
        
        # Ensure same size
        min_h = min(gray1.shape[0], gray2.shape[0])
        min_w = min(gray1.shape[1], gray2.shape[1])
        
        gray1 = gray1[:min_h, :min_w]
        gray2 = gray2[:min_h, :min_w]
        
        try:
            # Phase cross correlation
            shift, error, diffphase = registration.phase_cross_correlation(
                gray1, gray2, upsample_factor=10
            )
            
            return {
                'shift': shift,
                'error': error,
                'confidence': 1.0 - error if error < 1.0 else 0.0
            }
        
        except Exception as e:
            logger.warning(f"Phase correlation failed: {e}")
            return None
    
    def register_image_pair_gps_guided(self, img1: np.ndarray, img2: np.ndarray, 
                                      idx1: int, idx2: int) -> Optional[Dict]:
        """GPS-guided registration using overlap analysis and multiple methods"""
        
        # Calculate GPS-based overlap
        overlap_info = self.calculate_gps_overlap(idx1, idx2, img1.shape[:2])
        
        logger.info(f"GPS overlap analysis: {overlap_info['overlap_area']:.3f} area, "
                   f"({overlap_info['overlap_x']:.3f} x {overlap_info['overlap_y']:.3f})")
        
        # Skip if insufficient overlap
        if overlap_info['overlap_area'] < self.overlap_threshold:
            logger.warning(f"Insufficient GPS overlap: {overlap_info['overlap_area']:.3f} < {self.overlap_threshold}")
            return None
        
        # Extract overlap regions
        region1, region2, bounds1, bounds2 = self.extract_overlap_regions(
            img1, img2, overlap_info
        )
        
        if region1.size == 0 or region2.size == 0:
            logger.warning("Empty overlap regions extracted")
            return None
        
        logger.info(f"Overlap regions: {region1.shape} and {region2.shape}")
        
        # Try multiple registration methods
        registration_methods = []
        
        # Method 1: Phase correlation
        phase_result = self.phase_correlation_registration(region1, region2)
        if phase_result and phase_result['confidence'] > 0.1:
            registration_methods.append({
                'method': 'phase_correlation',
                'result': phase_result,
                'confidence': phase_result['confidence']
            })
        
        # Method 2: Enhanced template matching
        template_result = self.enhanced_template_matching(region1, region2)
        if template_result and template_result['confidence'] > 0.4:
            registration_methods.append({
                'method': 'template_matching',
                'result': template_result,
                'confidence': template_result['confidence']
            })
        
        # Select best method
        if not registration_methods:
            logger.warning("No registration methods succeeded")
            return None
        
        best_method = max(registration_methods, key=lambda x: x['confidence'])
        
        # Calculate final transformation
        if best_method['method'] == 'phase_correlation':
            shift = best_method['result']['shift']
            # Adjust shift for overlap region position
            shift_x = shift[1] + bounds2[0] - bounds1[0]
            shift_y = shift[0] + bounds2[1] - bounds1[1]
        
        elif best_method['method'] == 'template_matching':
            match_loc = best_method['result']['match_location']
            template_center = best_method['result']['template_center']
            # Calculate shift from template center to match location
            shift_x = match_loc[0] + bounds2[0] - (template_center[0] + bounds1[0])
            shift_y = match_loc[1] + bounds2[1] - (template_center[1] + bounds1[1])
        
        # Create transformation matrix
        transform = np.array([
            [1, 0, shift_x],
            [0, 1, shift_y],
            [0, 0, 1]
        ], dtype=np.float32)
        
        return {
            'method': f'gps_guided_{best_method["method"]}',
            'transform': transform,
            'confidence': best_method['confidence'],
            'overlap_info': overlap_info,
            'shift': (shift_y, shift_x)
        }
    
    def create_gps_guided_mosaic(self, output_size: Tuple[int, int] = (8000, 6000)) -> np.ndarray:
        """Create mosaic using GPS-guided registration"""
        logger.info("Creating GPS-guided mosaic with intelligent overlap detection...")
        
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
        
        # Process remaining images
        for i in range(1, len(self.df)):
            filename = self.df.iloc[i]['filename']
            curr_img = self.load_image(filename)
            
            if curr_img is None:
                logger.warning(f"Skipping image {filename} - could not load")
                continue
            
            logger.info(f"Processing image {i+1}/{len(self.df)}: {filename}")
            
            # GPS-guided registration
            registration_result = self.register_image_pair_gps_guided(prev_img, curr_img, i-1, i)
            
            if registration_result is not None:
                # Apply registration result
                transform = registration_result['transform']
                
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
                
                logger.info(f"Successfully registered using {registration_result['method']} "
                          f"(confidence: {registration_result['confidence']:.3f})")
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
        logger.info("Generating advanced GPS-guided mosaic...")
        
        # Create mosaic
        mosaic = self.create_gps_guided_mosaic(mosaic_size)
        
        # Save as high-quality PNG
        output_path = Path(output_path)
        mosaic_pil = Image.fromarray(mosaic)
        mosaic_pil.save(output_path, format='PNG', optimize=True)
        
        logger.info(f"Advanced GPS-guided mosaic saved: {output_path}")
        return str(output_path)
    
    def generate_registration_report(self, output_dir: str) -> str:
        """Generate detailed report about the GPS-guided registration process"""
        report_path = Path(output_dir) / "advanced_gps_registration_report.txt"
        
        with open(report_path, 'w') as f:
            f.write("ADVANCED GPS-GUIDED REGISTRATION REPORT\n")
            f.write("=" * 50 + "\n\n")
            
            f.write("DATASET INFORMATION\n")
            f.write("-" * 20 + "\n")
            f.write(f"Total images processed: {len(self.df) if self.df is not None else 0}\n")
            f.write(f"Ground sample distance: {self.gsd:.4f} m/pixel\n")
            f.write(f"Successful registrations: {len(self.registration_results)}\n")
            f.write(f"Success rate: {len(self.registration_results)/len(self.df)*100:.1f}%\n")
            f.write(f"Overlap threshold: {self.overlap_threshold:.2f}\n")
            
            f.write(f"\nREGISTRATION METHODS\n")
            f.write("-" * 20 + "\n")
            f.write("1. GPS-guided phase correlation\n")
            f.write("2. GPS-guided template matching\n")
            f.write("3. Intelligent overlap region extraction\n")
            f.write("4. Multi-scale template matching\n")
            
            f.write(f"\nREGISTRATION RESULTS\n")
            f.write("-" * 20 + "\n")
            
            method_counts = {}
            for result in self.registration_results:
                method = result['registration']['method']
                method_counts[method] = method_counts.get(method, 0) + 1
                
                f.write(f"Image {result['image_index']}: {result['filename']}\n")
                f.write(f"  Method: {method}\n")
                f.write(f"  Confidence: {result['registration']['confidence']:.3f}\n")
                if 'overlap_info' in result['registration']:
                    overlap = result['registration']['overlap_info']
                    f.write(f"  GPS overlap: {overlap['overlap_area']:.3f} ({overlap['overlap_x']:.3f} x {overlap['overlap_y']:.3f})\n")
                f.write("\n")
            
            f.write(f"METHOD SUMMARY\n")
            f.write("-" * 20 + "\n")
            for method, count in method_counts.items():
                f.write(f"{method}: {count} images\n")
        
        logger.info(f"Registration report saved to: {report_path}")
        return str(report_path)


def main():
    """Example usage of the Advanced GPS Stitcher"""
    stitcher = AdvancedGPSStitcher(
        metadata_csv="image_metadata_with_xmp_corrected_gps_coordinates.csv",
        image_directory="/path/to/images",
        max_images=50
    )
    
    try:
        # Load metadata
        stitcher.load_metadata()
        
        # Create and save mosaic
        print("Creating advanced GPS-guided mosaic...")
        output_path = stitcher.save_mosaic("advanced_gps_mosaic.png", (8000, 6000))
        print(f"Mosaic saved: {output_path}")
        
    except Exception as e:
        print(f"Error creating advanced GPS mosaic: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
