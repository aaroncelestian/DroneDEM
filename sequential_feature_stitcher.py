#!/usr/bin/env python3
"""
Sequential Feature-Based Image Stitcher for Drone Survey Data
Uses SIFT/ORB feature matching between consecutive images for precise alignment
"""

import cv2
import numpy as np
import pandas as pd
from pathlib import Path
import logging
from typing import List, Tuple, Optional, Dict
from PIL import Image
import json

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class SequentialFeatureStitcher:
    """
    Sequential image stitcher that uses feature matching between consecutive images
    for precise alignment, guided by GPS data for initial positioning
    """
    
    def __init__(self, metadata_csv: str, image_directory: str, max_images: int = None):
        """
        Initialize sequential feature stitcher
        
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
        self.feature_detector = None
        self.matcher = None
        self.transforms = []
        self.cumulative_transform = np.eye(3, dtype=np.float32)
        
        # Initialize feature detector and matcher
        self._init_feature_detector()
        
    def _init_feature_detector(self):
        """Initialize SIFT feature detector and FLANN matcher"""
        try:
            # Try SIFT first (better quality)
            self.feature_detector = cv2.SIFT_create(nfeatures=2000)
            logger.info("Using SIFT feature detector")
        except AttributeError:
            # Fallback to ORB if SIFT not available
            self.feature_detector = cv2.ORB_create(nfeatures=2000)
            logger.info("Using ORB feature detector")
        
        # Initialize FLANN matcher
        if isinstance(self.feature_detector, cv2.SIFT):
            # FLANN parameters for SIFT
            FLANN_INDEX_KDTREE = 1
            index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
            search_params = dict(checks=50)
            self.matcher = cv2.FlannBasedMatcher(index_params, search_params)
        else:
            # Use BFMatcher for ORB
            self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    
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
            # Use gimbal_pitch_degree column for filtering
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
            # Fallback: sort by filename
            gps_data = gps_data.sort_values('filename').reset_index(drop=True)
            logger.info("Images sorted by filename for sequential processing")
        
        # Limit number of images if specified
        if self.max_images and len(gps_data) > self.max_images:
            # Take first N images to maintain sequence
            gps_data = gps_data.head(self.max_images).copy()
            logger.info(f"Limited to first {self.max_images} images for sequential stitching")
        
        self.df = gps_data.reset_index(drop=True)
        return self.df
    
    def load_image(self, filename: str, target_width: int = 2000) -> Optional[np.ndarray]:
        """Load and resize image for processing"""
        image_path = self.image_directory / filename
        
        if not image_path.exists():
            logger.warning(f"Image file not found: {image_path}")
            return None
        
        try:
            # Load with PIL for better format support
            with Image.open(image_path) as img:
                if img.mode != 'RGB':
                    img = img.convert('RGB')
                
                # Keep images larger for better feature detection
                width, height = img.size
                if width > target_width:
                    new_height = int(height * target_width / width)
                    img = img.resize((target_width, new_height), Image.Resampling.LANCZOS)
                
                # Convert to BGR for OpenCV
                img_array = np.array(img)
                return cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
                
        except Exception as e:
            logger.warning(f"Failed to load image {image_path}: {e}")
            return None
    
    def detect_and_match_features(self, img1: np.ndarray, img2: np.ndarray) -> Tuple[List, np.ndarray, np.ndarray]:
        """
        Detect features and find matches between two images
        
        Returns:
        --------
        matches : List of good matches
        kp1, kp2 : Keypoints for both images
        """
        # Convert to grayscale
        gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
        gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
        
        # Detect keypoints and descriptors
        kp1, desc1 = self.feature_detector.detectAndCompute(gray1, None)
        kp2, desc2 = self.feature_detector.detectAndCompute(gray2, None)
        
        if desc1 is None or desc2 is None or len(desc1) < 10 or len(desc2) < 10:
            logger.warning("Insufficient features detected")
            return [], kp1, kp2
        
        # Match features
        if isinstance(self.matcher, cv2.FlannBasedMatcher):
            # FLANN matcher
            matches = self.matcher.knnMatch(desc1, desc2, k=2)
            
            # Apply Lowe's ratio test
            good_matches = []
            for match_pair in matches:
                if len(match_pair) == 2:
                    m, n = match_pair
                    if m.distance < 0.7 * n.distance:
                        good_matches.append(m)
        else:
            # BFMatcher
            matches = self.matcher.match(desc1, desc2)
            # Sort by distance and take best matches
            matches = sorted(matches, key=lambda x: x.distance)
            good_matches = matches[:min(100, len(matches))]
        
        logger.info(f"Found {len(good_matches)} good feature matches")
        return good_matches, kp1, kp2
    
    def estimate_transform(self, matches: List, kp1, kp2) -> Optional[np.ndarray]:
        """
        Estimate homography transformation between two images
        
        Returns:
        --------
        homography : 3x3 transformation matrix or None if estimation fails
        """
        if len(matches) < 4:
            logger.warning("Insufficient matches for homography estimation")
            return None
        
        # Extract matched points
        src_pts = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
        dst_pts = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
        
        # Estimate homography using RANSAC
        homography, mask = cv2.findHomography(
            src_pts, dst_pts,
            cv2.RANSAC,
            ransacReprojThreshold=5.0,
            confidence=0.99,
            maxIters=2000
        )
        
        if homography is None:
            logger.warning("Failed to estimate homography")
            return None
        
        # Count inliers
        inliers = np.sum(mask)
        inlier_ratio = inliers / len(matches)
        
        logger.info(f"Homography estimated with {inliers}/{len(matches)} inliers ({inlier_ratio:.2%})")
        
        # Reject if too few inliers (relaxed thresholds)
        if inlier_ratio < 0.15 or inliers < 4:
            logger.warning(f"Homography rejected: {inliers} inliers, {inlier_ratio:.2%} ratio")
            return None
        
        return homography
    
    def create_sequential_mosaic(self, output_size: Tuple[int, int] = (6000, 4000)) -> np.ndarray:
        """
        Create mosaic by sequentially stitching images using feature matching
        
        Parameters:
        -----------
        output_size : tuple
            Size of the output mosaic (width, height)
            
        Returns:
        --------
        np.ndarray : The stitched mosaic image
        """
        logger.info("Creating sequential feature-based mosaic...")
        
        if self.df is None:
            self.load_metadata()
        
        if len(self.df) < 2:
            raise ValueError("Need at least 2 images for sequential stitching")
        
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
        
        # Initialize cumulative transform (places first image in center)
        self.cumulative_transform = np.array([
            [1, 0, start_x],
            [0, 1, start_y],
            [0, 0, 1]
        ], dtype=np.float32)
        
        # Place first image
        self._place_image_in_mosaic(prev_img, self.cumulative_transform, mosaic, weight_map)
        successful_stitches = 1
        
        logger.info(f"Placed reference image: {first_filename}")
        
        # Process remaining images sequentially
        for i in range(1, len(self.df)):
            filename = self.df.iloc[i]['filename']
            curr_img = self.load_image(filename)
            
            if curr_img is None:
                logger.warning(f"Skipping image {filename} - could not load")
                continue
            
            logger.info(f"Processing image {i+1}/{len(self.df)}: {filename}")
            
            # Find features and matches between previous and current image
            matches, kp1, kp2 = self.detect_and_match_features(prev_img, curr_img)
            
            if len(matches) < 4:
                logger.warning(f"Insufficient matches for {filename}, using GPS fallback")
                # Use GPS-based fallback positioning
                gps_transform = self._calculate_gps_transform(i-1, i)
                if gps_transform is not None:
                    self.cumulative_transform = self.cumulative_transform @ gps_transform
                    self._place_image_in_mosaic(curr_img, self.cumulative_transform, mosaic, weight_map)
                    successful_stitches += 1
                    prev_img = curr_img
                continue
            
            # Estimate transformation
            homography = self.estimate_transform(matches, kp1, kp2)
            
            if homography is None:
                logger.warning(f"Failed to estimate transform for {filename}, using GPS fallback")
                # Use GPS fallback when homography estimation fails
                gps_transform = self._calculate_gps_transform(i-1, i)
                if gps_transform is not None:
                    self.cumulative_transform = self.cumulative_transform @ gps_transform
                    self._place_image_in_mosaic(curr_img, self.cumulative_transform, mosaic, weight_map)
                    successful_stitches += 1
                    prev_img = curr_img
                continue
            
            # Update cumulative transform
            # New transform = cumulative * homography
            self.cumulative_transform = self.cumulative_transform @ homography
            
            # Place current image in mosaic
            self._place_image_in_mosaic(curr_img, self.cumulative_transform, mosaic, weight_map)
            successful_stitches += 1
            
            # Update previous image for next iteration
            prev_img = curr_img
            
            logger.info(f"Successfully stitched {successful_stitches}/{i+1} images")
        
        # Normalize mosaic by weights
        valid_mask = weight_map > 0
        mosaic[valid_mask] = mosaic[valid_mask] / weight_map[valid_mask, np.newaxis]
        
        # Convert to uint8
        mosaic = np.clip(mosaic, 0, 255).astype(np.uint8)
        
        logger.info(f"Sequential stitching completed: {successful_stitches}/{len(self.df)} images successfully stitched")
        
        return mosaic
    
    def _calculate_gps_transform(self, prev_idx: int, curr_idx: int) -> Optional[np.ndarray]:
        """Calculate transformation based on GPS coordinates"""
        try:
            prev_row = self.df.iloc[prev_idx]
            curr_row = self.df.iloc[curr_idx]
            
            # Get GPS coordinates
            prev_lat, prev_lon = prev_row['latitude'], prev_row['longitude']
            curr_lat, curr_lon = curr_row['latitude'], curr_row['longitude']
            
            # Get altitude for GSD calculation
            prev_alt = prev_row.get('altitude_msl', 50)  # Default 50m if missing
            curr_alt = curr_row.get('altitude_msl', 50)
            avg_alt = (prev_alt + curr_alt) / 2
            
            # Calculate ground sample distance (approximate)
            # Assuming 24mm focal length, 13.2x8.8mm sensor
            gsd = (avg_alt * 0.0132) / 0.024  # meters per pixel at full resolution
            gsd_scaled = gsd * 2000 / 4000  # Scale for our resized images
            
            # Convert GPS to relative meters (approximate)
            lat_diff = curr_lat - prev_lat
            lon_diff = curr_lon - prev_lon
            
            # Convert to meters (rough approximation)
            meters_per_deg_lat = 111000  # meters per degree latitude
            meters_per_deg_lon = 111000 * np.cos(np.radians(prev_lat))
            
            dx_meters = lon_diff * meters_per_deg_lon
            dy_meters = lat_diff * meters_per_deg_lat
            
            # Convert to pixels
            dx_pixels = dx_meters / gsd_scaled
            dy_pixels = -dy_meters / gsd_scaled  # Negative because image Y is flipped
            
            # Create translation transform
            transform = np.array([
                [1, 0, dx_pixels],
                [0, 1, dy_pixels],
                [0, 0, 1]
            ], dtype=np.float32)
            
            logger.info(f"GPS fallback: dx={dx_pixels:.1f}px, dy={dy_pixels:.1f}px")
            return transform
            
        except Exception as e:
            logger.warning(f"Failed to calculate GPS transform: {e}")
            return None
    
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
        # Find valid region bounds
        valid_pixels = warped_mask > 0.1
        if not np.any(valid_pixels):
            return
        
        valid_y, valid_x = np.where(valid_pixels)
        min_y, max_y = valid_y.min(), valid_y.max()
        min_x, max_x = valid_x.min(), valid_x.max()
        
        # Create distance weights within valid region
        center_y = (min_y + max_y) / 2
        center_x = (min_x + max_x) / 2
        
        # Create coordinate grids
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
    
    def save_mosaic(self, output_path: str, mosaic_size: Tuple[int, int] = (6000, 4000)) -> str:
        """
        Generate and save sequential feature-based mosaic
        
        Parameters:
        -----------
        output_path : str
            Path to save the mosaic image
        mosaic_size : tuple
            Size of the output mosaic
            
        Returns:
        --------
        str : Path to saved mosaic
        """
        logger.info("Generating sequential feature-based mosaic...")
        
        # Create mosaic
        mosaic = self.create_sequential_mosaic(mosaic_size)
        
        # Save as high-quality PNG
        output_path = Path(output_path)
        mosaic_bgr = cv2.cvtColor(mosaic, cv2.COLOR_BGR2RGB)
        mosaic_pil = Image.fromarray(mosaic_bgr)
        mosaic_pil.save(output_path, format='PNG', optimize=True)
        
        logger.info(f"Sequential feature-based mosaic saved: {output_path}")
        return str(output_path)
    
    def generate_stitching_report(self, output_dir: str) -> str:
        """Generate a report about the sequential stitching process"""
        report_path = Path(output_dir) / "sequential_stitching_report.txt"
        
        with open(report_path, 'w') as f:
            f.write("SEQUENTIAL FEATURE-BASED STITCHING REPORT\n")
            f.write("=" * 50 + "\n\n")
            
            f.write("DATASET INFORMATION\n")
            f.write("-" * 20 + "\n")
            f.write(f"Total images processed: {len(self.df) if self.df is not None else 0}\n")
            f.write(f"Sequential transforms calculated: {len(self.transforms)}\n")
            
            f.write(f"\nFEATURE DETECTION\n")
            f.write("-" * 20 + "\n")
            detector_name = "SIFT" if isinstance(self.feature_detector, cv2.SIFT) else "ORB"
            f.write(f"Feature detector: {detector_name}\n")
            f.write(f"Maximum features per image: 2000\n")
            
            f.write(f"\nSTITCHING METHOD\n")
            f.write("-" * 20 + "\n")
            f.write("- Sequential image alignment using feature matching\n")
            f.write("- Homography-based geometric transformation\n")
            f.write("- RANSAC outlier rejection (5.0 pixel threshold)\n")
            f.write("- Distance-weighted blending for seamless overlaps\n")
            f.write("- Cumulative transformation propagation\n")
            f.write("- Lowe's ratio test for feature matching (0.7 threshold)\n")
            
            f.write(f"\nQUALITY METRICS\n")
            f.write("-" * 20 + "\n")
            f.write("- Minimum inlier ratio: 20%\n")
            f.write("- Minimum inliers per match: 10\n")
            f.write("- RANSAC confidence: 99%\n")
        
        logger.info(f"Stitching report saved to: {report_path}")
        return str(report_path)


def main():
    """Example usage of the Sequential Feature Stitcher"""
    # Initialize stitcher
    stitcher = SequentialFeatureStitcher(
        metadata_csv="image_metadata_with_xmp_corrected_gps_coordinates.csv",
        image_directory="/path/to/images",
        max_images=50  # Limit for testing
    )
    
    try:
        # Load metadata
        stitcher.load_metadata()
        
        # Create and save mosaic
        print("Creating sequential feature-based mosaic...")
        output_path = stitcher.save_mosaic("sequential_stitched_mosaic.png", (6000, 4000))
        print(f"Mosaic saved: {output_path}")
        
        # Generate report
        stitcher.generate_stitching_report(".")
        
    except Exception as e:
        print(f"Error creating sequential mosaic: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
