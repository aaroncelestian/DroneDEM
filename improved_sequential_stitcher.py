#!/usr/bin/env python3
"""
Improved Sequential Stitcher
Matches each new image against the previous individual image, not the composite
"""

import cv2
import numpy as np
import rawpy
import pandas as pd
from pathlib import Path
import json
import re
from typing import List, Tuple, Optional, Dict
import logging

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)

class ImprovedSequentialStitcher:
    """Sequential stitcher that maintains individual image references for matching"""
    
    def __init__(self, metadata_csv: str, image_directory: str, output_dir: str = "improved_sequential"):
        self.metadata_csv = metadata_csv
        self.image_dir = Path(image_directory)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        # Load and prepare metadata
        self.df = pd.read_csv(metadata_csv)
        self._prepare_image_sequence()
        
        # Feature detection - optimized for aerial imagery
        self.sift = cv2.SIFT_create(
            nfeatures=2000,
            contrastThreshold=0.04,
            edgeThreshold=10,
            sigma=1.6
        )
        
        # Matcher
        self.matcher = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)
        
        # Matching parameters
        self.ratio_threshold = 0.7
        self.min_matches = 15
        self.ransac_threshold = 4.0
        self.ransac_confidence = 0.99
        
        # Store individual images and their transformations
        self.images = {}  # filename -> image
        self.features = {}  # filename -> (keypoints, descriptors)
        self.transformations = {}  # filename -> cumulative homography to reference frame
        self.metadata_dict = {}  # filename -> metadata row
        
    def _prepare_image_sequence(self):
        """Prepare images in filename sequence order"""
        logger.info("Preparing image sequence based on filenames...")
        
        # Filter for nadir images
        if 'gimbal_pitch_degree' in self.df.columns:
            nadir_mask = (self.df['gimbal_pitch_degree'].notna() & 
                         (self.df['gimbal_pitch_degree'] >= -95) & 
                         (self.df['gimbal_pitch_degree'] <= -85))
            self.df = self.df[nadir_mask].copy()
            logger.info(f"Filtered to {len(self.df)} nadir images")
        
        # Extract sequence numbers and sort
        def extract_sequence_number(filename):
            match = re.search(r'_(\d{4})_D\.DNG', filename, re.IGNORECASE)
            if match:
                return int(match.group(1))
            match = re.search(r'(\d{4})', filename)
            if match:
                return int(match.group(1))
            return 0
        
        self.df['sequence_num'] = self.df['filename'].apply(extract_sequence_number)
        self.df = self.df.sort_values('sequence_num').reset_index(drop=True)
        
        logger.info(f"Ordered {len(self.df)} images by sequence")
    
    def load_and_cache_image(self, filename: str) -> Optional[np.ndarray]:
        """Load and cache image if not already loaded"""
        if filename in self.images:
            return self.images[filename]
        
        image_path = self.image_dir / filename
        if not image_path.exists():
            logger.error(f"Image not found: {image_path}")
            return None
        
        try:
            with rawpy.imread(str(image_path)) as raw:
                rgb_image = raw.postprocess(
                    use_camera_wb=True,
                    half_size=False,
                    no_auto_bright=True,
                    output_bps=8,
                    bright=1.0
                )
            
            # Apply heading correction if available
            rgb_image = self._apply_heading_correction(filename, rgb_image)
            
            self.images[filename] = rgb_image
            logger.info(f"Loaded and cached {filename}: {rgb_image.shape}")
            return rgb_image
            
        except Exception as e:
            logger.error(f"Failed to load {filename}: {e}")
            return None
    
    def _apply_heading_correction(self, filename: str, image: np.ndarray) -> np.ndarray:
        """Apply heading correction to align image with geographic north"""
        # SOLUTION: No heading correction needed!
        # The original drone images are already in consistent orientation.
        # Feature matching handles small orientation differences naturally.
        # Rotating images based on flight heading actually breaks the alignment.
        
        return image
    
    def detect_and_cache_features(self, filename: str) -> Optional[Tuple[List, np.ndarray]]:
        """Detect and cache features if not already computed"""
        if filename in self.features:
            return self.features[filename]
        
        image = self.load_and_cache_image(filename)
        if image is None:
            return None
        
        # Convert to grayscale and enhance
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray_enhanced = clahe.apply(gray)
        
        # Detect features
        keypoints, descriptors = self.sift.detectAndCompute(gray_enhanced, None)
        
        if descriptors is None:
            logger.warning(f"No features detected in {filename}")
            return None
        
        self.features[filename] = (keypoints, descriptors)
        logger.info(f"Detected {len(keypoints)} features in {filename}")
        return keypoints, descriptors
    
    def match_image_pair(self, filename1: str, filename2: str) -> Optional[Tuple[np.ndarray, int]]:
        """Match features between two individual images"""
        # Get features for both images
        features1 = self.detect_and_cache_features(filename1)
        features2 = self.detect_and_cache_features(filename2)
        
        if features1 is None or features2 is None:
            return None
        
        kp1, desc1 = features1
        kp2, desc2 = features2
        
        if len(desc1) < 10 or len(desc2) < 10:
            logger.warning(f"Insufficient descriptors: {len(desc1)}, {len(desc2)}")
            return None
        
        # Match features
        matches = self.matcher.knnMatch(desc1, desc2, k=2)
        
        # Apply ratio test
        good_matches = []
        for match_pair in matches:
            if len(match_pair) == 2:
                m, n = match_pair
                if m.distance < self.ratio_threshold * n.distance:
                    good_matches.append(m)
        
        if len(good_matches) < self.min_matches:
            logger.warning(f"Insufficient matches between {filename1} and {filename2}: {len(good_matches)}")
            return None
        
        # Extract points and find homography
        src_pts = np.float32([kp1[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
        dst_pts = np.float32([kp2[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)
        
        homography, mask = cv2.findHomography(
            src_pts, dst_pts,
            method=cv2.RANSAC,
            ransacReprojThreshold=self.ransac_threshold,
            confidence=self.ransac_confidence,
            maxIters=3000
        )
        
        if homography is None or mask is None:
            logger.warning(f"Failed to compute homography between {filename1} and {filename2}")
            return None
        
        inliers = np.sum(mask)
        inlier_ratio = inliers / len(good_matches)
        
        logger.info(f"Match {filename1} -> {filename2}: {inliers}/{len(good_matches)} inliers ({inlier_ratio:.1%})")
        
        # Validate homography quality
        if inliers < 10 or inlier_ratio < 0.25:
            logger.warning(f"Poor homography quality: {inliers} inliers, {inlier_ratio:.1%}")
            return None
        
        return homography, inliers
    
    def validate_transformation(self, homography: np.ndarray, img_shape: Tuple[int, int]) -> bool:
        """Validate transformation for reasonableness"""
        h, w = img_shape[:2]
        
        # Test corner transformation
        corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
        try:
            transformed = cv2.perspectiveTransform(corners, homography)
        except:
            return False
        
        # Check for reasonable area change
        original_area = w * h
        transformed_area = cv2.contourArea(transformed)
        scale_ratio = transformed_area / original_area
        
        if scale_ratio < 0.25 or scale_ratio > 4.0:
            logger.warning(f"Extreme scaling: {scale_ratio:.2f}x")
            return False
        
        # Check determinant
        det = np.linalg.det(homography[:2, :2])
        if abs(det) < 0.05:
            logger.warning(f"Near-singular transformation: det = {det:.3f}")
            return False
        
        return True
    
    def build_transformation_chain(self, filenames: List[str]) -> Dict[str, np.ndarray]:
        """Build chain of transformations from first image to each subsequent image"""
        transformations = {}
        
        # Create metadata lookup dictionary
        for _, row in self.df.iterrows():
            self.metadata_dict[row['filename']] = row.to_dict()
        
        # First image is reference (identity transformation)
        transformations[filenames[0]] = np.eye(3, dtype=np.float32)
        
        # Build chain of transformations
        for i in range(1, len(filenames)):
            prev_filename = filenames[i-1]
            curr_filename = filenames[i]
            
            # Get transformation from previous to current image
            result = self.match_image_pair(prev_filename, curr_filename)
            if result is None:
                logger.error(f"Failed to match {prev_filename} -> {curr_filename}")
                return None
            
            homography, inliers = result
            
            # Validate transformation
            curr_image = self.load_and_cache_image(curr_filename)
            if curr_image is None or not self.validate_transformation(homography, curr_image.shape):
                logger.error(f"Invalid transformation for {curr_filename}")
                return None
            
            # Accumulate transformation: T_curr = T_prev * H_prev->curr
            transformations[curr_filename] = transformations[prev_filename] @ homography
            
            logger.info(f"Built transformation chain for {curr_filename} ({inliers} inliers)")
        
        return transformations
    
    def compute_output_canvas(self, filenames: List[str], transformations: Dict[str, np.ndarray]) -> Tuple[int, int, np.ndarray]:
        """Compute output canvas size and translation matrix"""
        all_corners = []
        
        for filename in filenames:
            image = self.load_and_cache_image(filename)
            if image is None:
                continue
            
            h, w = image.shape[:2]
            corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
            
            # Transform corners to reference frame
            transformed_corners = cv2.perspectiveTransform(corners, transformations[filename])
            all_corners.extend(transformed_corners)
        
        all_corners = np.array(all_corners)
        
        # Find bounding box
        x_min = int(np.min(all_corners[:, 0, 0]))
        y_min = int(np.min(all_corners[:, 0, 1]))
        x_max = int(np.max(all_corners[:, 0, 0]))
        y_max = int(np.max(all_corners[:, 0, 1]))
        
        output_width = x_max - x_min
        output_height = y_max - y_min
        
        # Translation matrix to handle negative coordinates
        translation = np.array([[1, 0, -x_min],
                               [0, 1, -y_min],
                               [0, 0, 1]], dtype=np.float32)
        
        logger.info(f"Output canvas: {output_width}x{output_height}")
        return output_width, output_height, translation
    
    def create_mosaic(self, filenames: List[str]) -> Optional[np.ndarray]:
        """Create mosaic from list of filenames"""
        logger.info(f"Creating mosaic from {len(filenames)} images")
        
        # Build transformation chain
        transformations = self.build_transformation_chain(filenames)
        if transformations is None:
            return None
        
        # Compute output canvas
        output_width, output_height, translation = self.compute_output_canvas(filenames, transformations)
        
        # Create output canvas
        result = np.zeros((output_height, output_width, 3), dtype=np.uint8)
        
        # Warp and blend each image
        for i, filename in enumerate(filenames):
            image = self.load_and_cache_image(filename)
            if image is None:
                continue
            
            # Apply cumulative transformation with translation
            final_transform = translation @ transformations[filename]
            
            # Warp image
            warped = cv2.warpPerspective(image, final_transform, (output_width, output_height))
            
            # Simple blending - place each image
            mask = (warped.sum(axis=2) > 0)
            
            if i == 0:
                # First image - just place it
                result[mask] = warped[mask]
            else:
                # Subsequent images - blend in overlap areas
                overlap_mask = mask & (result.sum(axis=2) > 0)
                non_overlap_mask = mask & ~overlap_mask
                
                # Place non-overlapping areas directly
                result[non_overlap_mask] = warped[non_overlap_mask]
                
                # Blend overlapping areas
                if np.any(overlap_mask):
                    alpha = 0.5  # Simple 50/50 blend
                    result[overlap_mask] = (
                        result[overlap_mask].astype(np.float32) * (1 - alpha) +
                        warped[overlap_mask].astype(np.float32) * alpha
                    ).astype(np.uint8)
            
            logger.info(f"Placed image {i+1}/{len(filenames)}: {filename}")
        
        return result
    
    def stitch_sequence(self, start_idx: int = 0, max_images: int = 5) -> Optional[str]:
        """Stitch a sequence of images"""
        logger.info("="*60)
        logger.info("IMPROVED SEQUENTIAL STITCHING")
        logger.info("="*60)
        
        if start_idx >= len(self.df):
            logger.error(f"Start index {start_idx} >= {len(self.df)} images")
            return None
        
        # Get filenames for sequence
        end_idx = min(start_idx + max_images, len(self.df))
        filenames = self.df.iloc[start_idx:end_idx]['filename'].tolist()
        
        logger.info(f"Processing sequence: {filenames}")
        
        # Create mosaic
        result = self.create_mosaic(filenames)
        
        if result is not None:
            # Save result
            output_filename = f"improved_sequential_{start_idx:03d}_{max_images}images.jpg"
            output_path = self.output_dir / output_filename
            cv2.imwrite(str(output_path), result)
            logger.info(f"✅ Sequential stitching completed: {output_path}")
            return str(output_path)
        else:
            logger.error("Failed to create mosaic")
            return None


    def stitch_specific_sequence(self, image_filenames):
        """Stitch a specific sequence of images by filename"""
        try:
            logger.info("=" * 60)
            logger.info("IMPROVED SEQUENTIAL STITCHING - SPECIFIC SEQUENCE")
            logger.info("=" * 60)
            logger.info(f"Processing specific sequence: {image_filenames}")
            
            # Load metadata for heading correction
            if not hasattr(self, 'metadata_dict'):
                self.metadata_dict = self._load_metadata()
            
            # Create mosaic from specific images
            result = self.create_mosaic(image_filenames)
            
            if result is not None:
                # Save result
                output_filename = f"flight1_specific_sequence_{len(image_filenames)}images.jpg"
                output_path = self.output_dir / output_filename
                cv2.imwrite(str(output_path), result)
                result_path = str(output_path)
            else:
                result_path = None
            
            if result_path:
                logger.info(f"✅ Sequential stitching completed successfully: {result_path}")
                return result_path
            else:
                logger.error("Failed to create mosaic from specific sequence")
                return None
                
        except Exception as e:
            logger.error(f"Failed to stitch specific sequence: {e}")
            return None


def main():
    """Test improved sequential stitching with Flight1 data"""
    base_dir = Path("/Users/aaroncelestian/Library/CloudStorage/Dropbox/Python/DroneDEM")
    
    stitcher = ImprovedSequentialStitcher(
        metadata_csv=str(base_dir / "image_metadata_with_xmp_corrected.csv"),
        image_directory="/Users/aaroncelestian/Library/CloudStorage/Dropbox/Data/Drone/DJI_002/Flight1",
        output_dir="improved_sequential_test"
    )
    
    # Test with specific consecutive images that exist in Flight1
    # Use images 0021, 0023, 0024, 0025 (skipping 0022 which has "D 2" variant)
    test_images = [
        "DJI_20250910080948_0021_D.DNG",
        "DJI_20250910080954_0023_D.DNG", 
        "DJI_20250910080957_0024_D.DNG",
        "DJI_20250910081000_0025_D.DNG"
    ]
    
    result_path = stitcher.stitch_specific_sequence(test_images)
    
    if result_path:
        print(f"✅ Improved sequential stitching completed: {result_path}")
    else:
        print("❌ Improved sequential stitching failed")


if __name__ == "__main__":
    main()
