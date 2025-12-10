#!/usr/bin/env python3
"""
Heading-Corrected Sequential Stitcher
Rotates images based on drone heading before feature matching and stitching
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
import math

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)

class HeadingCorrectedStitcher:
    """Sequential stitcher with drone heading correction"""
    
    def __init__(self, metadata_csv: str, image_directory: str, output_dir: str = "heading_corrected"):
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
        
        # Storage for images, features, and metadata
        self.images = {}  # filename -> original image
        self.corrected_images = {}  # filename -> heading-corrected image
        self.features = {}  # filename -> (keypoints, descriptors) of corrected image
        self.metadata_dict = {}  # filename -> metadata row
        
    def _prepare_image_sequence(self):
        """Prepare images in filename sequence order and create metadata lookup"""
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
        
        # Create metadata lookup dictionary
        for _, row in self.df.iterrows():
            self.metadata_dict[row['filename']] = row.to_dict()
        
        logger.info(f"Ordered {len(self.df)} images by sequence")
        
        # Log heading information for first few images
        logger.info("Flight heading analysis:")
        for i in range(min(5, len(self.df))):
            row = self.df.iloc[i]
            heading = row.get('flight_heading', 'N/A')
            logger.info(f"  {row['filename']}: {heading}°")
    
    def load_original_image(self, filename: str) -> Optional[np.ndarray]:
        """Load original DNG image"""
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
            
            self.images[filename] = rgb_image
            logger.info(f"Loaded {filename}: {rgb_image.shape}")
            return rgb_image
            
        except Exception as e:
            logger.error(f"Failed to load {filename}: {e}")
            return None
    
    def rotate_image_to_north(self, image: np.ndarray, heading_degrees: float) -> np.ndarray:
        """Rotate image to align with geographic north"""
        # Convert heading to rotation angle
        # Drone heading is direction drone is facing
        # We need to rotate image by negative heading to align with north
        rotation_angle = -heading_degrees
        
        # Get image center
        h, w = image.shape[:2]
        center = (w // 2, h // 2)
        
        # Create rotation matrix
        rotation_matrix = cv2.getRotationMatrix2D(center, rotation_angle, 1.0)
        
        # Calculate new image dimensions to avoid cropping
        cos_angle = abs(rotation_matrix[0, 0])
        sin_angle = abs(rotation_matrix[0, 1])
        
        new_w = int((h * sin_angle) + (w * cos_angle))
        new_h = int((h * cos_angle) + (w * sin_angle))
        
        # Adjust rotation matrix for new center
        rotation_matrix[0, 2] += (new_w / 2) - center[0]
        rotation_matrix[1, 2] += (new_h / 2) - center[1]
        
        # Apply rotation with high-quality interpolation
        rotated = cv2.warpAffine(
            image, 
            rotation_matrix, 
            (new_w, new_h),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0)
        )
        
        logger.info(f"Rotated image by {rotation_angle:.1f}° (heading: {heading_degrees:.1f}°)")
        logger.info(f"  Original: {w}x{h} -> Rotated: {new_w}x{new_h}")
        
        return rotated
    
    def get_heading_corrected_image(self, filename: str) -> Optional[np.ndarray]:
        """Get heading-corrected version of image"""
        if filename in self.corrected_images:
            return self.corrected_images[filename]
        
        # Load original image
        original = self.load_original_image(filename)
        if original is None:
            return None
        
        # Get heading from metadata
        metadata = self.metadata_dict.get(filename, {})
        heading = metadata.get('flight_heading', 0.0)
        
        if pd.isna(heading):
            logger.warning(f"No heading data for {filename}, using 0°")
            heading = 0.0
        
        # Rotate image to align with north
        corrected = self.rotate_image_to_north(original, heading)
        
        # Cache corrected image
        self.corrected_images[filename] = corrected
        
        return corrected
    
    def detect_features_corrected(self, filename: str) -> Optional[Tuple[List, np.ndarray]]:
        """Detect features in heading-corrected image"""
        if filename in self.features:
            return self.features[filename]
        
        # Get heading-corrected image
        image = self.get_heading_corrected_image(filename)
        if image is None:
            return None
        
        # Convert to grayscale and enhance
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray_enhanced = clahe.apply(gray)
        
        # Detect features
        keypoints, descriptors = self.sift.detectAndCompute(gray_enhanced, None)
        
        if descriptors is None:
            logger.warning(f"No features detected in corrected {filename}")
            return None
        
        self.features[filename] = (keypoints, descriptors)
        logger.info(f"Detected {len(keypoints)} features in corrected {filename}")
        return keypoints, descriptors
    
    def match_corrected_images(self, filename1: str, filename2: str) -> Optional[Tuple[np.ndarray, int]]:
        """Match features between heading-corrected images"""
        # Get features for both corrected images
        features1 = self.detect_features_corrected(filename1)
        features2 = self.detect_features_corrected(filename2)
        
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
            logger.warning(f"Insufficient matches between corrected {filename1} and {filename2}: {len(good_matches)}")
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
            logger.warning(f"Failed to compute homography between corrected {filename1} and {filename2}")
            return None
        
        inliers = np.sum(mask)
        inlier_ratio = inliers / len(good_matches)
        
        # Get heading information for logging
        heading1 = self.metadata_dict.get(filename1, {}).get('flight_heading', 0)
        heading2 = self.metadata_dict.get(filename2, {}).get('flight_heading', 0)
        heading_diff = abs(heading1 - heading2)
        if heading_diff > 180:
            heading_diff = 360 - heading_diff
        
        logger.info(f"Match corrected {filename1} -> {filename2}:")
        logger.info(f"  Headings: {heading1:.1f}° -> {heading2:.1f}° (diff: {heading_diff:.1f}°)")
        logger.info(f"  Matches: {inliers}/{len(good_matches)} inliers ({inlier_ratio:.1%})")
        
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
        """Build chain of transformations between heading-corrected images"""
        transformations = {}
        
        # First image is reference (identity transformation)
        transformations[filenames[0]] = np.eye(3, dtype=np.float32)
        
        # Build chain of transformations
        for i in range(1, len(filenames)):
            prev_filename = filenames[i-1]
            curr_filename = filenames[i]
            
            # Get transformation from previous to current corrected image
            result = self.match_corrected_images(prev_filename, curr_filename)
            if result is None:
                logger.error(f"Failed to match corrected {prev_filename} -> {curr_filename}")
                return None
            
            homography, inliers = result
            
            # Validate transformation
            curr_image = self.get_heading_corrected_image(curr_filename)
            if curr_image is None or not self.validate_transformation(homography, curr_image.shape):
                logger.error(f"Invalid transformation for corrected {curr_filename}")
                return None
            
            # Accumulate transformation
            transformations[curr_filename] = transformations[prev_filename] @ homography
            
            logger.info(f"Built transformation chain for {curr_filename} ({inliers} inliers)")
        
        return transformations
    
    def compute_output_canvas(self, filenames: List[str], transformations: Dict[str, np.ndarray]) -> Tuple[int, int, np.ndarray]:
        """Compute output canvas size for heading-corrected images"""
        all_corners = []
        
        for filename in filenames:
            image = self.get_heading_corrected_image(filename)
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
        
        # Translation matrix
        translation = np.array([[1, 0, -x_min],
                               [0, 1, -y_min],
                               [0, 0, 1]], dtype=np.float32)
        
        logger.info(f"Output canvas for heading-corrected images: {output_width}x{output_height}")
        return output_width, output_height, translation
    
    def create_heading_corrected_mosaic(self, filenames: List[str]) -> Optional[np.ndarray]:
        """Create mosaic from heading-corrected images"""
        logger.info(f"Creating heading-corrected mosaic from {len(filenames)} images")
        
        # Build transformation chain
        transformations = self.build_transformation_chain(filenames)
        if transformations is None:
            return None
        
        # Compute output canvas
        output_width, output_height, translation = self.compute_output_canvas(filenames, transformations)
        
        # Create output canvas
        result = np.zeros((output_height, output_width, 3), dtype=np.uint8)
        
        # Warp and blend each heading-corrected image
        for i, filename in enumerate(filenames):
            image = self.get_heading_corrected_image(filename)
            if image is None:
                continue
            
            # Apply cumulative transformation with translation
            final_transform = translation @ transformations[filename]
            
            # Warp image
            warped = cv2.warpPerspective(image, final_transform, (output_width, output_height))
            
            # Simple blending
            mask = (warped.sum(axis=2) > 0)
            
            if i == 0:
                result[mask] = warped[mask]
            else:
                overlap_mask = mask & (result.sum(axis=2) > 0)
                non_overlap_mask = mask & ~overlap_mask
                
                result[non_overlap_mask] = warped[non_overlap_mask]
                
                if np.any(overlap_mask):
                    alpha = 0.5
                    result[overlap_mask] = (
                        result[overlap_mask].astype(np.float32) * (1 - alpha) +
                        warped[overlap_mask].astype(np.float32) * alpha
                    ).astype(np.uint8)
            
            heading = self.metadata_dict.get(filename, {}).get('flight_heading', 0)
            logger.info(f"Placed heading-corrected image {i+1}/{len(filenames)}: {filename} (heading: {heading:.1f}°)")
        
        return result
    
    def stitch_with_heading_correction(self, start_idx: int = 0, max_images: int = 5) -> Optional[str]:
        """Stitch sequence with heading correction"""
        logger.info("="*60)
        logger.info("HEADING-CORRECTED SEQUENTIAL STITCHING")
        logger.info("="*60)
        
        if start_idx >= len(self.df):
            logger.error(f"Start index {start_idx} >= {len(self.df)} images")
            return None
        
        # Get filenames for sequence
        end_idx = min(start_idx + max_images, len(self.df))
        filenames = self.df.iloc[start_idx:end_idx]['filename'].tolist()
        
        logger.info(f"Processing heading-corrected sequence: {filenames}")
        
        # Create mosaic
        result = self.create_heading_corrected_mosaic(filenames)
        
        if result is not None:
            # Save result
            output_filename = f"heading_corrected_{start_idx:03d}_{max_images}images.jpg"
            output_path = self.output_dir / output_filename
            
            result_bgr = cv2.cvtColor(result, cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(output_path), result_bgr)
            
            logger.info(f"Heading-corrected mosaic saved: {output_path}")
            logger.info(f"Mosaic size: {result.shape}")
            
            return str(output_path)
        else:
            logger.error("Failed to create heading-corrected mosaic")
            return None


def main():
    """Test heading-corrected sequential stitching"""
    base_dir = Path("/Users/aaroncelestian/Library/CloudStorage/Dropbox/Python/DroneDEM")
    
    stitcher = HeadingCorrectedStitcher(
        metadata_csv=str(base_dir / "image_metadata_with_xmp_corrected.csv"),
        image_directory="/Users/aaroncelestian/Library/CloudStorage/Dropbox/Data/Drone/DJI_002",
        output_dir="heading_corrected_test"
    )
    
    # Test with first 4 images that have different headings
    result_path = stitcher.stitch_with_heading_correction(start_idx=0, max_images=4)
    
    if result_path:
        print(f"✅ Heading-corrected stitching completed: {result_path}")
    else:
        print("❌ Heading-corrected stitching failed")


if __name__ == "__main__":
    main()
