#!/usr/bin/env python3
"""
Full Resolution Sequential Image Stitcher
Uses full DNG resolution and filename-based ordering for robust stitching
"""

import cv2
import numpy as np
import rawpy
import pandas as pd
from pathlib import Path
import json
import re
from typing import List, Tuple, Optional
import logging

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)

class FullResolutionSequentialStitcher:
    """Sequential image stitcher using full resolution DNG files"""
    
    def __init__(self, metadata_csv: str, image_directory: str, output_dir: str = "sequential_stitching"):
        self.metadata_csv = metadata_csv
        self.image_dir = Path(image_directory)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        # Load and prepare metadata
        self.df = pd.read_csv(metadata_csv)
        self._prepare_image_sequence()
        
        # Feature detection parameters - optimized for full resolution
        self.sift = cv2.SIFT_create(
            nfeatures=3000,  # More features for full resolution
            contrastThreshold=0.03,  # Lower threshold for more features
            edgeThreshold=8,  # Lower edge threshold
            sigma=1.2  # Slightly lower sigma
        )
        
        # Matcher with stricter parameters
        self.matcher = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)
        
        # Matching parameters
        self.ratio_threshold = 0.65  # Stricter ratio test
        self.min_matches = 20  # Lower minimum for sequential images
        self.ransac_threshold = 3.0  # Tighter RANSAC threshold
        self.ransac_confidence = 0.995  # Higher confidence
        
    def _prepare_image_sequence(self):
        """Prepare images in filename sequence order"""
        logger.info("Preparing image sequence based on filenames...")
        
        # Filter for nadir images if available
        if 'gimbal_pitch_degree' in self.df.columns:
            nadir_mask = (self.df['gimbal_pitch_degree'].notna() & 
                         (self.df['gimbal_pitch_degree'] >= -95) & 
                         (self.df['gimbal_pitch_degree'] <= -85))
            self.df = self.df[nadir_mask].copy()
            logger.info(f"Filtered to {len(self.df)} nadir images")
        
        # Extract numeric sequence from filenames for proper ordering
        def extract_sequence_number(filename):
            """Extract sequence number from DJI filename format"""
            # DJI format: DJI_YYYYMMDDHHMMSS_NNNN_D.DNG
            match = re.search(r'_(\d{4})_D\.DNG', filename, re.IGNORECASE)
            if match:
                return int(match.group(1))
            # Fallback to any 4-digit number in filename
            match = re.search(r'(\d{4})', filename)
            if match:
                return int(match.group(1))
            return 0
        
        # Sort by sequence number
        self.df['sequence_num'] = self.df['filename'].apply(extract_sequence_number)
        self.df = self.df.sort_values('sequence_num').reset_index(drop=True)
        
        logger.info(f"Ordered {len(self.df)} images by filename sequence")
        logger.info(f"Sequence range: {self.df['sequence_num'].min()} to {self.df['sequence_num'].max()}")
    
    def load_full_resolution_dng(self, image_path: Path) -> np.ndarray:
        """Load DNG at full resolution with optimized processing"""
        try:
            with rawpy.imread(str(image_path)) as raw:
                # Full resolution processing with balanced settings
                rgb_image = raw.postprocess(
                    use_camera_wb=True,
                    half_size=False,  # Full resolution
                    no_auto_bright=True,
                    output_bps=8,
                    bright=1.0,
                    highlight_mode=rawpy.HighlightMode.Clip,
                    use_auto_wb=False,
                    gamma=(2.222, 4.5),  # Standard gamma
                    demosaic_algorithm=rawpy.DemosaicAlgorithm.AHD  # High quality demosaicing
                )
            
            logger.info(f"Loaded {image_path.name} at full resolution: {rgb_image.shape}")
            return rgb_image
            
        except Exception as e:
            logger.error(f"Failed to load {image_path}: {e}")
            return None
    
    def detect_features_full_res(self, image: np.ndarray) -> Tuple[List, np.ndarray]:
        """Detect SIFT features at full resolution"""
        # Convert to grayscale
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        
        # Apply mild contrast enhancement for better feature detection
        clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(16, 16))
        gray_enhanced = clahe.apply(gray)
        
        # Detect features
        keypoints, descriptors = self.sift.detectAndCompute(gray_enhanced, None)
        
        if descriptors is None:
            return [], None
        
        logger.info(f"Detected {len(keypoints)} features at full resolution")
        return keypoints, descriptors
    
    def match_sequential_images(self, kp1, desc1, kp2, desc2) -> Tuple[np.ndarray, np.ndarray, List]:
        """Match features between sequential images with robust filtering"""
        if desc1 is None or desc2 is None or len(desc1) < 10 or len(desc2) < 10:
            return None, None, []
        
        # Find matches using k-nearest neighbors
        matches = self.matcher.knnMatch(desc1, desc2, k=2)
        
        # Apply Lowe's ratio test
        good_matches = []
        for match_pair in matches:
            if len(match_pair) == 2:
                m, n = match_pair
                if m.distance < self.ratio_threshold * n.distance:
                    good_matches.append(m)
        
        if len(good_matches) < self.min_matches:
            logger.warning(f"Insufficient matches: {len(good_matches)} < {self.min_matches}")
            return None, None, []
        
        # Extract matched points
        src_pts = np.float32([kp1[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
        dst_pts = np.float32([kp2[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)
        
        # Find homography with RANSAC
        homography, mask = cv2.findHomography(
            src_pts, dst_pts,
            method=cv2.RANSAC,
            ransacReprojThreshold=self.ransac_threshold,
            confidence=self.ransac_confidence,
            maxIters=5000
        )
        
        if homography is None or mask is None:
            logger.warning("Failed to compute homography")
            return None, None, []
        
        # Filter inlier matches
        inlier_matches = [good_matches[i] for i in range(len(good_matches)) if mask[i]]
        inlier_src = src_pts[mask.ravel() == 1]
        inlier_dst = dst_pts[mask.ravel() == 1]
        
        inlier_ratio = len(inlier_matches) / len(good_matches)
        logger.info(f"Homography: {len(inlier_matches)}/{len(good_matches)} inliers ({inlier_ratio:.1%})")
        
        # Validate homography quality
        if len(inlier_matches) < 15 or inlier_ratio < 0.3:
            logger.warning(f"Poor homography quality: {len(inlier_matches)} inliers, {inlier_ratio:.1%} ratio")
            return None, None, []
        
        return homography, mask, inlier_matches
    
    def validate_homography(self, homography: np.ndarray, img_shape: Tuple[int, int]) -> bool:
        """Validate homography for reasonable transformation"""
        if homography is None:
            return False
        
        h, w = img_shape[:2]
        
        # Test corner transformation
        corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
        transformed_corners = cv2.perspectiveTransform(corners, homography)
        
        # Check for reasonable transformation
        # 1. No extreme scaling (0.3x to 3x)
        original_area = w * h
        transformed_area = cv2.contourArea(transformed_corners)
        scale_ratio = transformed_area / original_area
        
        if scale_ratio < 0.3 or scale_ratio > 3.0:
            logger.warning(f"Extreme scaling detected: {scale_ratio:.2f}x")
            return False
        
        # 2. Check for reasonable corner positions (not too far from original)
        max_displacement = max(w, h) * 2  # Allow up to 2x image dimension displacement
        for i, (orig, trans) in enumerate(zip(corners, transformed_corners)):
            displacement = np.linalg.norm(orig[0] - trans[0])
            if displacement > max_displacement:
                logger.warning(f"Extreme corner displacement: {displacement:.1f} > {max_displacement}")
                return False
        
        # 3. Check determinant (avoid degenerate transformations)
        det = np.linalg.det(homography[:2, :2])
        if abs(det) < 0.1:
            logger.warning(f"Near-singular homography: det = {det:.3f}")
            return False
        
        return True
    
    def stitch_image_pair(self, img1: np.ndarray, img2: np.ndarray, homography: np.ndarray) -> np.ndarray:
        """Stitch two images using computed homography"""
        h1, w1 = img1.shape[:2]
        h2, w2 = img2.shape[:2]
        
        # Get corners and compute output canvas
        corners1 = np.float32([[0, 0], [w1, 0], [w1, h1], [0, h1]]).reshape(-1, 1, 2)
        corners2 = np.float32([[0, 0], [w2, 0], [w2, h2], [0, h2]]).reshape(-1, 1, 2)
        
        # Transform corners of first image
        corners1_transformed = cv2.perspectiveTransform(corners1, homography)
        
        # Find bounding box for output
        all_corners = np.concatenate((corners2, corners1_transformed), axis=0)
        x_min = int(np.min(all_corners[:, 0, 0]))
        y_min = int(np.min(all_corners[:, 0, 1]))
        x_max = int(np.max(all_corners[:, 0, 0]))
        y_max = int(np.max(all_corners[:, 0, 1]))
        
        output_width = x_max - x_min
        output_height = y_max - y_min
        
        logger.info(f"Output canvas: {output_width}x{output_height}")
        
        # Create translation matrix
        translation = np.array([[1, 0, -x_min],
                               [0, 1, -y_min],
                               [0, 0, 1]], dtype=np.float32)
        
        # Apply translation to homography
        homography_translated = translation @ homography
        
        # Warp first image
        warped_img1 = cv2.warpPerspective(img1, homography_translated, 
                                         (output_width, output_height))
        
        # Create output canvas
        result = np.zeros((output_height, output_width, 3), dtype=np.uint8)
        
        # Place second image
        y_offset = -y_min
        x_offset = -x_min
        
        y_end = min(y_offset + h2, output_height)
        x_end = min(x_offset + w2, output_width)
        
        if y_offset >= 0 and x_offset >= 0:
            result[y_offset:y_end, x_offset:x_end] = img2[:y_end-y_offset, :x_end-x_offset]
        
        # Blend warped image
        mask = (warped_img1.sum(axis=2) > 0)
        
        # Simple blending - could be improved with distance-based weights
        overlap_mask = mask & (result.sum(axis=2) > 0)
        result[mask & ~overlap_mask] = warped_img1[mask & ~overlap_mask]
        result[overlap_mask] = (result[overlap_mask].astype(np.float32) * 0.5 + 
                               warped_img1[overlap_mask].astype(np.float32) * 0.5).astype(np.uint8)
        
        return result
    
    def stitch_sequential_images(self, start_idx: int = 0, max_images: int = 10) -> Optional[np.ndarray]:
        """Stitch a sequence of images starting from start_idx"""
        logger.info(f"Starting sequential stitching from image {start_idx}, max {max_images} images")
        
        if start_idx >= len(self.df):
            logger.error(f"Start index {start_idx} >= {len(self.df)} images")
            return None
        
        # Load first image
        first_filename = self.df.iloc[start_idx]['filename']
        first_path = self.image_dir / first_filename
        
        if not first_path.exists():
            logger.error(f"First image not found: {first_path}")
            return None
        
        result_image = self.load_full_resolution_dng(first_path)
        if result_image is None:
            return None
        
        logger.info(f"Starting with {first_filename}")
        
        # Process subsequent images
        for i in range(1, min(max_images, len(self.df) - start_idx)):
            current_idx = start_idx + i
            current_filename = self.df.iloc[current_idx]['filename']
            current_path = self.image_dir / current_filename
            
            if not current_path.exists():
                logger.warning(f"Skipping missing image: {current_path}")
                continue
            
            logger.info(f"Processing image {i+1}/{max_images}: {current_filename}")
            
            # Load current image
            current_image = self.load_full_resolution_dng(current_path)
            if current_image is None:
                logger.warning(f"Failed to load {current_filename}, skipping")
                continue
            
            # Detect features in both images
            logger.info("Detecting features in result image...")
            kp1, desc1 = self.detect_features_full_res(result_image)
            
            logger.info("Detecting features in current image...")
            kp2, desc2 = self.detect_features_full_res(current_image)
            
            # Match features
            logger.info("Matching features...")
            homography, mask, matches = self.match_sequential_images(kp1, desc1, kp2, desc2)
            
            if homography is None:
                logger.warning(f"Failed to match {current_filename}, skipping")
                continue
            
            # Validate homography
            if not self.validate_homography(homography, current_image.shape):
                logger.warning(f"Invalid homography for {current_filename}, skipping")
                continue
            
            # Stitch images
            logger.info("Stitching images...")
            try:
                result_image = self.stitch_image_pair(current_image, result_image, homography)
                logger.info(f"Successfully stitched {current_filename}")
                
                # Save intermediate result
                intermediate_path = self.output_dir / f"intermediate_{i:02d}_{current_filename.replace('.DNG', '.jpg')}"
                result_bgr = cv2.cvtColor(result_image, cv2.COLOR_RGB2BGR)
                cv2.imwrite(str(intermediate_path), result_bgr)
                
            except Exception as e:
                logger.error(f"Failed to stitch {current_filename}: {e}")
                continue
        
        return result_image
    
    def run_sequential_stitching(self, start_idx: int = 0, max_images: int = 10, 
                                output_filename: str = "sequential_mosaic.jpg"):
        """Run the complete sequential stitching pipeline"""
        logger.info("="*60)
        logger.info("FULL RESOLUTION SEQUENTIAL STITCHING")
        logger.info("="*60)
        
        result = self.stitch_sequential_images(start_idx, max_images)
        
        if result is not None:
            # Save final result
            output_path = self.output_dir / output_filename
            result_bgr = cv2.cvtColor(result, cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(output_path), result_bgr)
            
            logger.info(f"Final mosaic saved: {output_path}")
            logger.info(f"Final mosaic size: {result.shape}")
            
            return str(output_path)
        else:
            logger.error("Sequential stitching failed")
            return None


def main():
    """Test sequential stitching"""
    base_dir = Path("/Users/aaroncelestian/Library/CloudStorage/Dropbox/Python/DroneDEM")
    
    stitcher = FullResolutionSequentialStitcher(
        metadata_csv=str(base_dir / "image_metadata_with_xmp_corrected.csv"),
        image_directory="/Users/aaroncelestian/Library/CloudStorage/Dropbox/Data/Drone/DJI_002",
        output_dir="full_res_sequential_test"
    )
    
    # Test with first 5 images
    result_path = stitcher.run_sequential_stitching(
        start_idx=0, 
        max_images=5, 
        output_filename="test_sequential_5_images.jpg"
    )
    
    if result_path:
        print(f"✅ Sequential stitching completed: {result_path}")
    else:
        print("❌ Sequential stitching failed")


if __name__ == "__main__":
    main()
