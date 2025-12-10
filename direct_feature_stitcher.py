#!/usr/bin/env python3
"""
Direct Feature-Based Stitcher
Uses the actual feature matches to directly stitch overlapping images
"""

import cv2
import numpy as np
import pandas as pd
from pathlib import Path
import json
from typing import List, Tuple, Optional, Dict
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DirectFeatureStitcher:
    """
    Direct stitcher that uses existing feature matches to stitch images
    """
    
    def __init__(self, metadata_csv: str, image_directory: str, feature_matches_json: str):
        self.metadata_csv = metadata_csv
        self.image_directory = Path(image_directory)
        self.feature_matches_json = feature_matches_json
        self.df = None
        self.feature_matches = None
        
    def load_metadata(self) -> pd.DataFrame:
        """Load metadata"""
        logger.info("Loading metadata...")
        self.df = pd.read_csv(self.metadata_csv)
        
        # Filter for nadir images if available
        if 'nadir_image' in self.df.columns:
            nadir_count_before = len(self.df)
            self.df = self.df[self.df['nadir_image'] == True].copy()
            logger.info(f"Filtered to {len(self.df)} nadir images (from {nadir_count_before} total)")
        
        return self.df
    
    def load_feature_matches(self) -> Dict:
        """Load feature matches"""
        logger.info("Loading feature matches...")
        with open(self.feature_matches_json, 'r') as f:
            self.feature_matches = json.load(f)
        logger.info(f"Loaded {len(self.feature_matches)} feature match pairs")
        return self.feature_matches
    
    def load_image(self, image_name: str, max_size: int = 2400) -> Optional[np.ndarray]:
        """Load image by name"""
        # Find matching filename in metadata
        matching_rows = self.df[self.df['filename'].str.contains(image_name)]
        if matching_rows.empty:
            return None
            
        filename = matching_rows.iloc[0]['filename']
        image_path = self.image_directory / filename
        
        if not image_path.exists():
            return None
        
        # Load image
        img = cv2.imread(str(image_path))
        if img is not None:
            # Resize for manageable stitching
            height, width = img.shape[:2]
            if max(width, height) > max_size:
                scale = max_size / max(width, height)
                new_width = int(width * scale)
                new_height = int(height * scale)
                img = cv2.resize(img, (new_width, new_height))
        
        return img
    
    def find_best_match_pair(self, min_matches: int = 200) -> Optional[Tuple[str, str, Dict]]:
        """Find the best matching pair of images"""
        if self.feature_matches is None:
            self.load_feature_matches()
        
        if self.df is None:
            self.load_metadata()
        
        # Get available image names
        available_images = set()
        for _, row in self.df.iterrows():
            filename = row['filename']
            image_name = Path(filename).stem
            available_images.add(image_name)
        
        best_match = None
        best_count = 0
        
        for match_key, match_data in self.feature_matches.items():
            image1 = match_data['image1']
            image2 = match_data['image2']
            num_inliers = match_data['num_matches_inliers']
            
            if (image1 in available_images and image2 in available_images and 
                num_inliers >= min_matches and num_inliers > best_count):
                best_match = (image1, image2, match_data)
                best_count = num_inliers
        
        if best_match:
            logger.info(f"Best match: {best_match[0]} <-> {best_match[1]} ({best_count} matches)")
        
        return best_match
    
    def stitch_using_matches(self, image1_name: str, image2_name: str, match_data: Dict) -> Optional[np.ndarray]:
        """Stitch two images using their feature matches"""
        # Load images
        img1 = self.load_image(image1_name)
        img2 = self.load_image(image2_name)
        
        if img1 is None or img2 is None:
            logger.error("Failed to load images")
            return None
        
        logger.info(f"Loaded images: {img1.shape} and {img2.shape}")
        
        # Extract feature points from match data
        matches = match_data['matches']
        
        if len(matches) < 4:
            logger.error("Not enough matches for homography")
            return None
        
        # Convert matches to point arrays
        pts1 = []
        pts2 = []
        
        for match in matches:
            pts1.append(match['pt1'])
            pts2.append(match['pt2'])
        
        pts1 = np.array(pts1, dtype=np.float32)
        pts2 = np.array(pts2, dtype=np.float32)
        
        logger.info(f"Using {len(pts1)} feature matches")
        
        # Calculate homography
        homography, mask = cv2.findHomography(pts2, pts1, cv2.RANSAC, 5.0)
        
        if homography is None:
            logger.error("Failed to calculate homography")
            return None
        
        # Get image dimensions
        h1, w1 = img1.shape[:2]
        h2, w2 = img2.shape[:2]
        
        # Find corners of img2 in img1's coordinate system
        corners2 = np.array([[0, 0], [w2, 0], [w2, h2], [0, h2]], dtype=np.float32).reshape(-1, 1, 2)
        transformed_corners = cv2.perspectiveTransform(corners2, homography)
        
        # Find the bounding box for the stitched image
        all_corners = np.concatenate([
            np.array([[0, 0], [w1, 0], [w1, h1], [0, h1]], dtype=np.float32).reshape(-1, 1, 2),
            transformed_corners
        ])
        
        x_coords = all_corners[:, 0, 0]
        y_coords = all_corners[:, 0, 1]
        
        min_x, max_x = int(np.floor(x_coords.min())), int(np.ceil(x_coords.max()))
        min_y, max_y = int(np.floor(y_coords.min())), int(np.ceil(y_coords.max()))
        
        # Calculate translation to make all coordinates positive
        translation = np.array([[1, 0, -min_x], [0, 1, -min_y], [0, 0, 1]], dtype=np.float32)
        
        # Calculate output size
        output_width = max_x - min_x
        output_height = max_y - min_y
        
        logger.info(f"Output size: {output_width}x{output_height}")
        
        # Warp img2 to align with img1
        warped_img2 = cv2.warpPerspective(img2, translation @ homography, (output_width, output_height))
        
        # Warp img1 with just translation
        warped_img1 = cv2.warpPerspective(img1, translation, (output_width, output_height))
        
        # Create masks for blending
        mask1 = np.zeros((h1, w1), dtype=np.uint8)
        mask1[:] = 255
        warped_mask1 = cv2.warpPerspective(mask1, translation, (output_width, output_height))
        
        mask2 = np.zeros((h2, w2), dtype=np.uint8)
        mask2[:] = 255
        warped_mask2 = cv2.warpPerspective(mask2, translation @ homography, (output_width, output_height))
        
        # Create blended result
        result = np.zeros((output_height, output_width, 3), dtype=np.uint8)
        
        # Areas covered only by img1
        only_img1 = (warped_mask1 > 0) & (warped_mask2 == 0)
        result[only_img1] = warped_img1[only_img1]
        
        # Areas covered only by img2
        only_img2 = (warped_mask1 == 0) & (warped_mask2 > 0)
        result[only_img2] = warped_img2[only_img2]
        
        # Overlapping areas - blend
        overlap = (warped_mask1 > 0) & (warped_mask2 > 0)
        if np.any(overlap):
            result[overlap] = (warped_img1[overlap].astype(np.float32) * 0.5 + 
                             warped_img2[overlap].astype(np.float32) * 0.5).astype(np.uint8)
        
        logger.info(f"Stitched result shape: {result.shape}")
        return result
    
    def create_direct_stitched_mosaic(self, output_path: str = None) -> Optional[np.ndarray]:
        """Create mosaic by directly stitching best matching pair"""
        # Load data
        self.load_metadata()
        self.load_feature_matches()
        
        # Find best matching pair
        best_match = self.find_best_match_pair(min_matches=100)
        
        if not best_match:
            logger.error("No good matching pairs found")
            return None
        
        image1_name, image2_name, match_data = best_match
        
        # Stitch the pair
        result = self.stitch_using_matches(image1_name, image2_name, match_data)
        
        if result is not None and output_path:
            cv2.imwrite(output_path, result)
            logger.info(f"Direct stitched mosaic saved to: {output_path}")
        
        return result


def main():
    """Test the direct feature stitcher"""
    
    # Paths
    metadata_csv = "image_metadata_with_xmp_corrected_gps_coordinates.csv"
    image_directory = "/Users/aaroncelestian/Library/CloudStorage/Dropbox/Data/Drone/DJI_002"
    feature_matches_json = "feature_matching/feature_matches.json"
    
    try:
        logger.info("Initializing direct feature stitcher...")
        
        stitcher = DirectFeatureStitcher(
            metadata_csv=metadata_csv,
            image_directory=image_directory,
            feature_matches_json=feature_matches_json
        )
        
        # Create direct stitched mosaic
        output_path = "direct_stitched_mosaic.jpg"
        stitched = stitcher.create_direct_stitched_mosaic(output_path=output_path)
        
        if stitched is not None:
            logger.info(f"Success! Direct stitched mosaic shape: {stitched.shape}")
        else:
            logger.error("Direct stitching failed")
        
    except Exception as e:
        logger.error(f"Error in direct stitching: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
