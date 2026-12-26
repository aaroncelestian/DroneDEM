#!/usr/bin/env python3
"""
Simple Image Stitcher using OpenCV
Uses existing feature matches to directly stitch overlapping images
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

class SimpleImageStitcher:
    """
    Simple image stitcher that uses OpenCV's built-in stitching capabilities
    """
    
    def __init__(self, metadata_csv: str, image_directory: str, feature_matches_json: str):
        """
        Initialize simple stitcher
        
        Parameters:
        -----------
        metadata_csv : str
            Path to CSV file containing image metadata
        image_directory : str
            Directory containing the drone images
        feature_matches_json : str
            Path to JSON file containing feature matches
        """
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
    
    def get_overlapping_images(self, min_matches: int = 50) -> List[str]:
        """Get list of images that have good feature matches"""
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
        
        # Find images with good matches
        good_images = set()
        for match_data in self.feature_matches.values():
            image1 = match_data['image1']
            image2 = match_data['image2']
            num_inliers = match_data['num_matches_inliers']
            
            if (image1 in available_images and image2 in available_images and 
                num_inliers >= min_matches):
                good_images.add(image1)
                good_images.add(image2)
        
        logger.info(f"Found {len(good_images)} images with good feature matches")
        return list(good_images)
    
    def load_images_for_stitching(self, image_names: List[str], max_images: int = 20) -> List[np.ndarray]:
        """Load images for stitching"""
        images = []
        loaded_count = 0
        
        for image_name in image_names:
            if loaded_count >= max_images:
                break
                
            # Find matching filename in metadata
            matching_rows = self.df[self.df['filename'].str.contains(image_name)]
            if matching_rows.empty:
                continue
                
            filename = matching_rows.iloc[0]['filename']
            image_path = self.image_directory / filename
            
            if not image_path.exists():
                continue
            
            # Load image
            img = cv2.imread(str(image_path))
            if img is not None:
                # Resize for faster stitching
                height, width = img.shape[:2]
                if width > 1000:
                    scale = 1000 / width
                    new_width = int(width * scale)
                    new_height = int(height * scale)
                    img = cv2.resize(img, (new_width, new_height))
                
                images.append(img)
                loaded_count += 1
                logger.info(f"Loaded image {loaded_count}: {filename}")
        
        logger.info(f"Loaded {len(images)} images for stitching")
        return images
    
    def stitch_images_opencv(self, images: List[np.ndarray]) -> Optional[np.ndarray]:
        """Stitch images using OpenCV's built-in stitcher"""
        logger.info(f"Stitching {len(images)} images using OpenCV...")
        
        # Create stitcher
        stitcher = cv2.Stitcher.create(cv2.Stitcher_PANORAMA)
        
        # Try stitching
        status, stitched = stitcher.stitch(images)
        
        if status == cv2.Stitcher_OK:
            logger.info("Stitching successful!")
            return stitched
        else:
            error_messages = {
                cv2.Stitcher_ERR_NEED_MORE_IMGS: "Need more images",
                cv2.Stitcher_ERR_HOMOGRAPHY_EST_FAIL: "Homography estimation failed",
                cv2.Stitcher_ERR_CAMERA_PARAMS_ADJUST_FAIL: "Camera parameter adjustment failed"
            }
            error_msg = error_messages.get(status, f"Unknown error: {status}")
            logger.error(f"Stitching failed: {error_msg}")
            return None
    
    def create_simple_stitched_mosaic(self, max_images: int = 20, output_path: str = None) -> Optional[np.ndarray]:
        """Create stitched mosaic using simple approach"""
        # Load data
        self.load_metadata()
        self.load_feature_matches()
        
        # Get overlapping images
        overlapping_images = self.get_overlapping_images(min_matches=30)
        
        if len(overlapping_images) < 2:
            logger.error("Not enough overlapping images found")
            return None
        
        # Load images
        images = self.load_images_for_stitching(overlapping_images, max_images)
        
        if len(images) < 2:
            logger.error("Not enough images loaded")
            return None
        
        # Stitch images
        stitched = self.stitch_images_opencv(images)
        
        if stitched is not None and output_path:
            cv2.imwrite(output_path, stitched)
            logger.info(f"Stitched mosaic saved to: {output_path}")
        
        return stitched


def main():
    """Test the simple image stitcher"""
    
    # Paths
    metadata_csv = "image_metadata_with_xmp_corrected_gps_coordinates.csv"
    image_directory = "/Users/aaroncelestian/Library/CloudStorage/Dropbox/Data/Drone/DJI_002"
    feature_matches_json = "feature_matching/feature_matches.json"
    
    try:
        logger.info("Initializing simple image stitcher...")
        
        stitcher = SimpleImageStitcher(
            metadata_csv=metadata_csv,
            image_directory=image_directory,
            feature_matches_json=feature_matches_json
        )
        
        # Create stitched mosaic
        output_path = "simple_stitched_mosaic.jpg"
        stitched = stitcher.create_simple_stitched_mosaic(
            max_images=15,  # Start with fewer images
            output_path=output_path
        )
        
        if stitched is not None:
            logger.info(f"Success! Stitched mosaic shape: {stitched.shape}")
        else:
            logger.error("Stitching failed")
        
    except Exception as e:
        logger.error(f"Error in simple stitching: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
