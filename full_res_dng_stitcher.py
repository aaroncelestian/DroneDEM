#!/usr/bin/env python3
"""
Full Resolution DNG Feature-Based Stitcher
Uses rawpy to extract full resolution from DNG files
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

try:
    import rawpy
    RAWPY_AVAILABLE = True
except ImportError:
    RAWPY_AVAILABLE = False
    logger.warning("rawpy not available - will try alternative DNG reading methods")

class FullResDNGStitcher:
    """
    Full-resolution DNG stitcher that reads actual raw data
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
    
    def load_dng_full_resolution(self, image_path: Path, max_dimension: int = 3000) -> Optional[np.ndarray]:
        """Load DNG at full resolution using rawpy or alternative methods"""
        
        if not image_path.exists():
            logger.error(f"Image not found: {image_path}")
            return None
        
        # Method 1: Try rawpy for full raw processing
        if RAWPY_AVAILABLE:
            try:
                with rawpy.imread(str(image_path)) as raw:
                    # Process to RGB with automatic settings
                    rgb = raw.postprocess(
                        use_camera_wb=True,
                        half_size=False,  # Full resolution
                        no_auto_bright=False,
                        output_bps=8  # 8-bit output
                    )
                    
                    # Convert RGB to BGR for OpenCV
                    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                    
                    # Resize if too large
                    h, w = bgr.shape[:2]
                    if max(h, w) > max_dimension:
                        scale = max_dimension / max(h, w)
                        new_w = int(w * scale)
                        new_h = int(h * scale)
                        bgr = cv2.resize(bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
                        logger.info(f"Resized from {w}x{h} to {new_w}x{new_h}")
                    
                    logger.info(f"Loaded DNG with rawpy: {bgr.shape}")
                    return bgr
                    
            except Exception as e:
                logger.warning(f"rawpy failed for {image_path}: {e}")
        
        # Method 2: Try dcraw command line tool
        try:
            import subprocess
            import tempfile
            
            with tempfile.NamedTemporaryFile(suffix='.ppm', delete=False) as tmp_file:
                tmp_path = tmp_file.name
            
            # Use dcraw to convert DNG to PPM
            cmd = ['dcraw', '-c', '-w', str(image_path)]
            with open(tmp_path, 'wb') as f:
                result = subprocess.run(cmd, stdout=f, stderr=subprocess.PIPE)
            
            if result.returncode == 0:
                # Read the PPM file
                img = cv2.imread(tmp_path)
                Path(tmp_path).unlink()  # Clean up
                
                if img is not None:
                    # Resize if too large
                    h, w = img.shape[:2]
                    if max(h, w) > max_dimension:
                        scale = max_dimension / max(h, w)
                        new_w = int(w * scale)
                        new_h = int(h * scale)
                        img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
                        logger.info(f"Resized from {w}x{h} to {new_w}x{new_h}")
                    
                    logger.info(f"Loaded DNG with dcraw: {img.shape}")
                    return img
            else:
                Path(tmp_path).unlink()  # Clean up on error
                
        except Exception as e:
            logger.warning(f"dcraw failed for {image_path}: {e}")
        
        # Method 3: Try imageio
        try:
            import imageio
            img_array = imageio.imread(str(image_path))
            
            # Convert to BGR if needed
            if len(img_array.shape) == 3:
                if img_array.shape[2] == 3:  # RGB
                    img = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
                else:
                    img = img_array
            else:
                img = cv2.cvtColor(img_array, cv2.COLOR_GRAY2BGR)
            
            # Resize if too large
            h, w = img.shape[:2]
            if max(h, w) > max_dimension:
                scale = max_dimension / max(h, w)
                new_w = int(w * scale)
                new_h = int(h * scale)
                img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
                logger.info(f"Resized from {w}x{h} to {new_w}x{new_h}")
            
            logger.info(f"Loaded DNG with imageio: {img.shape}")
            return img
            
        except Exception as e:
            logger.warning(f"imageio failed for {image_path}: {e}")
        
        # Method 4: Fallback to OpenCV (will get thumbnail)
        logger.warning(f"Using OpenCV fallback (thumbnail only) for {image_path}")
        img = cv2.imread(str(image_path))
        if img is not None:
            logger.info(f"Loaded DNG thumbnail with OpenCV: {img.shape}")
        return img
    
    def load_image_full_res(self, image_name: str) -> Optional[np.ndarray]:
        """Load image at full resolution"""
        # Find matching filename in metadata
        matching_rows = self.df[self.df['filename'].str.contains(image_name)]
        if matching_rows.empty:
            logger.error(f"No matching filename found for: {image_name}")
            return None
            
        filename = matching_rows.iloc[0]['filename']
        image_path = self.image_directory / filename
        
        return self.load_dng_full_resolution(image_path)
    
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
    
    def stitch_full_res_pair(self, image1_name: str, image2_name: str, match_data: Dict) -> Optional[np.ndarray]:
        """Stitch two images at full resolution"""
        # Load full resolution images
        img1_full = self.load_image_full_res(image1_name)
        img2_full = self.load_image_full_res(image2_name)
        
        if img1_full is None or img2_full is None:
            logger.error("Failed to load full resolution images")
            return None
        
        logger.info(f"Loaded full resolution images: {img1_full.shape} and {img2_full.shape}")
        
        # Extract feature points from match data
        matches = match_data['matches']
        
        if len(matches) < 4:
            logger.error("Not enough matches for homography")
            return None
        
        # Convert matches to point arrays
        pts1 = np.array([match['pt1'] for match in matches], dtype=np.float32)
        pts2 = np.array([match['pt2'] for match in matches], dtype=np.float32)
        
        logger.info(f"Using {len(pts1)} feature matches")
        
        # Calculate homography
        homography, mask = cv2.findHomography(pts2, pts1, cv2.RANSAC, 5.0)
        
        if homography is None:
            logger.error("Failed to calculate homography")
            return None
        
        # Get image dimensions
        h1, w1 = img1_full.shape[:2]
        h2, w2 = img2_full.shape[:2]
        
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
        
        logger.info(f"Full-res output size: {output_width}x{output_height}")
        
        # Warp images at full resolution
        warped_img2 = cv2.warpPerspective(img2_full, translation @ homography, (output_width, output_height))
        warped_img1 = cv2.warpPerspective(img1_full, translation, (output_width, output_height))
        
        # Create masks for blending
        mask1 = np.ones((h1, w1), dtype=np.uint8) * 255
        warped_mask1 = cv2.warpPerspective(mask1, translation, (output_width, output_height))
        
        mask2 = np.ones((h2, w2), dtype=np.uint8) * 255
        warped_mask2 = cv2.warpPerspective(mask2, translation @ homography, (output_width, output_height))
        
        # Create blended result
        result = np.zeros((output_height, output_width, 3), dtype=np.uint8)
        
        # Areas covered only by img1
        only_img1 = (warped_mask1 > 0) & (warped_mask2 == 0)
        result[only_img1] = warped_img1[only_img1]
        
        # Areas covered only by img2
        only_img2 = (warped_mask1 == 0) & (warped_mask2 > 0)
        result[only_img2] = warped_img2[only_img2]
        
        # Overlapping areas - blend with feathering
        overlap = (warped_mask1 > 0) & (warped_mask2 > 0)
        if np.any(overlap):
            # Simple blend for now
            result[overlap] = (warped_img1[overlap].astype(np.float32) * 0.5 + 
                             warped_img2[overlap].astype(np.float32) * 0.5).astype(np.uint8)
        
        logger.info(f"Full-res stitched result shape: {result.shape}")
        return result
    
    def create_full_res_stitched_mosaic(self, output_path: str = None) -> Optional[np.ndarray]:
        """Create full-resolution mosaic by stitching best matching pair"""
        # Load data
        self.load_metadata()
        self.load_feature_matches()
        
        # Find best matching pair
        best_match = self.find_best_match_pair(min_matches=100)
        
        if not best_match:
            logger.error("No good matching pairs found")
            return None
        
        image1_name, image2_name, match_data = best_match
        
        # Stitch the pair at full resolution
        result = self.stitch_full_res_pair(image1_name, image2_name, match_data)
        
        if result is not None and output_path:
            cv2.imwrite(output_path, result)
            logger.info(f"Full-res stitched mosaic saved to: {output_path}")
        
        return result


def main():
    """Test the full-resolution DNG stitcher"""
    
    # Paths
    metadata_csv = "image_metadata_with_xmp_corrected_gps_coordinates.csv"
    image_directory = "/Users/aaroncelestian/Library/CloudStorage/Dropbox/Data/Drone/DJI_002"
    feature_matches_json = "feature_matching/feature_matches.json"
    
    try:
        logger.info("Initializing full-resolution DNG stitcher...")
        
        stitcher = FullResDNGStitcher(
            metadata_csv=metadata_csv,
            image_directory=image_directory,
            feature_matches_json=feature_matches_json
        )
        
        # Create full-resolution stitched mosaic
        output_path = "full_res_dng_stitched_mosaic.jpg"
        stitched = stitcher.create_full_res_stitched_mosaic(output_path=output_path)
        
        if stitched is not None:
            logger.info(f"Success! Full-res DNG stitched mosaic shape: {stitched.shape}")
        else:
            logger.error("Full-resolution DNG stitching failed")
        
    except Exception as e:
        logger.error(f"Error in full-resolution DNG stitching: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
