#!/usr/bin/env python3
"""
Robust Sequential Feature Stitcher
Handles extreme homography scales and creates proper mosaics
"""

import cv2
import numpy as np
import pandas as pd
import json
from pathlib import Path
import logging
from PIL import Image
from typing import List, Tuple, Optional, Dict

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)

class RobustSequentialStitcher:
    """Sequential stitcher with robust homography filtering and scale handling"""
    
    def __init__(self, metadata_csv: str, image_directory: str, feature_matches_json: str):
        self.metadata_csv = metadata_csv
        self.image_directory = Path(image_directory)
        self.feature_matches_json = feature_matches_json
        
        self.df = None
        self.feature_matches = None
        
    def load_data(self):
        """Load metadata and feature matches"""
        logger.info("Loading data...")
        
        # Load metadata
        self.df = pd.read_csv(self.metadata_csv)
        
        # Filter for nadir images
        if 'gimbal_pitch_degree' in self.df.columns:
            nadir_mask = (self.df['gimbal_pitch_degree'].notna() & 
                         (self.df['gimbal_pitch_degree'] >= -95) & 
                         (self.df['gimbal_pitch_degree'] <= -85))
            self.df = self.df[nadir_mask].copy()
        
        # Sort by timestamp
        if 'timestamp' in self.df.columns:
            self.df = self.df.sort_values('timestamp').reset_index(drop=True)
        
        # Load feature matches
        with open(self.feature_matches_json, 'r') as f:
            self.feature_matches = json.load(f)
        
        logger.info(f"Loaded {len(self.df)} nadir images and {len(self.feature_matches)} feature matches")
    
    def find_sequential_matches(self, max_images: int = 50) -> List[Tuple[str, str, List]]:
        """Find sequential image pairs with good feature matches"""
        sequential_pairs = []
        
        # Take first N images for sequential processing
        images_to_process = self.df.head(max_images)['filename'].tolist()
        
        for i in range(len(images_to_process) - 1):
            img1 = images_to_process[i]
            img2 = images_to_process[i + 1]
            
            # Find feature match between consecutive images
            match_key = self._find_match_key(img1, img2)
            if match_key:
                matches = self.feature_matches[match_key]['matches']
                if len(matches) >= 20:  # Quality threshold
                    sequential_pairs.append((img1, img2, matches))
                    logger.info(f"Found {len(matches)} matches between {img1} and {img2}")
        
        logger.info(f"Found {len(sequential_pairs)} sequential pairs")
        return sequential_pairs
    
    def _find_match_key(self, img1: str, img2: str) -> Optional[str]:
        """Find feature match key for two images"""
        img1_base = img1.replace('.DNG', '')
        img2_base = img2.replace('.DNG', '')
        
        for key, match_data in self.feature_matches.items():
            if ((match_data['image1'] == img1_base and match_data['image2'] == img2_base) or
                (match_data['image2'] == img1_base and match_data['image1'] == img2_base)):
                return key
        return None
    
    def calculate_robust_translation(self, matches: List[Dict]) -> Optional[Tuple[float, float]]:
        """Calculate robust translation using RANSAC on feature matches"""
        if len(matches) < 8:
            return None
        
        # Extract points
        pts1 = np.array([[m['pt1'][0], m['pt1'][1]] for m in matches], dtype=np.float32)
        pts2 = np.array([[m['pt2'][0], m['pt2'][1]] for m in matches], dtype=np.float32)
        
        # Use RANSAC to find robust translation
        # First try simple translation model
        best_translation = None
        best_inliers = 0
        
        for _ in range(100):  # RANSAC iterations
            # Sample 3 random points
            indices = np.random.choice(len(matches), 3, replace=False)
            sample_pts1 = pts1[indices]
            sample_pts2 = pts2[indices]
            
            # Calculate translation
            translation = np.mean(sample_pts2 - sample_pts1, axis=0)
            
            # Count inliers
            predicted_pts2 = pts1 + translation
            distances = np.linalg.norm(pts2 - predicted_pts2, axis=1)
            inliers = np.sum(distances < 10.0)  # 10 pixel threshold
            
            if inliers > best_inliers:
                best_inliers = inliers
                best_translation = translation
        
        if best_inliers >= len(matches) * 0.3:  # At least 30% inliers
            logger.info(f"Robust translation: ({best_translation[0]:.1f}, {best_translation[1]:.1f}) with {best_inliers}/{len(matches)} inliers")
            return tuple(best_translation)
        
        return None
    
    def load_image(self, filename: str, target_size: int = 1000) -> Optional[np.ndarray]:
        """Load and resize image"""
        image_path = self.image_directory / filename
        if not image_path.exists():
            image_path = self.image_directory / f"{filename}.DNG"
        
        if not image_path.exists():
            logger.warning(f"Image not found: {filename}")
            return None
        
        try:
            with Image.open(image_path) as img:
                if img.mode != 'RGB':
                    img = img.convert('RGB')
                
                # Resize maintaining aspect ratio
                width, height = img.size
                if max(width, height) > target_size:
                    if width > height:
                        new_width = target_size
                        new_height = int(height * target_size / width)
                    else:
                        new_height = target_size
                        new_width = int(width * target_size / height)
                    
                    img = img.resize((new_width, new_height), Image.Resampling.LANCZOS)
                
                return np.array(img)
        
        except Exception as e:
            logger.warning(f"Failed to load {filename}: {e}")
            return None
    
    def create_sequential_mosaic(self, output_path: str, max_images: int = 20) -> str:
        """Create mosaic by sequentially placing images with robust translations"""
        logger.info(f"Creating sequential mosaic with up to {max_images} images...")
        
        self.load_data()
        
        # Find sequential matches
        sequential_pairs = self.find_sequential_matches(max_images)
        
        if not sequential_pairs:
            raise ValueError("No sequential pairs found")
        
        # Create large canvas
        canvas_width, canvas_height = 10000, 8000
        mosaic = np.zeros((canvas_height, canvas_width, 3), dtype=np.float32)
        weight_map = np.zeros((canvas_height, canvas_width), dtype=np.float32)
        
        # Load and place first image in center
        first_img_name = sequential_pairs[0][0]
        first_img = self.load_image(first_img_name)
        
        if first_img is None:
            raise ValueError(f"Could not load first image: {first_img_name}")
        
        img_h, img_w = first_img.shape[:2]
        current_x = (canvas_width - img_w) // 2
        current_y = (canvas_height - img_h) // 2
        
        # Place first image
        self._place_image(mosaic, weight_map, first_img, current_x, current_y)
        logger.info(f"Placed first image: {first_img_name} at ({current_x}, {current_y})")
        
        placed_images = 1
        
        # Process sequential pairs
        for img1_name, img2_name, matches in sequential_pairs:
            # Skip if we already placed this as img1
            if img1_name != first_img_name and placed_images == 1:
                continue
            
            # Calculate robust translation
            translation = self.calculate_robust_translation(matches)
            if translation is None:
                logger.warning(f"Could not find robust translation for {img1_name} -> {img2_name}")
                continue
            
            # Load second image
            img2 = self.load_image(img2_name)
            if img2 is None:
                continue
            
            # Calculate placement position with scale factor
            scale_factor = 0.5  # Scale down the translation
            offset_x = int(translation[0] * scale_factor)
            offset_y = int(translation[1] * scale_factor)
            
            next_x = current_x + offset_x
            next_y = current_y + offset_y
            
            # Ensure within canvas bounds
            next_x = max(0, min(next_x, canvas_width - img_w))
            next_y = max(0, min(next_y, canvas_height - img_h))
            
            # Place image
            if self._place_image(mosaic, weight_map, img2, next_x, next_y):
                logger.info(f"Placed image: {img2_name} at ({next_x}, {next_y}) [offset: ({offset_x}, {offset_y})]")
                current_x, current_y = next_x, next_y
                placed_images += 1
            
            if placed_images >= max_images:
                break
        
        # Normalize mosaic
        valid_mask = weight_map > 0
        mosaic[valid_mask] = mosaic[valid_mask] / weight_map[valid_mask, np.newaxis]
        
        # Find content bounds and crop
        content_mask = weight_map > 0
        if np.any(content_mask):
            rows, cols = np.where(content_mask)
            min_row, max_row = rows.min(), rows.max()
            min_col, max_col = cols.min(), cols.max()
            
            # Add padding
            padding = 100
            min_row = max(0, min_row - padding)
            max_row = min(canvas_height, max_row + padding)
            min_col = max(0, min_col - padding)
            max_col = min(canvas_width, max_col + padding)
            
            # Crop to content
            mosaic = mosaic[min_row:max_row, min_col:max_col]
        
        # Convert and save
        mosaic = np.clip(mosaic, 0, 255).astype(np.uint8)
        mosaic_pil = Image.fromarray(mosaic)
        mosaic_pil.save(output_path, format='PNG', optimize=True)
        
        logger.info(f"Sequential mosaic completed: {placed_images} images placed")
        logger.info(f"Mosaic saved: {output_path}")
        
        return output_path
    
    def _place_image(self, mosaic: np.ndarray, weight_map: np.ndarray, 
                    img: np.ndarray, x: int, y: int) -> bool:
        """Place image in mosaic with bounds checking"""
        img_h, img_w = img.shape[:2]
        mosaic_h, mosaic_w = mosaic.shape[:2]
        
        # Check bounds
        if x < 0 or y < 0 or x + img_w > mosaic_w or y + img_h > mosaic_h:
            # Adjust to fit
            start_x = max(0, x)
            start_y = max(0, y)
            end_x = min(mosaic_w, x + img_w)
            end_y = min(mosaic_h, y + img_h)
            
            if end_x <= start_x or end_y <= start_y:
                return False
            
            # Crop image to fit
            img_start_x = start_x - x
            img_start_y = start_y - y
            img_end_x = img_start_x + (end_x - start_x)
            img_end_y = img_start_y + (end_y - start_y)
            
            img_region = img[img_start_y:img_end_y, img_start_x:img_end_x]
            
            if img_region.size == 0:
                return False
            
            # Place cropped region
            mosaic[start_y:end_y, start_x:end_x] = img_region.astype(np.float32)
            weight_map[start_y:end_y, start_x:end_x] = 1.0
        else:
            # Place full image
            mosaic[y:y+img_h, x:x+img_w] = img.astype(np.float32)
            weight_map[y:y+img_h, x:x+img_w] = 1.0
        
        return True


def main():
    """Test the robust sequential stitcher"""
    base_dir = Path("/Users/aaroncelestian/Library/CloudStorage/Dropbox/Python/DroneDEM")
    
    stitcher = RobustSequentialStitcher(
        metadata_csv=str(base_dir / "image_metadata_with_xmp_corrected.csv"),
        image_directory="/Users/aaroncelestian/Library/CloudStorage/Dropbox/Data/Drone/DJI_002",
        feature_matches_json=str(base_dir / "feature_matching/feature_matches.json")
    )
    
    try:
        output_path = stitcher.create_sequential_mosaic(
            output_path="robust_sequential_mosaic.png",
            max_images=15
        )
        print(f"✅ Robust sequential mosaic saved: {output_path}")
        
    except Exception as e:
        print(f"❌ Failed: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
