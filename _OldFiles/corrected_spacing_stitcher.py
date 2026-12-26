#!/usr/bin/env python3
"""
Corrected Spacing Sequential Stitcher
Fixes excessive spacing by enforcing proper drone survey overlap constraints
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

class CorrectedSpacingStitcher:
    """Sequential stitcher with corrected spacing based on drone survey parameters"""
    
    def __init__(self, metadata_csv: str, image_directory: str, feature_matches_json: str):
        self.metadata_csv = metadata_csv
        self.image_directory = Path(image_directory)
        self.feature_matches_json = feature_matches_json
        
        self.df = None
        self.feature_matches = None
        
        # Drone survey parameters
        self.target_forward_overlap = 0.80  # 80% forward overlap
        self.target_side_overlap = 0.60     # 60% side overlap
        self.gsd_meters_per_pixel = 0.029   # From bucket calibration
        self.target_spacing_meters = 30.0   # Target 30m spacing
        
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
    
    def calculate_expected_pixel_spacing(self, image_width: int = 4000, image_height: int = 3000) -> Tuple[int, int]:
        """Calculate expected pixel spacing for proper overlap"""
        
        # For 80% forward overlap, images should be spaced by 20% of image height
        forward_spacing_pixels = int(image_height * (1 - self.target_forward_overlap))
        
        # For 60% side overlap, images should be spaced by 40% of image width  
        side_spacing_pixels = int(image_width * (1 - self.target_side_overlap))
        
        logger.info(f"Expected spacing: Forward={forward_spacing_pixels}px ({forward_spacing_pixels * self.gsd_meters_per_pixel:.1f}m), "
                   f"Side={side_spacing_pixels}px ({side_spacing_pixels * self.gsd_meters_per_pixel:.1f}m)")
        
        return forward_spacing_pixels, side_spacing_pixels
    
    def find_sequential_matches(self, max_images: int = 50) -> List[Tuple[str, str, List, Tuple[float, float]]]:
        """Find sequential image pairs and calculate corrected translations"""
        sequential_pairs = []
        
        # Calculate expected spacing
        expected_forward, expected_side = self.calculate_expected_pixel_spacing()
        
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
                    
                    # Calculate actual translation from features
                    actual_translation = self._calculate_feature_translation(matches)
                    
                    if actual_translation:
                        # Determine if this is primarily forward or side movement
                        tx, ty = actual_translation
                        
                        if abs(ty) > abs(tx):
                            # Forward movement - constrain to expected forward spacing
                            corrected_translation = (tx * 0.3, expected_forward if ty > 0 else -expected_forward)
                            direction = "Forward"
                        else:
                            # Side movement - constrain to expected side spacing  
                            corrected_translation = (expected_side if tx > 0 else -expected_side, ty * 0.3)
                            direction = "Side"
                        
                        sequential_pairs.append((img1, img2, matches, corrected_translation))
                        
                        logger.info(f"Found {len(matches)} matches between {img1} and {img2}")
                        logger.info(f"  {direction} movement - Actual: ({tx:.0f}, {ty:.0f})px, "
                                  f"Corrected: ({corrected_translation[0]:.0f}, {corrected_translation[1]:.0f})px")
        
        logger.info(f"Found {len(sequential_pairs)} sequential pairs with corrected translations")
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
    
    def _calculate_feature_translation(self, matches: List[Dict]) -> Optional[Tuple[float, float]]:
        """Calculate median translation from feature matches"""
        if len(matches) < 8:
            return None
        
        # Extract points
        pts1 = np.array([[m['pt1'][0], m['pt1'][1]] for m in matches], dtype=np.float32)
        pts2 = np.array([[m['pt2'][0], m['pt2'][1]] for m in matches], dtype=np.float32)
        
        # Calculate translation vectors
        translations = pts2 - pts1
        
        # Use median for robustness
        median_translation = np.median(translations, axis=0)
        
        return tuple(median_translation)
    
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
    
    def create_corrected_mosaic(self, output_path: str, max_images: int = 20) -> str:
        """Create mosaic with corrected spacing"""
        logger.info(f"Creating corrected spacing mosaic with up to {max_images} images...")
        
        self.load_data()
        
        # Find sequential matches with corrected translations
        sequential_pairs = self.find_sequential_matches(max_images)
        
        if not sequential_pairs:
            raise ValueError("No sequential pairs found")
        
        # Create appropriately sized canvas
        # With proper spacing, we need much less canvas space
        canvas_width, canvas_height = 6000, 4500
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
        
        # Place first image with distance-based blending
        self._place_image_with_blending(mosaic, weight_map, first_img, current_x, current_y)
        logger.info(f"Placed first image: {first_img_name} at ({current_x}, {current_y})")
        
        placed_images = 1
        
        # Process sequential pairs with corrected translations
        for img1_name, img2_name, matches, corrected_translation in sequential_pairs:
            # Skip if we already placed this as img1
            if img1_name != first_img_name and placed_images == 1:
                continue
            
            # Load second image
            img2 = self.load_image(img2_name)
            if img2 is None:
                continue
            
            # Use corrected translation
            offset_x, offset_y = corrected_translation
            
            next_x = current_x + int(offset_x)
            next_y = current_y + int(offset_y)
            
            # Ensure within canvas bounds
            next_x = max(0, min(next_x, canvas_width - img_w))
            next_y = max(0, min(next_y, canvas_height - img_h))
            
            # Place image with blending
            if self._place_image_with_blending(mosaic, weight_map, img2, next_x, next_y):
                spacing_meters = np.sqrt(offset_x**2 + offset_y**2) * self.gsd_meters_per_pixel
                logger.info(f"Placed image: {img2_name} at ({next_x}, {next_y}) "
                          f"[offset: ({int(offset_x)}, {int(offset_y)})px, {spacing_meters:.1f}m spacing]")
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
            padding = 50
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
        
        logger.info(f"Corrected spacing mosaic completed: {placed_images} images placed")
        logger.info(f"Mosaic saved: {output_path}")
        
        return output_path
    
    def _place_image_with_blending(self, mosaic: np.ndarray, weight_map: np.ndarray, 
                                  img: np.ndarray, x: int, y: int) -> bool:
        """Place image in mosaic with distance-based blending for smooth overlaps"""
        img_h, img_w = img.shape[:2]
        mosaic_h, mosaic_w = mosaic.shape[:2]
        
        # Check bounds and adjust if necessary
        start_x = max(0, x)
        start_y = max(0, y)
        end_x = min(mosaic_w, x + img_w)
        end_y = min(mosaic_h, y + img_h)
        
        if end_x <= start_x or end_y <= start_y:
            return False
        
        # Calculate image region to use
        img_start_x = start_x - x
        img_start_y = start_y - y
        img_end_x = img_start_x + (end_x - start_x)
        img_end_y = img_start_y + (end_y - start_y)
        
        img_region = img[img_start_y:img_end_y, img_start_x:img_end_x]
        
        if img_region.size == 0:
            return False
        
        # Create distance-based weights for smooth blending
        region_h, region_w = img_region.shape[:2]
        center_x, center_y = region_w // 2, region_h // 2
        
        # Create coordinate grids
        y_coords, x_coords = np.ogrid[:region_h, :region_w]
        
        # Distance from center
        distances = np.sqrt((x_coords - center_x)**2 + (y_coords - center_y)**2)
        max_distance = min(region_w, region_h) // 2
        
        # Gaussian falloff weights
        weights = np.exp(-distances / (max_distance * 0.5))
        
        # Apply weighted blending
        img_region_f = img_region.astype(np.float32)
        mosaic[start_y:end_y, start_x:end_x] += img_region_f * weights[:, :, np.newaxis]
        weight_map[start_y:end_y, start_x:end_x] += weights
        
        return True


def main():
    """Test the corrected spacing stitcher"""
    base_dir = Path("/Users/aaroncelestian/Library/CloudStorage/Dropbox/Python/DroneDEM")
    
    stitcher = CorrectedSpacingStitcher(
        metadata_csv=str(base_dir / "image_metadata_with_xmp_corrected.csv"),
        image_directory="/Users/aaroncelestian/Library/CloudStorage/Dropbox/Data/Drone/DJI_002",
        feature_matches_json=str(base_dir / "feature_matching/feature_matches.json")
    )
    
    try:
        output_path = stitcher.create_corrected_mosaic(
            output_path="corrected_spacing_mosaic.png",
            max_images=15
        )
        print(f"✅ Corrected spacing mosaic saved: {output_path}")
        
    except Exception as e:
        print(f"❌ Failed: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
