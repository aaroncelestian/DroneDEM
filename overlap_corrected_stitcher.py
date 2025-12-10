#!/usr/bin/env python3
"""
Overlap-Corrected Sequential Stitcher
Corrects for incomplete feature detection to achieve proper image overlap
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

class OverlapCorrectedStitcher:
    """Sequential stitcher that corrects for incomplete overlap detection"""
    
    def __init__(self, metadata_csv: str, image_directory: str, feature_matches_json: str):
        self.metadata_csv = metadata_csv
        self.image_directory = Path(image_directory)
        self.feature_matches_json = feature_matches_json
        
        self.df = None
        self.feature_matches = None
        
        # Expected overlap parameters for drone surveys
        self.expected_forward_overlap = 0.80  # 80% forward overlap
        self.expected_side_overlap = 0.60     # 60% side overlap
        
        # Image dimensions (typical drone)
        self.img_width = 4000
        self.img_height = 3000
        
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
    
    def calculate_corrected_translation(self, matches: List[Dict]) -> Optional[Tuple[float, float]]:
        """Calculate translation corrected for expected overlap"""
        if len(matches) < 8:
            return None
        
        # Extract points
        pts1 = np.array([[m['pt1'][0], m['pt1'][1]] for m in matches], dtype=np.float32)
        pts2 = np.array([[m['pt2'][0], m['pt2'][1]] for m in matches], dtype=np.float32)
        
        # Calculate raw feature-based translation
        raw_translation = np.median(pts2 - pts1, axis=0)
        
        # Determine direction (forward vs side)
        abs_x = abs(raw_translation[0])
        abs_y = abs(raw_translation[1])
        
        if abs_y > abs_x:
            # Forward overlap (Y direction)
            expected_translation = self.img_height * (1 - self.expected_forward_overlap)  # 600px
            direction = "forward"
        else:
            # Side overlap (X direction)
            expected_translation = self.img_width * (1 - self.expected_side_overlap)  # 1600px
            direction = "side"
        
        # Calculate correction factor
        actual_magnitude = max(abs_x, abs_y)
        correction_factor = expected_translation / actual_magnitude if actual_magnitude > 0 else 1.0
        
        # Apply correction while preserving direction
        corrected_translation = raw_translation * correction_factor
        
        logger.info(f"Translation correction: {direction}, raw={actual_magnitude:.0f}px, "
                   f"expected={expected_translation:.0f}px, factor={correction_factor:.2f}x")
        
        return tuple(corrected_translation)
    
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
    
    def create_overlap_corrected_mosaic(self, output_path: str, max_images: int = 20) -> str:
        """Create mosaic with overlap-corrected positioning"""
        logger.info(f"Creating overlap-corrected mosaic with up to {max_images} images...")
        
        self.load_data()
        
        # Find sequential matches
        sequential_pairs = self.find_sequential_matches(max_images)
        
        if not sequential_pairs:
            raise ValueError("No sequential pairs found")
        
        # Create large canvas
        canvas_width, canvas_height = 15000, 12000  # Larger canvas for corrected spacing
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
        
        # Process sequential pairs with corrected translations
        for img1_name, img2_name, matches in sequential_pairs:
            # Skip if we already placed this as img1
            if img1_name != first_img_name and placed_images == 1:
                continue
            
            # Calculate corrected translation
            corrected_translation = self.calculate_corrected_translation(matches)
            if corrected_translation is None:
                logger.warning(f"Could not calculate corrected translation for {img1_name} -> {img2_name}")
                continue
            
            # Load second image
            img2 = self.load_image(img2_name)
            if img2 is None:
                continue
            
            # Calculate placement position (scale down for display)
            display_scale = 0.25  # Scale down the corrected translation for display
            offset_x = int(corrected_translation[0] * display_scale)
            offset_y = int(corrected_translation[1] * display_scale)
            
            next_x = current_x + offset_x
            next_y = current_y + offset_y
            
            # Ensure within canvas bounds
            next_x = max(0, min(next_x, canvas_width - img_w))
            next_y = max(0, min(next_y, canvas_height - img_h))
            
            # Place image with blending
            if self._place_image_with_blending(mosaic, weight_map, img2, next_x, next_y):
                logger.info(f"Placed image: {img2_name} at ({next_x}, {next_y}) "
                           f"[corrected offset: ({offset_x}, {offset_y})]")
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
        
        logger.info(f"Overlap-corrected mosaic completed: {placed_images} images placed")
        logger.info(f"Mosaic saved: {output_path}")
        
        return output_path
    
    def _place_image_with_blending(self, mosaic: np.ndarray, weight_map: np.ndarray, 
                                  img: np.ndarray, x: int, y: int) -> bool:
        """Place image with weighted blending for overlap regions"""
        img_h, img_w = img.shape[:2]
        mosaic_h, mosaic_w = mosaic.shape[:2]
        
        # Check bounds and adjust
        start_x = max(0, x)
        start_y = max(0, y)
        end_x = min(mosaic_w, x + img_w)
        end_y = min(mosaic_h, y + img_h)
        
        if end_x <= start_x or end_y <= start_y:
            return False
        
        # Calculate image region
        img_start_x = start_x - x
        img_start_y = start_y - y
        img_end_x = img_start_x + (end_x - start_x)
        img_end_y = img_start_y + (end_y - start_y)
        
        img_region = img[img_start_y:img_end_y, img_start_x:img_end_x]
        
        if img_region.size == 0:
            return False
        
        # Get existing content in this region
        existing_weights = weight_map[start_y:end_y, start_x:end_x]
        
        # Create weight for new image (fade at edges for blending)
        new_weight = np.ones((img_region.shape[0], img_region.shape[1]), dtype=np.float32)
        
        # Apply feathering at edges
        fade_width = min(20, min(img_region.shape[0], img_region.shape[1]) // 4)
        if fade_width > 0:
            for i in range(fade_width):
                alpha = i / fade_width
                new_weight[i, :] *= alpha  # Top edge
                new_weight[-i-1, :] *= alpha  # Bottom edge
                new_weight[:, i] *= alpha  # Left edge
                new_weight[:, -i-1] *= alpha  # Right edge
        
        # Blend with existing content
        total_weight = existing_weights + new_weight
        
        # Update mosaic with weighted average
        mosaic_region = mosaic[start_y:end_y, start_x:end_x]
        
        # Where there's existing content, blend
        blend_mask = existing_weights > 0
        if np.any(blend_mask):
            blended = (mosaic_region * existing_weights[..., np.newaxis] + 
                      img_region.astype(np.float32) * new_weight[..., np.newaxis])
            blended[total_weight > 0] = blended[total_weight > 0] / total_weight[total_weight > 0, np.newaxis]
            mosaic[start_y:end_y, start_x:end_x] = blended
        else:
            # No existing content, just place the image
            mosaic[start_y:end_y, start_x:end_x] = img_region.astype(np.float32)
        
        # Update weight map
        weight_map[start_y:end_y, start_x:end_x] = total_weight
        
        return True
    
    def _place_image(self, mosaic: np.ndarray, weight_map: np.ndarray, 
                    img: np.ndarray, x: int, y: int) -> bool:
        """Simple image placement without blending"""
        img_h, img_w = img.shape[:2]
        mosaic_h, mosaic_w = mosaic.shape[:2]
        
        # Check bounds and adjust
        start_x = max(0, x)
        start_y = max(0, y)
        end_x = min(mosaic_w, x + img_w)
        end_y = min(mosaic_h, y + img_h)
        
        if end_x <= start_x or end_y <= start_y:
            return False
        
        # Calculate image region
        img_start_x = start_x - x
        img_start_y = start_y - y
        img_end_x = img_start_x + (end_x - start_x)
        img_end_y = img_start_y + (end_y - start_y)
        
        img_region = img[img_start_y:img_end_y, img_start_x:img_end_x]
        
        if img_region.size == 0:
            return False
        
        # Place image
        mosaic[start_y:end_y, start_x:end_x] = img_region.astype(np.float32)
        weight_map[start_y:end_y, start_x:end_x] = 1.0
        
        return True


def main():
    """Test the overlap-corrected stitcher"""
    base_dir = Path("/Users/aaroncelestian/Library/CloudStorage/Dropbox/Python/DroneDEM")
    
    stitcher = OverlapCorrectedStitcher(
        metadata_csv=str(base_dir / "image_metadata_with_xmp_corrected.csv"),
        image_directory="/Users/aaroncelestian/Library/CloudStorage/Dropbox/Data/Drone/DJI_002",
        feature_matches_json=str(base_dir / "feature_matching/feature_matches.json")
    )
    
    try:
        output_path = stitcher.create_overlap_corrected_mosaic(
            output_path="overlap_corrected_mosaic.png",
            max_images=15
        )
        print(f"✅ Overlap-corrected mosaic saved: {output_path}")
        
    except Exception as e:
        print(f"❌ Failed: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
