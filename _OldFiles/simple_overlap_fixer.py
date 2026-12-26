#!/usr/bin/env python3
"""
Simple Overlap Fixer
Direct approach to fix image overlap issues using feature matches
"""

import pandas as pd
import numpy as np
import cv2
import json
import logging
from pathlib import Path
from PIL import Image
import math

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class SimpleOverlapFixer:
    def __init__(self, metadata_csv, feature_matches_json, image_directory=None):
        self.metadata_csv = metadata_csv
        self.feature_matches_json = feature_matches_json
        self.image_directory = Path(image_directory) if image_directory else None
        self.df = None
        self.feature_matches = None
        
    def load_data(self):
        """Load metadata and feature matches"""
        logger.info("Loading data...")
        self.df = pd.read_csv(self.metadata_csv)
        
        # Filter nadir images and sort by filename for sequential order
        nadir_mask = (self.df['gimbal_pitch_degree'].notna() & 
                     (self.df['gimbal_pitch_degree'] >= -95) & 
                     (self.df['gimbal_pitch_degree'] <= -85))
        self.df = self.df[nadir_mask].copy()
        self.df = self.df.sort_values('filename').reset_index(drop=True)
        
        with open(self.feature_matches_json, 'r') as f:
            self.feature_matches = json.load(f)
            
        logger.info(f"Loaded {len(self.df)} nadir images and {len(self.feature_matches)} feature matches")
    
    def calculate_translation_from_matches(self, matches_data):
        """Calculate average translation from feature match points"""
        if 'matches' not in matches_data or len(matches_data['matches']) == 0:
            return 0, 0
            
        translations = []
        for match in matches_data['matches']:
            pt1 = match['pt1']  # Point in first image
            pt2 = match['pt2']  # Corresponding point in second image
            
            # Translation is the difference between corresponding points
            dx = pt2[0] - pt1[0]
            dy = pt2[1] - pt1[1]
            translations.append((dx, dy))
        
        # Calculate median translation (more robust than mean)
        if translations:
            dx_values = [t[0] for t in translations]
            dy_values = [t[1] for t in translations]
            median_dx = np.median(dx_values)
            median_dy = np.median(dy_values)
            return median_dx, median_dy
        
        return 0, 0
    
    def create_sequential_mosaic(self, output_path, max_images=30):
        """Create mosaic using sequential image placement with feature-based corrections"""
        logger.info(f"Creating sequential mosaic with {max_images} images...")
        
        # Use first N images for testing
        if len(self.df) > max_images:
            selected_df = self.df.head(max_images).copy()
        else:
            selected_df = self.df.copy()
        
        # Load first image to get dimensions
        first_row = selected_df.iloc[0]
        if 'filepath' in first_row and pd.notna(first_row['filepath']):
            first_image_path = Path(first_row['filepath'])
        else:
            first_image_path = self.image_directory / first_row['filename']
            
        if not first_image_path.exists():
            raise FileNotFoundError(f"First image not found: {first_image_path}")
        
        first_img = cv2.imread(str(first_image_path))
        if first_img is None:
            raise ValueError(f"Could not load first image: {first_image_path}")
        
        first_img = cv2.cvtColor(first_img, cv2.COLOR_BGR2RGB)
        img_height, img_width = first_img.shape[:2]
        
        logger.info(f"Image dimensions: {img_width}x{img_height}")
        
        # Create large mosaic canvas
        mosaic_width = img_width * 6  # Allow for 6 images horizontally
        mosaic_height = img_height * 4  # Allow for 4 images vertically
        mosaic = np.zeros((mosaic_height, mosaic_width, 4), dtype=np.uint8)
        
        # Place first image at center
        start_x = mosaic_width // 2 - img_width // 2
        start_y = mosaic_height // 2 - img_height // 2
        
        # Track positions
        positions = {selected_df.iloc[0]['filename']: (start_x, start_y)}
        
        # Place first image
        mosaic[start_y:start_y+img_height, start_x:start_x+img_width, :3] = first_img
        mosaic[start_y:start_y+img_height, start_x:start_x+img_width, 3] = 255  # Alpha
        
        placed_count = 1
        logger.info(f"Placed first image: {selected_df.iloc[0]['filename']} at ({start_x}, {start_y})")
        
        # Place subsequent images using feature matches
        for i in range(1, len(selected_df)):
            current_filename = selected_df.iloc[i]['filename']
            prev_filename = selected_df.iloc[i-1]['filename']
            
            # Load current image using filepath from CSV
            current_row = selected_df.iloc[i]
            if 'filepath' in current_row and pd.notna(current_row['filepath']):
                current_image_path = Path(current_row['filepath'])
            else:
                current_image_path = self.image_directory / current_filename
                
            if not current_image_path.exists():
                logger.warning(f"Image not found: {current_image_path}")
                continue
                
            current_img = cv2.imread(str(current_image_path))
            if current_img is None:
                logger.warning(f"Could not load image: {current_image_path}")
                continue
                
            current_img = cv2.cvtColor(current_img, cv2.COLOR_BGR2RGB)
            
            # Find feature match between previous and current image
            match_key1 = f"{prev_filename}_{current_filename}"
            match_key2 = f"{current_filename}_{prev_filename}"
            
            translation_x, translation_y = 0, 0
            
            if match_key1 in self.feature_matches:
                translation_x, translation_y = self.calculate_translation_from_matches(
                    self.feature_matches[match_key1])
            elif match_key2 in self.feature_matches:
                # Reverse the translation if match is in opposite direction
                tx, ty = self.calculate_translation_from_matches(self.feature_matches[match_key2])
                translation_x, translation_y = -tx, -ty
            else:
                # No feature match found, use default spacing
                logger.warning(f"No feature match found for {prev_filename} -> {current_filename}")
                translation_x, translation_y = img_width * 0.2, 0  # 20% overlap
            
            # Calculate position based on previous image position and translation
            prev_x, prev_y = positions[prev_filename]
            new_x = int(prev_x + translation_x)
            new_y = int(prev_y + translation_y)
            
            # Ensure image fits in mosaic
            if (new_x >= 0 and new_x + img_width < mosaic_width and 
                new_y >= 0 and new_y + img_height < mosaic_height):
                
                # Blend with existing content
                mosaic_region = mosaic[new_y:new_y+img_height, new_x:new_x+img_width]
                
                # Simple alpha blending where images overlap
                existing_alpha = mosaic_region[:, :, 3]
                overlap_mask = existing_alpha > 0
                
                # Where there's no existing content, place new image directly
                no_overlap_mask = existing_alpha == 0
                mosaic_region[no_overlap_mask, :3] = current_img[no_overlap_mask]
                mosaic_region[no_overlap_mask, 3] = 255
                
                # Where there's overlap, blend 50/50
                if np.any(overlap_mask):
                    mosaic_region[overlap_mask, :3] = (
                        mosaic_region[overlap_mask, :3] * 0.5 + 
                        current_img[overlap_mask] * 0.5
                    ).astype(np.uint8)
                
                positions[current_filename] = (new_x, new_y)
                placed_count += 1
                
                logger.info(f"Placed image {i+1}: {current_filename} at ({new_x}, {new_y}) "
                           f"with translation ({translation_x:.1f}, {translation_y:.1f})")
            else:
                logger.warning(f"Image {current_filename} would be placed outside mosaic bounds")
        
        logger.info(f"Successfully placed {placed_count} images in mosaic")
        
        # Crop to content bounds
        # Find the bounding box of all non-zero alpha pixels
        alpha_channel = mosaic[:, :, 3]
        rows = np.any(alpha_channel > 0, axis=1)
        cols = np.any(alpha_channel > 0, axis=0)
        
        if np.any(rows) and np.any(cols):
            y_min, y_max = np.where(rows)[0][[0, -1]]
            x_min, x_max = np.where(cols)[0][[0, -1]]
            
            # Add some padding
            padding = 50
            y_min = max(0, y_min - padding)
            y_max = min(mosaic_height, y_max + padding)
            x_min = max(0, x_min - padding)
            x_max = min(mosaic_width, x_max + padding)
            
            cropped_mosaic = mosaic[y_min:y_max, x_min:x_max]
        else:
            cropped_mosaic = mosaic
        
        # Save mosaic
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        mosaic_pil = Image.fromarray(cropped_mosaic, mode='RGBA')
        mosaic_pil.save(output_path, format='PNG', optimize=True)
        
        logger.info(f"Sequential mosaic saved: {output_path}")
        logger.info(f"Final mosaic size: {cropped_mosaic.shape[1]}x{cropped_mosaic.shape[0]}")
        
        return str(output_path), placed_count
    
    def analyze_overlap_patterns(self):
        """Analyze the actual overlap patterns from feature matches"""
        logger.info("Analyzing overlap patterns...")
        
        overlaps = []
        for match_key, match_data in self.feature_matches.items():
            if match_data['num_matches_inliers'] < 20:
                continue
                
            # Calculate translation
            tx, ty = self.calculate_translation_from_matches(match_data)
            
            # Estimate overlap percentage (rough approximation)
            img_width = 4000  # Typical image width
            img_height = 3000  # Typical image height
            
            overlap_x = max(0, (img_width - abs(tx)) / img_width * 100)
            overlap_y = max(0, (img_height - abs(ty)) / img_height * 100)
            
            overlaps.append({
                'match_key': match_key,
                'translation_x': tx,
                'translation_y': ty,
                'overlap_x': overlap_x,
                'overlap_y': overlap_y,
                'matches': match_data['num_matches_inliers']
            })
        
        # Sort by number of matches (quality indicator)
        overlaps.sort(key=lambda x: x['matches'], reverse=True)
        
        logger.info(f"Analyzed {len(overlaps)} feature matches")
        
        if overlaps:
            avg_overlap_x = np.mean([o['overlap_x'] for o in overlaps])
            avg_overlap_y = np.mean([o['overlap_y'] for o in overlaps])
            logger.info(f"Average overlap: X={avg_overlap_x:.1f}%, Y={avg_overlap_y:.1f}%")
        
        return overlaps

def main():
    """Test simple overlap fixer"""
    fixer = SimpleOverlapFixer(
        metadata_csv="image_metadata_with_xmp_corrected.csv",
        feature_matches_json="feature_matching/feature_matches.json",
        image_directory=None  # Will use filepath from CSV
    )
    
    try:
        fixer.load_data()
        
        # Analyze overlap patterns
        overlaps = fixer.analyze_overlap_patterns()
        
        # Create sequential mosaic
        mosaic_path, placed_count = fixer.create_sequential_mosaic(
            output_path="simple_overlap_fix/sequential_mosaic.png",
            max_images=20  # Start with fewer images for testing
        )
        
        print(f"✅ Simple overlap fix completed:")
        print(f"  Analyzed {len(overlaps)} feature matches")
        print(f"  Placed {placed_count} images in mosaic")
        print(f"  Mosaic saved: {mosaic_path}")
        print(f"\n🔍 This approach uses feature matches to determine actual image positions")
        print(f"   instead of relying on inaccurate GPS coordinates.")
        
    except Exception as e:
        print(f"Error in simple overlap fix: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
