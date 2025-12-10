#!/usr/bin/env python3
"""
GPS Correction-Based Image Stitcher
Uses feature matches to correct GPS positioning errors and create accurate mosaics
"""

import pandas as pd
import numpy as np
import cv2
import json
import logging
from pathlib import Path
from pyproj import Proj
import math
from PIL import Image

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class GPSCorrectionStitcher:
    def __init__(self, metadata_csv, feature_matches_json, image_directory):
        self.metadata_csv = metadata_csv
        self.feature_matches_json = feature_matches_json
        self.image_directory = Path(image_directory)
        self.df = None
        self.feature_matches = None
        self.utm_proj = Proj(proj='utm', zone=12, ellps='WGS84', preserve_units=False)
        self.corrected_positions = {}
        
    def load_data(self):
        """Load metadata and feature matches"""
        logger.info("Loading data...")
        self.df = pd.read_csv(self.metadata_csv)
        
        # Filter nadir images
        nadir_mask = (self.df['gimbal_pitch_degree'].notna() & 
                     (self.df['gimbal_pitch_degree'] >= -95) & 
                     (self.df['gimbal_pitch_degree'] <= -85))
        self.df = self.df[nadir_mask].copy()
        self.df = self.df.reset_index(drop=True)
        
        with open(self.feature_matches_json, 'r') as f:
            self.feature_matches = json.load(f)
            
        logger.info(f"Loaded {len(self.df)} nadir images and {len(self.feature_matches)} feature matches")
    
    def calculate_gsd(self, altitude_m=80):
        """Calculate Ground Sample Distance"""
        # DJI Mini 4 Pro specs
        focal_length_mm = 6.72
        sensor_width_mm = 9.7
        image_width_px = 4000
        
        gsd = (altitude_m * sensor_width_mm) / (focal_length_mm * image_width_px)
        logger.info(f"Calculated GSD: {gsd:.4f} meters/pixel at {altitude_m}m altitude")
        return gsd
    
    def apply_gps_corrections(self):
        """Apply feature-based corrections to GPS positions"""
        logger.info("Applying GPS corrections using feature matches...")
        
        # Initialize with original GPS positions
        for _, row in self.df.iterrows():
            if pd.notna(row['utm_x']) and pd.notna(row['utm_y']):
                self.corrected_positions[row['filename']] = {
                    'x': row['utm_x'],
                    'y': row['utm_y'],
                    'corrected': False
                }
        
        gsd = self.calculate_gsd()
        corrections_applied = 0
        
        # Apply corrections based on feature matches
        for match_key, match_data in self.feature_matches.items():
            if match_data['num_matches_inliers'] < 50:  # Skip low-confidence matches
                continue
                
            img1_name, img2_name = match_key.split(' -> ')
            
            if img1_name in self.corrected_positions and img2_name in self.corrected_positions:
                # Get feature-based translation (convert pixels to meters)
                feature_dx = match_data['translation_x'] * gsd
                feature_dy = match_data['translation_y'] * gsd
                
                # If img1 position is already corrected, use it as reference
                if self.corrected_positions[img1_name]['corrected']:
                    ref_x = self.corrected_positions[img1_name]['x']
                    ref_y = self.corrected_positions[img1_name]['y']
                    
                    # Calculate corrected position for img2
                    new_x = ref_x + feature_dx
                    new_y = ref_y + feature_dy
                    
                    self.corrected_positions[img2_name]['x'] = new_x
                    self.corrected_positions[img2_name]['y'] = new_y
                    self.corrected_positions[img2_name]['corrected'] = True
                    corrections_applied += 1
                    
                # If neither is corrected, start with img1 as reference
                elif not self.corrected_positions[img2_name]['corrected']:
                    self.corrected_positions[img1_name]['corrected'] = True
                    
                    # Calculate corrected position for img2
                    ref_x = self.corrected_positions[img1_name]['x']
                    ref_y = self.corrected_positions[img1_name]['y']
                    new_x = ref_x + feature_dx
                    new_y = ref_y + feature_dy
                    
                    self.corrected_positions[img2_name]['x'] = new_x
                    self.corrected_positions[img2_name]['y'] = new_y
                    self.corrected_positions[img2_name]['corrected'] = True
                    corrections_applied += 1
        
        logger.info(f"Applied {corrections_applied} GPS corrections")
        return corrections_applied
    
    def create_corrected_mosaic(self, output_path, max_images=100, target_size=(8000, 6000)):
        """Create mosaic using GPS-corrected positions"""
        logger.info(f"Creating corrected mosaic with {max_images} images...")
        
        # Limit images for performance
        if len(self.df) > max_images:
            selected_df = self.df.head(max_images).copy()
        else:
            selected_df = self.df.copy()
        
        # Calculate mosaic bounds using corrected positions
        positions = []
        for _, row in selected_df.iterrows():
            if row['filename'] in self.corrected_positions:
                pos = self.corrected_positions[row['filename']]
                positions.append((pos['x'], pos['y']))
        
        if not positions:
            raise ValueError("No corrected positions available")
        
        x_coords = [pos[0] for pos in positions]
        y_coords = [pos[1] for pos in positions]
        
        x_min, x_max = min(x_coords), max(x_coords)
        y_min, y_max = min(y_coords), max(y_coords)
        
        # Calculate scale and mosaic dimensions
        gsd = self.calculate_gsd()
        mosaic_width = int((x_max - x_min) / gsd) + 4000  # Add padding
        mosaic_height = int((y_max - y_min) / gsd) + 3000
        
        # Limit mosaic size
        max_dimension = 12000
        if mosaic_width > max_dimension or mosaic_height > max_dimension:
            scale_factor = max_dimension / max(mosaic_width, mosaic_height)
            mosaic_width = int(mosaic_width * scale_factor)
            mosaic_height = int(mosaic_height * scale_factor)
            gsd = gsd / scale_factor
        
        logger.info(f"Mosaic dimensions: {mosaic_width}x{mosaic_height}, GSD: {gsd:.4f}m/px")
        
        # Create RGBA mosaic canvas
        mosaic = np.zeros((mosaic_height, mosaic_width, 4), dtype=np.float32)
        weight_map = np.zeros((mosaic_height, mosaic_width), dtype=np.float32)
        
        placed_count = 0
        for _, row in selected_df.iterrows():
            if row['filename'] not in self.corrected_positions:
                continue
                
            # Load image
            image_path = self.image_directory / row['filename']
            if not image_path.exists():
                continue
                
            try:
                img = cv2.imread(str(image_path))
                if img is None:
                    continue
                    
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                
                # Calculate position in mosaic
                pos = self.corrected_positions[row['filename']]
                mosaic_x = int((pos['x'] - x_min) / gsd)
                mosaic_y = int((y_max - pos['y']) / gsd)  # Flip Y axis
                
                # Place image in mosaic
                h, w = img.shape[:2]
                
                # Calculate bounds
                y1 = max(0, mosaic_y - h//2)
                y2 = min(mosaic_height, mosaic_y + h//2)
                x1 = max(0, mosaic_x - w//2)
                x2 = min(mosaic_width, mosaic_x + w//2)
                
                # Calculate image crop bounds
                img_y1 = max(0, h//2 - mosaic_y)
                img_y2 = img_y1 + (y2 - y1)
                img_x1 = max(0, w//2 - mosaic_x)
                img_x2 = img_x1 + (x2 - x1)
                
                if y2 > y1 and x2 > x1 and img_y2 > img_y1 and img_x2 > img_x1:
                    # Crop image to fit
                    img_crop = img[img_y1:img_y2, img_x1:img_x2]
                    
                    # Create weight mask (distance from center)
                    crop_h, crop_w = img_crop.shape[:2]
                    center_y, center_x = crop_h//2, crop_w//2
                    
                    y_indices, x_indices = np.ogrid[:crop_h, :crop_w]
                    distances = np.sqrt((y_indices - center_y)**2 + (x_indices - center_x)**2)
                    max_distance = np.sqrt(center_y**2 + center_x**2)
                    weights = 1.0 - (distances / max_distance) * 0.5  # Feather edges
                    
                    # Blend into mosaic
                    mosaic_region = mosaic[y1:y2, x1:x2]
                    weight_region = weight_map[y1:y2, x1:x2]
                    
                    # Weighted blending
                    total_weight = weight_region + weights
                    
                    for c in range(3):  # RGB channels
                        mosaic_region[:, :, c] = np.where(
                            total_weight > 0,
                            (mosaic_region[:, :, c] * weight_region + 
                             img_crop[:, :, c] * weights) / total_weight,
                            img_crop[:, :, c]
                        )
                    
                    # Set alpha channel
                    mosaic_region[:, :, 3] = np.where(
                        total_weight > 0, 255, 0
                    )
                    
                    # Update weight map
                    weight_map[y1:y2, x1:x2] = total_weight
                    placed_count += 1
                    
            except Exception as e:
                logger.warning(f"Failed to place {row['filename']}: {e}")
                continue
        
        logger.info(f"Successfully placed {placed_count} images in mosaic")
        
        # Convert to uint8 and save
        mosaic_uint8 = np.clip(mosaic, 0, 255).astype(np.uint8)
        mosaic_pil = Image.fromarray(mosaic_uint8, mode='RGBA')
        
        # Create output directory
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        mosaic_pil.save(output_path, format='PNG', optimize=True)
        logger.info(f"GPS-corrected mosaic saved: {output_path}")
        
        return str(output_path)
    
    def create_comparison_report(self, output_path="gps_correction_report.txt"):
        """Create report comparing original vs corrected positions"""
        logger.info("Creating GPS correction comparison report...")
        
        with open(output_path, 'w') as f:
            f.write("GPS CORRECTION ANALYSIS REPORT\n")
            f.write("=" * 50 + "\n\n")
            
            corrected_count = sum(1 for pos in self.corrected_positions.values() if pos['corrected'])
            total_count = len(self.corrected_positions)
            
            f.write(f"CORRECTION SUMMARY:\n")
            f.write(f"  Total images: {total_count}\n")
            f.write(f"  Corrected positions: {corrected_count}\n")
            f.write(f"  Correction rate: {corrected_count/total_count*100:.1f}%\n\n")
            
            # Calculate correction statistics
            corrections = []
            for filename, pos_data in self.corrected_positions.items():
                if pos_data['corrected']:
                    # Find original position
                    original_row = self.df[self.df['filename'] == filename]
                    if len(original_row) > 0:
                        orig_x = original_row.iloc[0]['utm_x']
                        orig_y = original_row.iloc[0]['utm_y']
                        
                        dx = pos_data['x'] - orig_x
                        dy = pos_data['y'] - orig_y
                        distance = math.sqrt(dx**2 + dy**2)
                        
                        corrections.append({
                            'filename': filename,
                            'dx': dx,
                            'dy': dy,
                            'distance': distance
                        })
            
            if corrections:
                distances = [c['distance'] for c in corrections]
                dx_values = [c['dx'] for c in corrections]
                dy_values = [c['dy'] for c in corrections]
                
                f.write(f"CORRECTION STATISTICS:\n")
                f.write(f"  Mean correction distance: {np.mean(distances):.2f} meters\n")
                f.write(f"  Max correction distance: {np.max(distances):.2f} meters\n")
                f.write(f"  Mean X correction: {np.mean(dx_values):.2f} meters\n")
                f.write(f"  Mean Y correction: {np.mean(dy_values):.2f} meters\n")
                f.write(f"  Standard deviation: {np.std(distances):.2f} meters\n\n")
                
                f.write("LARGEST CORRECTIONS:\n")
                corrections_sorted = sorted(corrections, key=lambda x: x['distance'], reverse=True)[:10]
                for i, corr in enumerate(corrections_sorted, 1):
                    f.write(f"  {i}. {corr['filename']}: {corr['distance']:.1f}m "
                           f"(dx={corr['dx']:.1f}m, dy={corr['dy']:.1f}m)\n")
        
        logger.info(f"GPS correction report saved: {output_path}")
        return output_path

def main():
    """Test GPS correction stitcher"""
    stitcher = GPSCorrectionStitcher(
        metadata_csv="image_metadata_with_xmp_corrected.csv",
        feature_matches_json="feature_matching/feature_matches.json",
        image_directory="assets"
    )
    
    try:
        stitcher.load_data()
        
        # Apply GPS corrections
        corrections_count = stitcher.apply_gps_corrections()
        
        if corrections_count > 0:
            # Create corrected mosaic
            mosaic_path = stitcher.create_corrected_mosaic(
                output_path="gps_corrected_mosaic/corrected_mosaic.png",
                max_images=50
            )
            
            # Create comparison report
            report_path = stitcher.create_comparison_report("gps_corrected_mosaic/correction_report.txt")
            
            print(f"✅ GPS correction stitching completed:")
            print(f"  Applied {corrections_count} corrections")
            print(f"  Mosaic: {mosaic_path}")
            print(f"  Report: {report_path}")
        else:
            print("❌ No GPS corrections could be applied")
            
    except Exception as e:
        print(f"Error in GPS correction stitching: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
