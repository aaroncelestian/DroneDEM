#!/usr/bin/env python3
"""
GPS-Feature Mosaic Stitcher
Combines GPS positioning with feature matching results for accurate image alignment
"""

import cv2
import numpy as np
import pandas as pd
import json
from pathlib import Path
import logging
from typing import List, Tuple, Optional, Dict, Any
from PIL import Image
import pyproj
from scipy.optimize import least_squares
import matplotlib.pyplot as plt

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class GPSFeatureMosaicStitcher:
    """
    Advanced mosaic stitcher that uses GPS positioning as initial estimates
    and refines alignment using feature matching results
    """
    
    def __init__(self, metadata_csv: str, image_directory: str, feature_matches_json: str, 
                 gsd_correction_factor: float = 1.0):
        """Initialize GPS-Feature mosaic stitcher"""
        self.metadata_csv = metadata_csv
        self.image_directory = Path(image_directory)
        self.feature_matches_json = feature_matches_json
        self.gsd_correction_factor = gsd_correction_factor
        
        self.df = None
        self.feature_matches = None
        self.gsd = None
        self.image_positions = {}  # Refined positions after feature matching
        self.image_transforms = {}  # Transformation matrices for each image
        
        # UTM projection for accurate distance calculations
        self.utm_proj = None
        
        # Drone survey parameters for spacing correction
        self.target_forward_overlap = 0.80  # 80% forward overlap
        self.target_side_overlap = 0.60     # 60% side overlap
        self.max_spacing_meters = 30.0      # Maximum realistic spacing
        
    def load_data(self) -> Tuple[pd.DataFrame, Dict]:
        """Load metadata and feature matching results"""
        logger.info("Loading metadata and feature matching results...")
        
        # Load metadata
        self.df = pd.read_csv(self.metadata_csv)
        
        # Filter for nadir images with valid GPS
        gps_data = self.df.dropna(subset=['latitude', 'longitude']).copy()
        
        if 'nadir_image' in gps_data.columns:
            gps_data = gps_data[gps_data['nadir_image'] == True].copy()
            logger.info(f"Filtered to {len(gps_data)} nadir images")
        elif 'gimbal_pitch_degree' in gps_data.columns:
            nadir_mask = (gps_data['gimbal_pitch_degree'].notna() & 
                         (gps_data['gimbal_pitch_degree'] >= -95) & 
                         (gps_data['gimbal_pitch_degree'] <= -85))
            gps_data = gps_data[nadir_mask].copy()
            logger.info(f"Filtered to {len(gps_data)} nadir images using gimbal pitch")
        
        self.df = gps_data.reset_index(drop=True)
        
        # Load feature matches
        with open(self.feature_matches_json, 'r') as f:
            self.feature_matches = json.load(f)
        
        logger.info(f"Loaded {len(self.feature_matches)} feature match pairs")
        
        # Calculate GSD
        self._calculate_gsd()
        
        # Setup UTM projection
        self._setup_utm_projection()
        
        return self.df, self.feature_matches
    
    def _calculate_gsd(self):
        """Calculate ground sample distance with correction factor"""
        if 'relative_altitude' in self.df.columns:
            avg_altitude = self.df['relative_altitude'].mean()
            logger.info(f"Using relative altitude from metadata: {avg_altitude:.1f}m AGL")
        elif 'altitude_msl' in self.df.columns:
            # Estimate AGL from MSL
            min_altitude = self.df['altitude_msl'].min()
            avg_altitude = self.df['altitude_msl'].mean() - min_altitude
            logger.info(f"Estimated AGL altitude: {avg_altitude:.1f}m (MSL - ground elevation)")
        else:
            avg_altitude = 80.0  # Default assumption
            logger.warning(f"No altitude data found, using default: {avg_altitude}m")
        
        # DJI Mini 4 Pro camera parameters (corrected)
        focal_length_mm = 6.72  # Actual focal length
        sensor_width_mm = 9.6   # Actual sensor width
        image_width_px = 4000   # Standard output resolution
        
        # Calculate base GSD
        base_gsd = (avg_altitude * sensor_width_mm) / (focal_length_mm * image_width_px)
        
        # Apply correction factor
        self.gsd = base_gsd * self.gsd_correction_factor
        
        logger.info(f"Calculated GSD: {base_gsd:.4f} m/pixel")
        if self.gsd_correction_factor != 1.0:
            logger.info(f"Applied GSD correction factor: {self.gsd_correction_factor:.3f}")
            logger.info(f"Corrected GSD: {self.gsd:.4f} m/pixel")
    
    def _setup_utm_projection(self):
        """Setup UTM projection for accurate coordinate conversion"""
        # Use first GPS coordinate to determine UTM zone
        first_lat = self.df.iloc[0]['latitude']
        first_lon = self.df.iloc[0]['longitude']
        
        # Determine UTM zone
        utm_zone = int((first_lon + 180) / 6) + 1
        hemisphere = 'north' if first_lat >= 0 else 'south'
        
        # Create UTM projection
        self.utm_proj = pyproj.Proj(proj='utm', zone=utm_zone, datum='WGS84', 
                                   south=(hemisphere == 'south'))
        
        logger.info(f"Using UTM Zone {utm_zone}{hemisphere[0].upper()} for coordinate conversion")
    
    def convert_gps_to_utm(self, lat: float, lon: float) -> Tuple[float, float]:
        """Convert GPS coordinates to UTM"""
        return self.utm_proj(lon, lat)
    
    def calculate_initial_positions(self) -> Dict[str, Tuple[float, float]]:
        """Calculate initial image positions from GPS coordinates"""
        positions = {}
        
        for _, row in self.df.iterrows():
            filename = row['filename']
            lat, lon = row['latitude'], row['longitude']
            
            # Convert to UTM coordinates
            utm_x, utm_y = self.convert_gps_to_utm(lat, lon)
            positions[filename] = (utm_x, utm_y)
        
        logger.info(f"Calculated initial GPS positions for {len(positions)} images")
        return positions
    
    def refine_positions_with_features(self, initial_positions: Dict[str, Tuple[float, float]]) -> Dict[str, Tuple[float, float]]:
        """Refine GPS positions using feature matching results"""
        logger.info("Refining positions using feature matching results...")
        
        refined_positions = initial_positions.copy()
        processed_pairs = set()
        
        # Create filename mapping (handle .DNG extensions)
        filename_map = {}
        for filename in refined_positions.keys():
            base_name = filename.replace('.DNG', '')
            filename_map[base_name] = filename
        
        # Process each feature match pair
        for match_key, match_data in self.feature_matches.items():
            if len(match_data.get('matches', [])) < 10:  # Skip pairs with few matches
                continue
            
            img1_name = match_data['image1']
            img2_name = match_data['image2']
            
            # Map to actual filenames
            img1_actual = filename_map.get(img1_name, img1_name)
            img2_actual = filename_map.get(img2_name, img2_name)
            
            # Skip if images not in metadata
            if img1_actual not in refined_positions or img2_actual not in refined_positions:
                continue
            
            # Skip if already processed this pair
            pair_key = tuple(sorted([img1_name, img2_name]))
            if pair_key in processed_pairs:
                continue
            processed_pairs.add(pair_key)
            
            # Calculate feature-based offset
            feature_offset = self._calculate_feature_offset(match_data)
            if feature_offset is None:
                continue
            
            # Get GPS-based offset using actual filenames
            pos1 = refined_positions[img1_actual]
            pos2 = refined_positions[img2_actual]
            gps_offset = (pos2[0] - pos1[0], pos2[1] - pos1[1])
            
            # Calculate discrepancy between GPS and feature-based offsets
            offset_diff = (
                feature_offset[0] - gps_offset[0],
                feature_offset[1] - gps_offset[1]
            )
            
            # Apply half the correction to each image (distribute error)
            correction1 = (-offset_diff[0] * 0.5, -offset_diff[1] * 0.5)
            correction2 = (offset_diff[0] * 0.5, offset_diff[1] * 0.5)
            
            # Update positions
            refined_positions[img1_actual] = (
                pos1[0] + correction1[0],
                pos1[1] + correction1[1]
            )
            refined_positions[img2_actual] = (
                pos2[0] + correction2[0],
                pos2[1] + correction2[1]
            )
            
            logger.debug(f"Refined positions for {img1_name} and {img2_name}")
        
        logger.info(f"Refined positions using {len(processed_pairs)} feature match pairs")
        return refined_positions
    
    def _calculate_feature_offset(self, match_data: Dict) -> Optional[Tuple[float, float]]:
        """Calculate corrected offset between images based on feature matches"""
        matches = match_data.get('matches', [])
        if len(matches) < 10:
            return None
        
        # Extract point correspondences
        pts1 = np.array([[m['pt1'][0], m['pt1'][1]] for m in matches])
        pts2 = np.array([[m['pt2'][0], m['pt2'][1]] for m in matches])
        
        # Calculate median offset in pixels
        pixel_offsets = pts2 - pts1
        median_offset_px = np.median(pixel_offsets, axis=0)
        
        # Convert pixel offset to meters using GSD
        raw_offset_meters = median_offset_px * self.gsd
        
        # Apply spacing correction based on drone survey parameters
        corrected_offset = self._apply_spacing_correction(raw_offset_meters)
        
        # Log the correction for debugging
        raw_magnitude = np.sqrt(raw_offset_meters[0]**2 + raw_offset_meters[1]**2)
        corrected_magnitude = np.sqrt(corrected_offset[0]**2 + corrected_offset[1]**2)
        logger.info(f"Offset correction: {raw_magnitude:.1f}m -> {corrected_magnitude:.1f}m")
        
        return corrected_offset
    
    def _apply_spacing_correction(self, raw_offset: np.ndarray) -> Tuple[float, float]:
        """Apply spacing correction to ensure realistic drone survey overlaps"""
        tx, ty = raw_offset
        
        # Calculate expected spacing for proper overlaps
        # Assuming 4000x3000 pixel images
        img_width_m = 4000 * self.gsd
        img_height_m = 3000 * self.gsd
        
        expected_forward_spacing = img_height_m * (1 - self.target_forward_overlap)
        expected_side_spacing = img_width_m * (1 - self.target_side_overlap)
        
        # Determine primary movement direction
        if abs(ty) > abs(tx):
            # Forward movement - constrain Y translation
            corrected_ty = expected_forward_spacing if ty > 0 else -expected_forward_spacing
            corrected_tx = tx * 0.3  # Keep minor side adjustments
        else:
            # Side movement - constrain X translation
            corrected_tx = expected_side_spacing if tx > 0 else -expected_side_spacing
            corrected_ty = ty * 0.3  # Keep minor forward adjustments
        
        # Ensure spacing doesn't exceed maximum realistic distance
        spacing_magnitude = np.sqrt(corrected_tx**2 + corrected_ty**2)
        if spacing_magnitude > self.max_spacing_meters:
            scale_factor = self.max_spacing_meters / spacing_magnitude
            corrected_tx *= scale_factor
            corrected_ty *= scale_factor
        
        return (corrected_tx, corrected_ty)
    
    def create_mosaic(self, output_path: str, max_images: int = None, 
                     target_size: Tuple[int, int] = (8000, 6000)) -> str:
        """Create refined mosaic using GPS + feature matching with transparent background"""
        logger.info("Creating GPS-Feature refined mosaic with transparent background...")
        
        # Load data
        self.load_data()
        
        # Limit images if specified
        if max_images and len(self.df) > max_images:
            self.df = self.df.head(max_images).copy()
            logger.info(f"Limited to {max_images} images")
        
        # Calculate initial GPS positions
        initial_positions = self.calculate_initial_positions()
        
        # Refine positions using feature matches
        refined_positions = self.refine_positions_with_features(initial_positions)
        
        # Create mosaic canvas with RGBA (includes alpha channel for transparency)
        mosaic_width, mosaic_height = target_size
        mosaic = np.zeros((mosaic_height, mosaic_width, 4), dtype=np.float32)  # RGBA
        weight_map = np.zeros((mosaic_height, mosaic_width), dtype=np.float32)
        
        # Calculate mosaic bounds from refined positions
        all_positions = list(refined_positions.values())
        min_x = min(pos[0] for pos in all_positions)
        max_x = max(pos[0] for pos in all_positions)
        min_y = min(pos[1] for pos in all_positions)
        max_y = max(pos[1] for pos in all_positions)
        
        # Calculate scale factors to fit in target canvas
        survey_width = max_x - min_x
        survey_height = max_y - min_y
        
        # Add padding
        padding_factor = 1.2
        survey_width *= padding_factor
        survey_height *= padding_factor
        
        scale_x = mosaic_width / survey_width
        scale_y = mosaic_height / survey_height
        scale = min(scale_x, scale_y)  # Use same scale for both dimensions
        
        logger.info(f"Survey area: {survey_width:.1f}m x {survey_height:.1f}m")
        logger.info(f"Canvas scale: {scale:.6f} pixels/meter")
        
        # Process each image
        successful_placements = 0
        for _, row in self.df.iterrows():
            filename = row['filename']
            
            if filename not in refined_positions:
                continue
            
            # Load and rotate image for proper alignment
            img = self._load_image(filename)
            if img is None:
                continue
            
            # Apply rotation based on flight heading + gimbal yaw
            img = self._rotate_image_for_alignment(img, filename)
            
            # Get refined position
            utm_x, utm_y = refined_positions[filename]
            
            # Convert to canvas coordinates
            canvas_x = int((utm_x - min_x + survey_width * 0.1) * scale)
            canvas_y = int((max_y - utm_y + survey_height * 0.1) * scale)  # Flip Y axis
            
            # Place image in mosaic
            if self._place_image_in_mosaic(img, canvas_x, canvas_y, mosaic, weight_map):
                successful_placements += 1
        
        # Normalize mosaic and set alpha channel
        valid_mask = weight_map > 0
        mosaic[valid_mask, :3] = mosaic[valid_mask, :3] / weight_map[valid_mask, np.newaxis]
        mosaic[valid_mask, 3] = 255  # Set alpha to fully opaque where there are images
        # Areas without images remain transparent (alpha = 0)
        
        # Convert to uint8 and save
        mosaic = np.clip(mosaic, 0, 255).astype(np.uint8)
        
        # Save mosaic with transparency
        output_path = Path(output_path)
        mosaic_pil = Image.fromarray(mosaic, mode='RGBA')
        mosaic_pil.save(output_path, format='PNG', optimize=True)
        
        logger.info(f"GPS-Feature mosaic completed: {successful_placements}/{len(self.df)} images placed")
        logger.info(f"Mosaic saved: {output_path}")
        
        return str(output_path)
    
    def _load_image(self, filename: str, target_width: int = 1200) -> Optional[np.ndarray]:
        """Load and resize image for mosaic processing"""
        image_path = self.image_directory / filename
        
        if not image_path.exists():
            # Try with .DNG extension
            image_path = self.image_directory / f"{filename}.DNG"
            if not image_path.exists():
                logger.warning(f"Image not found: {filename}")
                return None
        
        try:
            with Image.open(image_path) as img:
                if img.mode != 'RGB':
                    img = img.convert('RGB')
                
                # Resize for performance while maintaining quality
                width, height = img.size
                if width > target_width:
                    new_height = int(height * target_width / width)
                    img = img.resize((target_width, new_height), Image.Resampling.LANCZOS)
                
                return np.array(img)
        
        except Exception as e:
            logger.warning(f"Failed to load {filename}: {e}")
            return None
    
    def _rotate_image_for_alignment(self, img: np.ndarray, filename: str) -> np.ndarray:
        """Rotate image based on flight heading and gimbal yaw for proper alignment"""
        # Find image metadata
        img_row = self.df[self.df['filename'] == filename]
        if img_row.empty:
            return img
        
        row = img_row.iloc[0]
        
        # Calculate effective heading (flight + gimbal)
        flight_heading = row.get('flight_heading', 0)
        gimbal_yaw = row.get('gimbal_yaw_degree', 0)
        
        # Effective orientation = flight heading + gimbal yaw
        effective_heading = (flight_heading + gimbal_yaw) % 360
        
        # Rotate to align with north (0°)
        rotation_angle = -effective_heading
        
        # Normalize angle to [-180, 180]
        while rotation_angle > 180:
            rotation_angle -= 360
        while rotation_angle < -180:
            rotation_angle += 360
        
        if abs(rotation_angle) < 1.0:  # Skip minimal rotations
            return img
        
        # Apply rotation
        h, w = img.shape[:2]
        center = (w // 2, h // 2)
        
        # Create rotation matrix
        rotation_matrix = cv2.getRotationMatrix2D(center, rotation_angle, 1.0)
        
        # Calculate new image size to contain rotated image
        cos_angle = abs(rotation_matrix[0, 0])
        sin_angle = abs(rotation_matrix[0, 1])
        new_w = int(h * sin_angle + w * cos_angle)
        new_h = int(h * cos_angle + w * sin_angle)
        
        # Adjust rotation matrix for new center
        rotation_matrix[0, 2] += (new_w - w) / 2
        rotation_matrix[1, 2] += (new_h - h) / 2
        
        # Apply rotation with high-quality interpolation
        rotated = cv2.warpAffine(img, rotation_matrix, (new_w, new_h), 
                                flags=cv2.INTER_CUBIC, 
                                borderMode=cv2.BORDER_CONSTANT, 
                                borderValue=(0, 0, 0))
        
        logger.debug(f"Rotated {filename} by {rotation_angle:.1f}° (heading: {effective_heading:.1f}°)")
        return rotated
    
    def _place_image_in_mosaic(self, img: np.ndarray, center_x: int, center_y: int,
                              mosaic: np.ndarray, weight_map: np.ndarray) -> bool:
        """Place image in mosaic with weighted blending"""
        img_h, img_w = img.shape[:2]
        mosaic_h, mosaic_w = mosaic.shape[:2]
        
        # Calculate placement bounds
        start_x = center_x - img_w // 2
        start_y = center_y - img_h // 2
        end_x = start_x + img_w
        end_y = start_y + img_h
        
        # Check bounds
        if (end_x <= 0 or start_x >= mosaic_w or 
            end_y <= 0 or start_y >= mosaic_h):
            return False
        
        # Calculate overlap regions
        mosaic_start_x = max(0, start_x)
        mosaic_start_y = max(0, start_y)
        mosaic_end_x = min(mosaic_w, end_x)
        mosaic_end_y = min(mosaic_h, end_y)
        
        img_start_x = mosaic_start_x - start_x
        img_start_y = mosaic_start_y - start_y
        img_end_x = img_start_x + (mosaic_end_x - mosaic_start_x)
        img_end_y = img_start_y + (mosaic_end_y - mosaic_start_y)
        
        # Extract regions
        img_region = img[img_start_y:img_end_y, img_start_x:img_end_x].astype(np.float32)
        
        if img_region.size == 0:
            return False
        
        # Create distance-based weights
        region_h, region_w = img_region.shape[:2]
        center_region_x = region_w // 2
        center_region_y = region_h // 2
        
        y_coords, x_coords = np.ogrid[:region_h, :region_w]
        distances = np.sqrt((x_coords - center_region_x)**2 + (y_coords - center_region_y)**2)
        max_distance = max(region_w, region_h) / 2
        
        # Gaussian weight falloff
        weights = np.exp(-distances / (max_distance * 0.5))
        
        # Apply weighted blending for RGBA
        mosaic_region = mosaic[mosaic_start_y:mosaic_end_y, mosaic_start_x:mosaic_end_x]
        weight_region = weight_map[mosaic_start_y:mosaic_end_y, mosaic_start_x:mosaic_end_x]
        
        # Convert RGB image to RGBA for blending
        img_rgba = np.zeros((region_h, region_w, 4), dtype=np.float32)
        img_rgba[:, :, :3] = img_region  # Copy RGB channels
        img_rgba[:, :, 3] = 255  # Set alpha to fully opaque
        
        # Update mosaic with RGBA
        mosaic[mosaic_start_y:mosaic_end_y, mosaic_start_x:mosaic_end_x] += img_rgba * weights[:, :, np.newaxis]
        weight_map[mosaic_start_y:mosaic_end_y, mosaic_start_x:mosaic_end_x] += weights
        
        return True


def main():
    """Test the GPS-Feature mosaic stitcher"""
    stitcher = GPSFeatureMosaicStitcher(
        metadata_csv="image_metadata_with_xmp_corrected.csv",
        image_directory="/Users/aaroncelestian/Library/CloudStorage/Dropbox/Python/DroneDEM/assets",
        feature_matches_json="feature_matching/feature_matches.json",
        gsd_correction_factor=1.104  # From bucket calibration
    )
    
    try:
        output_path = stitcher.create_mosaic(
            output_path="gps_feature_refined_mosaic.png",
            max_images=100,
            target_size=(8000, 6000)
        )
        print(f"GPS-Feature refined mosaic saved: {output_path}")
        
    except Exception as e:
        print(f"Error creating mosaic: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
