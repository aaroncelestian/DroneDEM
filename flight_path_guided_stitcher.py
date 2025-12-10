#!/usr/bin/env python3
"""
Flight Path Guided Image Stitcher
Uses flight path analysis to improve image stitching accuracy and efficiency
"""

import cv2
import numpy as np
import pandas as pd
import json
from pathlib import Path
import logging
from PIL import Image
from typing import List, Tuple, Optional, Dict, Set
from datetime import datetime, timedelta
import matplotlib.pyplot as plt

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)

class FlightPathGuidedStitcher:
    """
    Advanced stitcher that uses flight path analysis to guide image positioning
    and optimize feature matching for drone survey data
    """
    
    def __init__(self, metadata_csv: str, image_directory: str, feature_matches_json: str):
        self.metadata_csv = metadata_csv
        self.image_directory = Path(image_directory)
        self.feature_matches_json = feature_matches_json
        
        self.df = None
        self.feature_matches = None
        self.flight_sequences = []
        self.gsd = 0.029  # Default GSD
        
        # Flight analysis parameters
        self.temporal_window = 5  # Consider ±5 images for matching
        self.max_time_gap = 10.0  # Max seconds between consecutive images
        
    def load_data(self):
        """Load and analyze flight path data"""
        logger.info("Loading flight path data...")
        
        # Load metadata
        self.df = pd.read_csv(self.metadata_csv)
        
        # Filter for nadir images with GPS
        gps_data = self.df.dropna(subset=['latitude', 'longitude']).copy()
        
        if 'gimbal_pitch_degree' in gps_data.columns:
            nadir_mask = (gps_data['gimbal_pitch_degree'].notna() & 
                         (gps_data['gimbal_pitch_degree'] >= -95) & 
                         (gps_data['gimbal_pitch_degree'] <= -85))
            gps_data = gps_data[nadir_mask].copy()
        
        # Sort by timestamp for flight path analysis
        if 'timestamp' in gps_data.columns:
            gps_data = gps_data.sort_values('timestamp').reset_index(drop=True)
        
        self.df = gps_data
        
        # Load feature matches
        with open(self.feature_matches_json, 'r') as f:
            self.feature_matches = json.load(f)
        
        logger.info(f"Loaded {len(self.df)} nadir images and {len(self.feature_matches)} feature matches")
    
    def analyze_flight_sequences(self):
        """Analyze flight path to identify sequential image chains"""
        logger.info("Analyzing flight sequences...")
        
        if 'timestamp' not in self.df.columns:
            logger.warning("No timestamp data - using filename order")
            # Create simple sequence from filename order
            self.flight_sequences = [list(range(len(self.df)))]
            return
        
        # Parse timestamps
        self.df['parsed_timestamp'] = pd.to_datetime(self.df['timestamp'])
        
        # Calculate time differences
        self.df['time_diff'] = self.df['parsed_timestamp'].diff().dt.total_seconds()
        
        # Identify sequence breaks (gaps > max_time_gap)
        breaks = self.df['time_diff'].fillna(0) > self.max_time_gap
        sequence_ids = breaks.cumsum()
        
        # Group into sequences
        sequences = []
        for seq_id in sequence_ids.unique():
            seq_indices = self.df[sequence_ids == seq_id].index.tolist()
            if len(seq_indices) >= 3:  # Minimum sequence length
                sequences.append(seq_indices)
        
        self.flight_sequences = sequences
        
        logger.info(f"Identified {len(sequences)} flight sequences:")
        for i, seq in enumerate(sequences):
            duration = (self.df.loc[seq[-1], 'parsed_timestamp'] - 
                       self.df.loc[seq[0], 'parsed_timestamp']).total_seconds()
            logger.info(f"  Sequence {i+1}: {len(seq)} images, {duration:.1f}s duration")
    
    def calculate_flight_vectors(self):
        """Calculate movement vectors and expected overlaps from flight path"""
        logger.info("Calculating flight movement vectors...")
        
        # Add movement vectors
        self.df['dx'] = self.df['longitude'].diff()
        self.df['dy'] = self.df['latitude'].diff()
        
        # Calculate movement magnitude and direction
        self.df['movement_distance'] = np.sqrt(self.df['dx']**2 + self.df['dy']**2)
        self.df['movement_angle'] = np.arctan2(self.df['dy'], self.df['dx']) * 180 / np.pi
        
        # Calculate expected overlap based on movement
        # Assuming 4000x3000 pixel images
        img_width_m = 4000 * self.gsd
        img_height_m = 3000 * self.gsd
        
        # Convert lat/lon movement to approximate meters (rough estimate)
        lat_to_m = 111000  # meters per degree latitude
        lon_to_m = 111000 * np.cos(np.radians(self.df['latitude'].mean()))
        
        self.df['movement_m'] = np.sqrt(
            (self.df['dx'] * lon_to_m)**2 + 
            (self.df['dy'] * lat_to_m)**2
        )
        
        # Calculate expected overlap percentage
        self.df['expected_forward_overlap'] = 1.0 - (self.df['movement_m'] / img_height_m)
        self.df['expected_forward_overlap'] = self.df['expected_forward_overlap'].clip(0, 0.95)
        
        logger.info(f"Average movement: {self.df['movement_m'].mean():.1f}m")
        logger.info(f"Average expected overlap: {self.df['expected_forward_overlap'].mean():.1%}")
    
    def get_temporal_neighbors(self, image_index: int) -> List[int]:
        """Get temporally adjacent images for feature matching"""
        neighbors = []
        
        # Find which sequence this image belongs to
        current_sequence = None
        seq_position = None
        
        for seq in self.flight_sequences:
            if image_index in seq:
                current_sequence = seq
                seq_position = seq.index(image_index)
                break
        
        if current_sequence is None:
            return neighbors
        
        # Get neighbors within temporal window
        start_pos = max(0, seq_position - self.temporal_window)
        end_pos = min(len(current_sequence), seq_position + self.temporal_window + 1)
        
        for pos in range(start_pos, end_pos):
            neighbor_idx = current_sequence[pos]
            if neighbor_idx != image_index:
                neighbors.append(neighbor_idx)
        
        return neighbors
    
    def find_sequential_matches(self, max_images: int = 50) -> List[Tuple[str, str, List, Dict]]:
        """Find feature matches using flight path guidance"""
        logger.info("Finding sequential matches using flight path guidance...")
        
        # Limit to first N images
        if len(self.df) > max_images:
            self.df = self.df.head(max_images).copy()
        
        self.analyze_flight_sequences()
        self.calculate_flight_vectors()
        
        sequential_pairs = []
        
        for i, row in self.df.iterrows():
            img1_name = row['filename']
            
            # Get temporal neighbors
            neighbors = self.get_temporal_neighbors(i)
            
            for neighbor_idx in neighbors:
                if neighbor_idx >= len(self.df):
                    continue
                    
                img2_name = self.df.iloc[neighbor_idx]['filename']
                
                # Find feature match
                match_key = self._find_match_key(img1_name, img2_name)
                if match_key:
                    matches = self.feature_matches[match_key]['matches']
                    if len(matches) >= 20:
                        
                        # Calculate flight-based translation expectation
                        flight_info = self._calculate_flight_translation(i, neighbor_idx)
                        
                        sequential_pairs.append((img1_name, img2_name, matches, flight_info))
                        
                        logger.debug(f"Found {len(matches)} matches: {img1_name} -> {img2_name}")
        
        logger.info(f"Found {len(sequential_pairs)} flight-guided sequential pairs")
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
    
    def _calculate_flight_translation(self, idx1: int, idx2: int) -> Dict:
        """Calculate expected translation based on flight path"""
        if idx1 >= len(self.df) or idx2 >= len(self.df):
            return {}
        
        row1 = self.df.iloc[idx1]
        row2 = self.df.iloc[idx2]
        
        # Calculate GPS-based movement
        dx_deg = row2['longitude'] - row1['longitude']
        dy_deg = row2['latitude'] - row1['latitude']
        
        # Convert to approximate meters
        lat_to_m = 111000
        lon_to_m = 111000 * np.cos(np.radians(row1['latitude']))
        
        dx_m = dx_deg * lon_to_m
        dy_m = dy_deg * lat_to_m
        
        # Convert to pixels
        dx_px = dx_m / self.gsd
        dy_px = dy_m / self.gsd
        
        # Get time difference
        time_diff = 0
        if 'parsed_timestamp' in self.df.columns:
            time_diff = (row2['parsed_timestamp'] - row1['parsed_timestamp']).total_seconds()
        
        return {
            'expected_dx_px': dx_px,
            'expected_dy_px': dy_px,
            'expected_dx_m': dx_m,
            'expected_dy_m': dy_m,
            'time_diff': time_diff,
            'expected_overlap': row2.get('expected_forward_overlap', 0.8)
        }
    
    def create_flight_guided_mosaic(self, output_path: str, max_images: int = 30) -> str:
        """Create mosaic using flight path guidance"""
        logger.info(f"Creating flight path guided mosaic with up to {max_images} images...")
        
        self.load_data()
        
        # Find sequential matches using flight guidance
        sequential_pairs = self.find_sequential_matches(max_images)
        
        if not sequential_pairs:
            raise ValueError("No sequential pairs found")
        
        # Create canvas
        canvas_width, canvas_height = 8000, 6000
        mosaic = np.zeros((canvas_height, canvas_width, 3), dtype=np.float32)
        weight_map = np.zeros((canvas_height, canvas_width), dtype=np.float32)
        
        # Place first image
        first_img_name = sequential_pairs[0][0]
        first_img = self._load_image(first_img_name)
        
        if first_img is None:
            raise ValueError(f"Could not load first image: {first_img_name}")
        
        img_h, img_w = first_img.shape[:2]
        current_x = (canvas_width - img_w) // 2
        current_y = (canvas_height - img_h) // 2
        
        # Place first image
        self._place_image_with_blending(mosaic, weight_map, first_img, current_x, current_y)
        logger.info(f"Placed first image: {first_img_name} at ({current_x}, {current_y})")
        
        placed_images = {first_img_name: (current_x, current_y)}
        
        # Process pairs using flight path guidance
        for img1_name, img2_name, matches, flight_info in sequential_pairs:
            
            # Skip if img2 already placed
            if img2_name in placed_images:
                continue
            
            # Skip if img1 not placed yet
            if img1_name not in placed_images:
                continue
            
            # Load second image
            img2 = self._load_image(img2_name)
            if img2 is None:
                continue
            
            # Use flight-guided translation with proper spacing constraints
            expected_dx = flight_info.get('expected_dx_px', 0)
            expected_dy = flight_info.get('expected_dy_px', 0)
            expected_overlap = flight_info.get('expected_overlap', 0.8)
            
            # Apply minimum spacing to prevent over-compression
            min_spacing_px = img_h * 0.2  # 20% of image height minimum
            max_spacing_px = img_h * 0.5  # 50% of image height maximum (for 50% overlap)
            
            translation_magnitude = np.sqrt(expected_dx**2 + expected_dy**2)
            
            if translation_magnitude < min_spacing_px:
                # Scale up if too small
                scale_factor = min_spacing_px / translation_magnitude if translation_magnitude > 0 else 1
                expected_dx *= scale_factor
                expected_dy *= scale_factor
            elif translation_magnitude > max_spacing_px:
                # Scale down if too large
                scale_factor = max_spacing_px / translation_magnitude
                expected_dx *= scale_factor
                expected_dy *= scale_factor
            
            # Calculate placement position
            img1_pos = placed_images[img1_name]
            next_x = img1_pos[0] + int(expected_dx)
            next_y = img1_pos[1] + int(expected_dy)
            
            # Ensure within bounds
            next_x = max(0, min(next_x, canvas_width - img_w))
            next_y = max(0, min(next_y, canvas_height - img_h))
            
            # Place image
            if self._place_image_with_blending(mosaic, weight_map, img2, next_x, next_y):
                placed_images[img2_name] = (next_x, next_y)
                spacing_m = np.sqrt(expected_dx**2 + expected_dy**2) * self.gsd
                logger.info(f"Placed image: {img2_name} at ({next_x}, {next_y}) "
                          f"[spacing: {spacing_m:.1f}m, overlap: {expected_overlap:.1%}]")
        
        # Normalize and save
        valid_mask = weight_map > 0
        mosaic[valid_mask] = mosaic[valid_mask] / weight_map[valid_mask, np.newaxis]
        
        # Crop to content
        if np.any(valid_mask):
            rows, cols = np.where(valid_mask)
            min_row, max_row = rows.min(), rows.max()
            min_col, max_col = cols.min(), cols.max()
            
            padding = 50
            min_row = max(0, min_row - padding)
            max_row = min(canvas_height, max_row + padding)
            min_col = max(0, min_col - padding)
            max_col = min(canvas_width, max_col + padding)
            
            mosaic = mosaic[min_row:max_row, min_col:max_col]
        
        # Save
        mosaic = np.clip(mosaic, 0, 255).astype(np.uint8)
        mosaic_pil = Image.fromarray(mosaic)
        mosaic_pil.save(output_path, format='PNG', optimize=True)
        
        logger.info(f"Flight path guided mosaic completed: {len(placed_images)} images placed")
        logger.info(f"Mosaic saved: {output_path}")
        
        return output_path
    
    def _load_image(self, filename: str, target_size: int = 1000) -> Optional[np.ndarray]:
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
    
    def _place_image_with_blending(self, mosaic: np.ndarray, weight_map: np.ndarray, 
                                  img: np.ndarray, x: int, y: int) -> bool:
        """Place image with distance-based blending"""
        img_h, img_w = img.shape[:2]
        mosaic_h, mosaic_w = mosaic.shape[:2]
        
        # Calculate placement bounds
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
        
        # Create distance-based weights
        region_h, region_w = img_region.shape[:2]
        center_x, center_y = region_w // 2, region_h // 2
        
        y_coords, x_coords = np.ogrid[:region_h, :region_w]
        distances = np.sqrt((x_coords - center_x)**2 + (y_coords - center_y)**2)
        max_distance = min(region_w, region_h) // 2
        
        weights = np.exp(-distances / (max_distance * 0.5))
        
        # Apply blending
        img_region_f = img_region.astype(np.float32)
        mosaic[start_y:end_y, start_x:end_x] += img_region_f * weights[:, :, np.newaxis]
        weight_map[start_y:end_y, start_x:end_x] += weights
        
        return True


def main():
    """Test the flight path guided stitcher"""
    base_dir = Path("/Users/aaroncelestian/Library/CloudStorage/Dropbox/Python/DroneDEM")
    
    stitcher = FlightPathGuidedStitcher(
        metadata_csv=str(base_dir / "image_metadata_with_xmp_corrected.csv"),
        image_directory="/Users/aaroncelestian/Library/CloudStorage/Dropbox/Data/Drone/DJI_002",
        feature_matches_json=str(base_dir / "feature_matching/feature_matches.json")
    )
    
    try:
        output_path = stitcher.create_flight_guided_mosaic(
            output_path="flight_guided_mosaic.png",
            max_images=20
        )
        print(f"✅ Flight path guided mosaic saved: {output_path}")
        
    except Exception as e:
        print(f"❌ Failed: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
