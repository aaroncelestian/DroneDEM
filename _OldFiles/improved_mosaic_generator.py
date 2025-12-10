#!/usr/bin/env python3
"""
Improved GPS-Based Mosaic Generator with Better Overlap Detection and Gap Filling
Addresses stitching issues by improving overlap detection and blending algorithms
"""

import cv2
import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
from PIL import Image
from typing import List, Tuple, Optional, Dict
import logging
from scipy.spatial import cKDTree
from scipy.ndimage import binary_dilation, distance_transform_edt
import gc
import math

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ImprovedMosaicGenerator:
    """
    Improved GPS-based mosaic generator with better overlap detection and gap filling
    """
    
    def __init__(self, metadata_csv: str, image_directory: str, max_images: int = None):
        """
        Initialize improved mosaic generator
        
        Parameters:
        -----------
        metadata_csv : str
            Path to CSV file containing image metadata with GPS coordinates
        image_directory : str
            Directory containing the drone images
        max_images : int, optional
            Maximum number of images to use for mosaic (None for all)
        """
        self.metadata_csv = metadata_csv
        self.image_directory = Path(image_directory)
        self.max_images = max_images
        self.df = None
        self.mosaic_bounds = None
        self.ground_sample_distance = None  # Will be calculated from altitude and camera parameters
        self.image_footprint_size = 80  # Estimated image footprint size in meters
        
    def load_metadata(self) -> pd.DataFrame:
        """Load and filter metadata for nadir images with GPS coordinates"""
        logger.info("Loading metadata...")
        self.df = pd.read_csv(self.metadata_csv)
        
        # Filter for images with valid GPS coordinates
        gps_data = self.df.dropna(subset=['latitude', 'longitude']).copy()
        
        if gps_data.empty:
            raise ValueError("No valid GPS coordinates found in metadata!")
        
        # Use nadir_image column if available (from gimbal pitch filtering)
        if 'nadir_image' in gps_data.columns:
            nadir_count_before = len(gps_data)
            gps_data = gps_data[gps_data['nadir_image'] == True].copy()
            logger.info(f"Filtered to {len(gps_data)} nadir images (from {nadir_count_before} total)")
        elif 'gimbal_pitch_degree' in gps_data.columns:
            # Use gimbal_pitch_degree column for filtering
            has_gimbal_data = gps_data['gimbal_pitch_degree'].notna().any()
            if has_gimbal_data:
                nadir_count_before = len(gps_data)
                nadir_mask = (gps_data['gimbal_pitch_degree'].notna() & 
                             (gps_data['gimbal_pitch_degree'] >= -95) & 
                             (gps_data['gimbal_pitch_degree'] <= -85))
                gps_data = gps_data[nadir_mask].copy()
                logger.info(f"Filtered to {len(gps_data)} nadir images using gimbal pitch (from {nadir_count_before} total)")
        
        if gps_data.empty:
            raise ValueError("No nadir images found after filtering!")
        
        # Limit number of images if specified
        if self.max_images and len(gps_data) > self.max_images:
            # Sample evenly across the dataset
            indices = np.linspace(0, len(gps_data)-1, self.max_images, dtype=int)
            gps_data = gps_data.iloc[indices].copy()
            logger.info(f"Sampled {self.max_images} images for mosaic generation")
        
        self.df = gps_data.reset_index(drop=True)
        return self.df
    
    def calculate_mosaic_bounds(self) -> Dict[str, float]:
        """Calculate the geographic bounds of the mosaic with proper padding"""
        if self.df is None:
            self.load_metadata()
        
        bounds = {
            'min_lat': self.df['latitude'].min(),
            'max_lat': self.df['latitude'].max(),
            'min_lon': self.df['longitude'].min(),
            'max_lon': self.df['longitude'].max()
        }
        
        # Calculate padding based on image footprint size
        # Convert footprint size to degrees (approximate)
        lat_deg_per_m = 1.0 / 111000  # Approximately 111km per degree
        lon_deg_per_m = 1.0 / (111000 * math.cos(math.radians(bounds['min_lat'])))
        
        padding_lat = self.image_footprint_size * lat_deg_per_m
        padding_lon = self.image_footprint_size * lon_deg_per_m
        
        bounds['min_lat'] -= padding_lat
        bounds['max_lat'] += padding_lat
        bounds['min_lon'] -= padding_lon
        bounds['max_lon'] += padding_lon
        
        self.mosaic_bounds = bounds
        return bounds
    
    def gps_to_pixel_coords(self, lat: float, lon: float, 
                           mosaic_width: int, mosaic_height: int) -> Tuple[int, int]:
        """Convert GPS coordinates to pixel coordinates in mosaic"""
        if self.mosaic_bounds is None:
            self.calculate_mosaic_bounds()
        
        # Normalize coordinates to 0-1 range
        lat_norm = (lat - self.mosaic_bounds['min_lat']) / (
            self.mosaic_bounds['max_lat'] - self.mosaic_bounds['min_lat'])
        lon_norm = (lon - self.mosaic_bounds['min_lon']) / (
            self.mosaic_bounds['max_lon'] - self.mosaic_bounds['min_lon'])
        
        # Convert to pixel coordinates
        x = int(lon_norm * mosaic_width)
        y = int((1 - lat_norm) * mosaic_height)  # Flip Y axis
        
        return x, y
    
    def calculate_image_footprint_pixels(self, mosaic_width: int, mosaic_height: int) -> int:
        """Calculate image footprint size in pixels"""
        if self.mosaic_bounds is None:
            self.calculate_mosaic_bounds()
        
        # Calculate degrees per pixel
        total_width_deg = self.mosaic_bounds['max_lon'] - self.mosaic_bounds['min_lon']
        total_height_deg = self.mosaic_bounds['max_lat'] - self.mosaic_bounds['min_lat']
        
        deg_per_pixel_x = total_width_deg / mosaic_width
        deg_per_pixel_y = total_height_deg / mosaic_height
        
        # Convert footprint size to pixels
        lat_deg_per_m = 1.0 / 111000
        lon_deg_per_m = 1.0 / (111000 * math.cos(math.radians(self.df['latitude'].mean())))
        
        footprint_deg_x = self.image_footprint_size * lon_deg_per_m
        footprint_deg_y = self.image_footprint_size * lat_deg_per_m
        
        footprint_pixels_x = int(footprint_deg_x / deg_per_pixel_x)
        footprint_pixels_y = int(footprint_deg_y / deg_per_pixel_y)
        
        return max(footprint_pixels_x, footprint_pixels_y)
    
    def load_and_process_image(self, image_path: Path, target_size: Tuple[int, int]) -> Optional[np.ndarray]:
        """Load and process image"""
        try:
            with Image.open(image_path) as img:
                if img.mode != 'RGB':
                    img = img.convert('RGB')
                
                # Resize to target size
                img = img.resize(target_size, Image.Resampling.LANCZOS)
                
                # Convert to numpy array
                img_array = np.array(img)
                
                # Apply light enhancement if needed
                mean_brightness = np.mean(img_array)
                if mean_brightness < 80:
                    # Light gamma correction for dark images
                    gamma = 0.85
                    img_array = np.power(img_array / 255.0, gamma) * 255.0
                    img_array = np.clip(img_array, 0, 255).astype(np.uint8)
                
                return img_array
                
        except Exception as e:
            logger.warning(f"Failed to load image {image_path}: {e}")
            return None
    
    def detect_overlapping_images(self) -> List[Tuple[int, int, float]]:
        """Detect overlapping images based on GPS proximity"""
        if self.df is None:
            self.load_metadata()
        
        # Build KD-tree for efficient spatial queries
        coords = self.df[['latitude', 'longitude']].values
        tree = cKDTree(coords)
        
        overlaps = []
        
        # Convert overlap threshold to degrees
        lat_deg_per_m = 1.0 / 111000
        lon_deg_per_m = 1.0 / (111000 * math.cos(math.radians(self.df['latitude'].mean())))
        
        # Overlap threshold (images closer than 60% of footprint size overlap significantly)
        overlap_threshold_m = self.image_footprint_size * 0.6
        overlap_threshold_deg = max(
            overlap_threshold_m * lat_deg_per_m,
            overlap_threshold_m * lon_deg_per_m
        )
        
        # Find overlapping pairs
        for i, (lat, lon) in enumerate(coords):
            # Find nearby images
            nearby_indices = tree.query_ball_point([lat, lon], overlap_threshold_deg)
            
            for j in nearby_indices:
                if i < j:  # Avoid duplicates
                    # Calculate actual distance
                    lat1, lon1 = coords[i]
                    lat2, lon2 = coords[j]
                    
                    # Haversine distance approximation for small distances
                    dlat = lat2 - lat1
                    dlon = lon2 - lon1
                    
                    # Convert to meters (approximate)
                    dlat_m = dlat / lat_deg_per_m
                    dlon_m = dlon / lon_deg_per_m
                    distance_m = math.sqrt(dlat_m**2 + dlon_m**2)
                    
                    if distance_m < overlap_threshold_m:
                        overlap_ratio = 1.0 - (distance_m / overlap_threshold_m)
                        overlaps.append((i, j, overlap_ratio))
        
        logger.info(f"Found {len(overlaps)} overlapping image pairs")
        return overlaps
    
    def create_improved_mosaic(self, output_size: Tuple[int, int] = (4000, 3000)) -> np.ndarray:
        """
        Create improved mosaic with better overlap handling and gap filling
        
        Parameters:
        -----------
        output_size : tuple
            Size of the output mosaic (width, height)
            
        Returns:
        --------
        np.ndarray : The improved mosaic image
        """
        if self.df is None:
            self.load_metadata()
        
        logger.info(f"Creating improved mosaic with {len(self.df)} images...")
        
        # Initialize mosaic canvas
        mosaic_width, mosaic_height = output_size
        mosaic = np.zeros((mosaic_height, mosaic_width, 3), dtype=np.float64)
        weight_map = np.zeros((mosaic_height, mosaic_width), dtype=np.float64)
        coverage_map = np.zeros((mosaic_height, mosaic_width), dtype=np.uint8)
        
        # Calculate bounds and image size
        self.calculate_mosaic_bounds()
        footprint_pixels = self.calculate_image_footprint_pixels(mosaic_width, mosaic_height)
        target_size = (footprint_pixels, int(footprint_pixels * 0.75))  # 4:3 aspect ratio
        
        logger.info(f"Target image size: {target_size[0]}x{target_size[1]} pixels")
        
        # Detect overlapping images for better processing order
        overlaps = self.detect_overlapping_images()
        
        # Process images in order of GPS coordinates (systematic coverage)
        successful_placements = 0
        
        for idx, row in self.df.iterrows():
            image_filename = row['filename']
            image_path = self.image_directory / image_filename
            
            if not image_path.exists():
                logger.warning(f"Image not found: {image_path}")
                continue
            
            # Load and process image
            img = self.load_and_process_image(image_path, target_size)
            if img is None:
                continue
            
            # Convert to float for blending
            img = img.astype(np.float64)
            
            # Get GPS coordinates
            lat, lon = row['latitude'], row['longitude']
            
            # Convert to pixel coordinates
            center_x, center_y = self.gps_to_pixel_coords(lat, lon, mosaic_width, mosaic_height)
            
            # Place image with improved blending
            self._place_image_improved(mosaic, weight_map, coverage_map, img, 
                                     center_x, center_y, idx)
            
            successful_placements += 1
            
            if idx % 20 == 0:
                logger.info(f"Processed {idx+1}/{len(self.df)} images")
                gc.collect()
        
        logger.info(f"Successfully placed {successful_placements}/{len(self.df)} images")
        
        # Fill gaps using interpolation
        logger.info("Filling gaps in mosaic...")
        mosaic = self._fill_gaps(mosaic, weight_map, coverage_map)
        
        # Normalize by weights
        valid_mask = weight_map > 0
        mosaic[valid_mask] = mosaic[valid_mask] / weight_map[valid_mask, np.newaxis]
        
        # Convert back to uint8
        mosaic = np.clip(mosaic, 0, 255).astype(np.uint8)
        
        return mosaic
    
    def _place_image_improved(self, mosaic: np.ndarray, weight_map: np.ndarray, 
                            coverage_map: np.ndarray, img: np.ndarray, 
                            center_x: int, center_y: int, image_idx: int):
        """Place image with improved blending and overlap handling"""
        img_h, img_w = img.shape[:2]
        mosaic_h, mosaic_w = mosaic.shape[:2]
        
        # Calculate placement bounds
        start_x = max(0, center_x - img_w // 2)
        end_x = min(mosaic_w, start_x + img_w)
        start_y = max(0, center_y - img_h // 2)
        end_y = min(mosaic_h, start_y + img_h)
        
        # Calculate image crop bounds
        img_start_x = max(0, img_w // 2 - center_x)
        img_end_x = img_start_x + (end_x - start_x)
        img_start_y = max(0, img_h // 2 - center_y)
        img_end_y = img_start_y + (end_y - start_y)
        
        if end_x > start_x and end_y > start_y:
            # Get regions
            mosaic_region = mosaic[start_y:end_y, start_x:end_x]
            weight_region = weight_map[start_y:end_y, start_x:end_x]
            coverage_region = coverage_map[start_y:end_y, start_x:end_x]
            
            # Crop image to fit
            target_h, target_w = mosaic_region.shape[:2]
            img_crop = img[img_start_y:img_start_y + target_h, img_start_x:img_start_x + target_w]
            
            # Ensure dimensions match
            if img_crop.shape[:2] != (target_h, target_w):
                img_crop_pil = Image.fromarray(img_crop.astype(np.uint8))
                img_crop_pil = img_crop_pil.resize((target_w, target_h), Image.Resampling.LANCZOS)
                img_crop = np.array(img_crop_pil).astype(np.float64)
            
            # Create improved weight map
            crop_h, crop_w = img_crop.shape[:2]
            
            # Distance from edges (creates feathering effect)
            y_coords, x_coords = np.ogrid[:crop_h, :crop_w]
            
            # Distance from all edges
            edge_dist_x = np.minimum(x_coords, crop_w - 1 - x_coords)
            edge_dist_y = np.minimum(y_coords, crop_h - 1 - y_coords)
            edge_distance = np.minimum(edge_dist_x, edge_dist_y)
            
            # Normalize edge distance (0 at edges, 1 at center)
            max_edge_dist = min(crop_w, crop_h) // 4  # Feather over 1/4 of image
            edge_weight = np.clip(edge_distance / max_edge_dist, 0, 1)
            
            # Combine with Gaussian falloff from center
            center_crop_x, center_crop_y = crop_w // 2, crop_h // 2
            dist_x = (x_coords - center_crop_x) / max(1, crop_w / 2)
            dist_y = (y_coords - center_crop_y) / max(1, crop_h / 2)
            center_distance = np.sqrt(dist_x**2 + dist_y**2)
            center_weight = np.exp(-center_distance * 1.0)
            
            # Final weight combines edge feathering and center weighting
            final_weight = edge_weight * center_weight
            
            # Apply weighted blending
            mosaic_region += img_crop * final_weight[:, :, np.newaxis]
            weight_region += final_weight
            coverage_region[final_weight > 0.1] = 255
    
    def _fill_gaps(self, mosaic: np.ndarray, weight_map: np.ndarray, 
                   coverage_map: np.ndarray) -> np.ndarray:
        """Fill gaps in mosaic using interpolation"""
        # Find gaps (areas with no coverage)
        gap_mask = coverage_map == 0
        
        if not np.any(gap_mask):
            logger.info("No gaps found in mosaic")
            return mosaic
        
        gap_pixels = np.sum(gap_mask)
        total_pixels = gap_mask.size
        gap_percentage = (gap_pixels / total_pixels) * 100
        
        logger.info(f"Filling {gap_pixels} gap pixels ({gap_percentage:.1f}% of mosaic)")
        
        # Use morphological operations to identify small gaps that can be filled
        kernel = np.ones((5, 5), np.uint8)
        coverage_dilated = cv2.dilate(coverage_map, kernel, iterations=2)
        
        # Small gaps are areas that become covered after dilation
        small_gaps = (coverage_map == 0) & (coverage_dilated > 0)
        
        if np.any(small_gaps):
            # Fill small gaps using inpainting
            for channel in range(3):
                # Create mask for inpainting (small gaps only)
                inpaint_mask = small_gaps.astype(np.uint8) * 255
                
                # Use valid mosaic data for inpainting
                valid_mask = weight_map > 0
                channel_data = np.zeros_like(mosaic[:, :, channel], dtype=np.uint8)
                channel_data[valid_mask] = (mosaic[valid_mask, channel] / weight_map[valid_mask]).astype(np.uint8)
                
                # Inpaint small gaps
                if np.any(inpaint_mask):
                    inpainted = cv2.inpaint(channel_data, inpaint_mask, 3, cv2.INPAINT_TELEA)
                    
                    # Update mosaic in gap areas
                    gap_coords = np.where(small_gaps)
                    mosaic[gap_coords[0], gap_coords[1], channel] = inpainted[gap_coords[0], gap_coords[1]]
                    weight_map[gap_coords[0], gap_coords[1]] = 1.0
            
            filled_pixels = np.sum(small_gaps)
            logger.info(f"Filled {filled_pixels} small gap pixels using inpainting")
        
        return mosaic
    
    def save_improved_mosaic(self, output_path: str, mosaic_size: Tuple[int, int] = (4000, 3000)) -> str:
        """Generate and save improved mosaic"""
        logger.info("Generating improved mosaic...")
        
        # Create mosaic
        mosaic = self.create_improved_mosaic(mosaic_size)
        
        # Save as high-quality PNG
        output_path = Path(output_path)
        mosaic_pil = Image.fromarray(mosaic)
        mosaic_pil.save(output_path, format='PNG', optimize=True)
        
        logger.info(f"Improved mosaic saved: {output_path}")
        return str(output_path)


def main():
    """Example usage of the Improved Mosaic Generator"""
    # Initialize generator
    generator = ImprovedMosaicGenerator(
        metadata_csv="image_metadata_with_xmp_corrected_gps_coordinates.csv",
        image_directory="/Users/aaroncelestian/Desktop/DJI_Survey_Images",
        max_images=100  # Limit for testing
    )
    
    try:
        # Load metadata
        generator.load_metadata()
        
        # Create and save improved mosaic
        print("Creating improved mosaic...")
        output_path = generator.save_improved_mosaic("improved_mosaic.png", (4000, 3000))
        print(f"Improved mosaic saved: {output_path}")
        
    except Exception as e:
        print(f"Error creating improved mosaic: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
