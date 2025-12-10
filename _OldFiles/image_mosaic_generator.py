#!/usr/bin/env python3
"""
Advanced Image Mosaic Generator for Drone Survey Data
Creates high-quality stitched mosaic images with proper orientation and nadir filtering
"""

import cv2
import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image, ExifTags
import json
from typing import List, Tuple, Optional, Dict
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
import gc
import math
from scipy.spatial import cKDTree
from sklearn.cluster import DBSCAN

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class AdvancedImageMosaicGenerator:
    """
    Advanced image mosaic generator with proper orientation, nadir filtering, and high-resolution output
    """
    
    def __init__(self, metadata_csv: str, image_directory: str, 
                 max_images: int = None, high_res_scale: float = 4.0):
        """
        Initialize advanced mosaic generator
        
        Parameters:
        -----------
        metadata_csv : str
            Path to CSV file containing image metadata with GPS coordinates
        image_directory : str
            Directory containing the drone images
        max_images : int, optional
            Maximum number of images to use for mosaic (None for all)
        """
        self.metadata_csv = Path(metadata_csv)
        
        # Auto-detect image directory if not specified or if current directory has no images
        if image_directory == "." or not any(Path(image_directory).glob("*.DNG")) and not any(Path(image_directory).glob("*.dng")):
            # Try to find the actual image directory
            possible_dirs = [
                "/Users/aaroncelestian/Library/CloudStorage/Dropbox/Data/Drone/DJI_002",
                image_directory
            ]
            for dir_path in possible_dirs:
                if Path(dir_path).exists() and (any(Path(dir_path).glob("*.DNG")) or any(Path(dir_path).glob("*.dng"))):
                    image_directory = dir_path
                    break
        
        self.image_directory = Path(image_directory)
        self.max_images = max_images
        self.target_size = (400, 300)  # Resize images for faster processing
        self.df = None
        self.mosaic_bounds = None
        self.image_footprints = {}
        self.ground_sample_distance = None
        self.high_res_scale = 4.0
        
    def load_metadata(self) -> pd.DataFrame:
        """Load and filter metadata for nadir images with GPS coordinates"""
        logger.info("Loading metadata...")
        self.df = pd.read_csv(self.metadata_csv)
        
        # Calculate effective image orientation by combining flight yaw and gimbal yaw
        if 'flight_yaw_degree' in self.df.columns or 'flight_heading' in self.df.columns:
            flight_yaw = self.df.get('flight_yaw_degree', self.df.get('flight_heading', 0))
            gimbal_yaw = self.df.get('gimbal_yaw_degree', 0)
            self.df['effective_heading'] = (flight_yaw + gimbal_yaw) % 360
            logger.info("Calculated effective image orientation from flight yaw + gimbal yaw")
        else:
            self.df['effective_heading'] = 0
            logger.warning("No heading data found, using 0° orientation")
        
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
        elif 'gimbal_pitch' in gps_data.columns:
            # Fallback to gimbal_pitch filtering
            has_gimbal_data = gps_data['gimbal_pitch'].notna().any()
            if has_gimbal_data:
                nadir_count_before = len(gps_data)
                nadir_mask = (gps_data['gimbal_pitch'].notna() & 
                             (gps_data['gimbal_pitch'] >= -95) & 
                             (gps_data['gimbal_pitch'] <= -85))
                gps_data = gps_data[nadir_mask].copy()
                logger.info(f"Filtered to {len(gps_data)} nadir images using gimbal pitch (from {nadir_count_before} total)")
        else:
            logger.warning("No gimbal pitch data available - using all images (may include oblique shots)")
        
        if gps_data.empty:
            raise ValueError("No nadir images found after filtering!")
        
        # Limit number of images if specified
        if self.max_images and len(gps_data) > self.max_images:
            # Sample evenly across the dataset
            indices = np.linspace(0, len(gps_data)-1, self.max_images, dtype=int)
            gps_data = gps_data.iloc[indices].copy()
            logger.info(f"Sampled {self.max_images} images for mosaic generation")
        
        self.df = gps_data.reset_index(drop=True)
        
        # Calculate ground sample distance if altitude data is available
        self._calculate_ground_sample_distance()
        
        return self.df
    
    def _calculate_ground_sample_distance(self):
        """Calculate ground sample distance from altitude and camera parameters"""
        if 'altitude' in self.df.columns and 'focal_length_mm' in self.df.columns:
            # Estimate GSD using altitude and focal length
            # Assuming typical drone sensor (e.g., DJI with ~6.3mm sensor width)
            sensor_width_mm = 6.3  # Typical for DJI drones
            image_width_pixels = 4000  # Typical image width
            
            # Calculate GSD: (altitude * sensor_width) / (focal_length * image_width)
            mean_altitude = self.df['altitude'].mean()
            mean_focal_length = self.df['focal_length_mm'].mean()
            
            if mean_focal_length > 0:
                self.ground_sample_distance = (mean_altitude * sensor_width_mm) / (mean_focal_length * image_width_pixels)
                logger.info(f"Estimated ground sample distance: {self.ground_sample_distance:.3f} m/pixel")
            else:
                self.ground_sample_distance = 0.02  # Default 2cm/pixel
        else:
            self.ground_sample_distance = 0.02  # Default 2cm/pixel
            logger.info("Using default ground sample distance: 0.02 m/pixel")
    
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
        # Estimate image footprint size from altitude and GSD
        if self.ground_sample_distance:
            # Typical image covers ~100m x 75m at 50m altitude
            footprint_size_deg = self.ground_sample_distance * 2000 / 111000  # Convert to degrees
        else:
            footprint_size_deg = 0.001  # Default padding
        
        bounds['min_lat'] -= footprint_size_deg
        bounds['max_lat'] += footprint_size_deg
        bounds['min_lon'] -= footprint_size_deg
        bounds['max_lon'] += footprint_size_deg
        
        self.mosaic_bounds = bounds
        return bounds
    
    def load_and_process_image(self, image_path: Path, target_size: Tuple[int, int] = None, 
                              apply_orientation: bool = True, heading: float = 0.0) -> Optional[np.ndarray]:
        """Load, process and optionally rotate image based on drone heading"""
        try:
            # Use PIL for better format support
            with Image.open(image_path) as img:
                # Convert to RGB if needed
                if img.mode != 'RGB':
                    img = img.convert('RGB')
                
                # Apply rotation based on drone heading if specified
                if apply_orientation and heading != 0.0:
                    # Rotate image to align with north (heading 0)
                    img = img.rotate(-heading, expand=True, fillcolor=(0, 0, 0))
                
                # Resize if target size specified
                if target_size:
                    img = img.resize(target_size, Image.Resampling.LANCZOS)
                
                # Convert to numpy array (RGB format) - NO PROCESSING
                return np.array(img)
                
        except Exception as e:
            logger.warning(f"Failed to load image {image_path}: {e}")
            return None
    
    def _enhance_brightness(self, img: np.ndarray) -> np.ndarray:
        """Minimal brightness enhancement to preserve image quality"""
        # No image processing - preserve original quality
        # (Removed brightness enhancement that was causing distortion)
        return img
    
    def calculate_image_footprint(self, lat: float, lon: float, altitude: float, 
                                heading: float = 0.0) -> Dict[str, float]:
        """Calculate the geographic footprint of an image"""
        # Calculate proper GSD from altitude and camera parameters
        if not self.ground_sample_distance:
            # DJI Mini 4 Pro camera parameters
            focal_length_mm = 6.72  # Actual focal length (not 24mm equivalent)
            sensor_width_mm = 9.6   # Actual sensor width
            image_width_px = 4000    # Standard output resolution
            
            self.ground_sample_distance = (altitude * sensor_width_mm) / (focal_length_mm * image_width_px)
        
        # Use actual image dimensions from DJI camera
        image_width_pixels = 4000
        image_height_pixels = 3000
        
        # Calculate footprint size in meters
        footprint_width_m = image_width_pixels * self.ground_sample_distance
        footprint_height_m = image_height_pixels * self.ground_sample_distance
        
        # Convert to degrees (approximate)
        lat_deg_per_m = 1.0 / 111000  # Approximately 111km per degree
        lon_deg_per_m = 1.0 / (111000 * math.cos(math.radians(lat)))
        
        footprint_width_deg = footprint_width_m * lon_deg_per_m
        footprint_height_deg = footprint_height_m * lat_deg_per_m
        
        # Calculate corners considering heading
        half_width = footprint_width_deg / 2
        half_height = footprint_height_deg / 2
        
        # Rotate corners based on heading
        heading_rad = math.radians(heading)
        cos_h = math.cos(heading_rad)
        sin_h = math.sin(heading_rad)
        
        corners = [
            (-half_width, -half_height),  # Bottom-left
            (half_width, -half_height),   # Bottom-right
            (half_width, half_height),    # Top-right
            (-half_width, half_height)    # Top-left
        ]
        
        rotated_corners = []
        for x, y in corners:
            rot_x = x * cos_h - y * sin_h
            rot_y = x * sin_h + y * cos_h
            rotated_corners.append((lon + rot_x, lat + rot_y))
        
        return {
            'corners': rotated_corners,
            'width_deg': footprint_width_deg,
            'height_deg': footprint_height_deg,
            'center': (lon, lat)
        }
    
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
    
    def create_advanced_mosaic(self, output_size: Tuple[int, int] = (4000, 3000), 
                              use_orientation: bool = True) -> np.ndarray:
        """
        Create advanced mosaic with proper image positioning and overlap handling
        
        Parameters:
        -----------
        output_size : tuple
            Size of the output mosaic (width, height)
        use_orientation : bool
            Whether to apply drone heading corrections
            
        Returns:
        --------
        np.ndarray : The high-quality mosaic image
        """
        if self.df is None:
            self.load_metadata()
        
        logger.info(f"Creating advanced mosaic with {len(self.df)} nadir images...")
        
        # Initialize high-resolution mosaic canvas
        mosaic_width, mosaic_height = output_size
        mosaic = np.zeros((mosaic_height, mosaic_width, 3), dtype=np.float32)
        weight_map = np.zeros((mosaic_height, mosaic_width), dtype=np.float32)
        
        # Calculate bounds
        self.calculate_mosaic_bounds()
        
        # Calculate image footprints and sort by overlap priority
        image_data = []
        for idx, row in self.df.iterrows():
            image_filename = row['filename']
            image_path = self.image_directory / image_filename
            
            if not image_path.exists():
                logger.warning(f"Image not found: {image_path}")
                continue
            
            # Get metadata
            lat, lon = row['latitude'], row['longitude']
            altitude = row.get('altitude', 50.0)  # Default altitude
            heading = row.get('heading', 0.0)  # Default heading
            
            # Calculate footprint
            footprint = self.calculate_image_footprint(lat, lon, altitude, heading)
            
            image_data.append({
                'path': image_path,
                'lat': lat,
                'lon': lon,
                'altitude': altitude,
                'heading': heading,
                'footprint': footprint,
                'row': row
            })
        
        logger.info(f"Processing {len(image_data)} images with valid paths")
        
        # Process images with weighted blending
        successful_placements = 0
        
        for i, img_data in enumerate(image_data):
            # Load and process image with corrected orientation
            heading = img_data['row'].get('effective_heading', 0)
            img = self.load_and_process_image(img_data['path'], self.target_size, 
                                            apply_orientation=True, heading=heading)
            
            if img is None:
                continue
            
            # Convert to float for blending
            img = img.astype(np.float32)
            
            # Calculate placement position
            center_x, center_y = self.gps_to_pixel_coords(
                img_data['lat'], img_data['lon'], mosaic_width, mosaic_height
            )
            
            # Place image with weighted blending
            self._place_image_with_blending(mosaic, weight_map, img, center_x, center_y)
            
            successful_placements += 1
            
            if i % 10 == 0:
                logger.info(f"Processed {i+1}/{len(image_data)} images")
                gc.collect()
        
        # Normalize by weights to get final mosaic
        valid_mask = weight_map > 0
        mosaic[valid_mask] = mosaic[valid_mask] / weight_map[valid_mask, np.newaxis]
        
        # Convert back to uint8
        mosaic = np.clip(mosaic, 0, 255).astype(np.uint8)
        
        logger.info(f"Successfully placed {successful_placements}/{len(image_data)} images")
        
        return mosaic
    
    def _calculate_target_image_size(self, footprint: Dict, mosaic_width: int, 
                                   mosaic_height: int) -> Tuple[int, int]:
        """Calculate appropriate target size for image based on footprint"""
        # Convert footprint size to pixels
        width_deg = footprint['width_deg']
        height_deg = footprint['height_deg']
        
        if self.mosaic_bounds:
            total_width_deg = self.mosaic_bounds['max_lon'] - self.mosaic_bounds['min_lon']
            total_height_deg = self.mosaic_bounds['max_lat'] - self.mosaic_bounds['min_lat']
            
            target_width = int((width_deg / total_width_deg) * mosaic_width)
            target_height = int((height_deg / total_height_deg) * mosaic_height)
            
            # Ensure reasonable size limits
            target_width = max(100, min(1000, target_width))
            target_height = max(75, min(750, target_height))
            
            return (target_width, target_height)
        
        return (400, 300)  # Default size
    
    def _place_image_with_blending(self, mosaic: np.ndarray, weight_map: np.ndarray, 
                                 img: np.ndarray, center_x: int, center_y: int):
        """Place image in mosaic with distance-based weighted blending"""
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
            # Get the target region in the mosaic
            mosaic_region = mosaic[start_y:end_y, start_x:end_x]
            weight_region = weight_map[start_y:end_y, start_x:end_x]
            
            # Get actual dimensions of the target region
            target_h, target_w = mosaic_region.shape[:2]
            
            # Crop image to fit exactly
            img_crop = img[img_start_y:img_start_y + target_h, img_start_x:img_start_x + target_w]
            
            # Ensure dimensions match exactly
            if img_crop.shape[:2] != (target_h, target_w):
                # Resize if needed
                from PIL import Image as PILImage
                img_crop_pil = PILImage.fromarray(img_crop.astype(np.uint8))
                img_crop_pil = img_crop_pil.resize((target_w, target_h), PILImage.Resampling.LANCZOS)
                img_crop = np.array(img_crop_pil).astype(np.float32)
            
            # Create distance-based weight map for this image
            crop_h, crop_w = img_crop.shape[:2]
            y_coords, x_coords = np.ogrid[:crop_h, :crop_w]
            
            # Distance from center (normalized)
            center_crop_x, center_crop_y = crop_w // 2, crop_h // 2
            dist_x = (x_coords - center_crop_x) / max(1, crop_w / 2)
            dist_y = (y_coords - center_crop_y) / max(1, crop_h / 2)
            distance = np.sqrt(dist_x**2 + dist_y**2)
            
            # Create weight (higher at center, lower at edges)
            weight = np.exp(-distance * 2)  # Gaussian-like falloff
            
            # Ensure weight dimensions match
            if weight.shape != (crop_h, crop_w):
                weight = np.ones((crop_h, crop_w), dtype=np.float32) * 0.5
            
            # Apply weighted blending
            mosaic_region += img_crop * weight[:, :, np.newaxis]
            weight_region += weight
    
    def create_high_resolution_mosaic(self, base_size: Tuple[int, int] = (2000, 1500)) -> Tuple[np.ndarray, np.ndarray]:
        """
        Create both high-resolution and preview mosaics
        
        Parameters:
        -----------
        base_size : tuple
            Base size for preview mosaic (width, height)
            
        Returns:
        --------
        tuple : (high_res_mosaic, preview_mosaic)
        """
        logger.info("Creating high-resolution mosaic...")
        
        # Create high-resolution version (much larger for pebble detail)
        high_res_size = (int(base_size[0] * self.high_res_scale * 5), 
                        int(base_size[1] * self.high_res_scale * 5))
        high_res_mosaic = self.create_advanced_mosaic(high_res_size, use_orientation=True)
        
        logger.info("Creating preview mosaic...")
        
        # Create preview version
        preview_mosaic = self.create_advanced_mosaic(base_size, use_orientation=True)
        
        return high_res_mosaic, preview_mosaic
    
    def create_simple_mosaic(self, mosaic_size: Tuple[int, int] = (2000, 1500)) -> np.ndarray:
        """
        Create a simple mosaic by placing images at their GPS positions
        
        Parameters:
        -----------
        mosaic_size : tuple
            Size of the output mosaic (width, height)
            
        Returns:
        --------
        np.ndarray : The mosaic image
        """
        if self.df is None:
            self.load_metadata()
        
        logger.info(f"Creating simple mosaic with {len(self.df)} images...")
        
        # Initialize mosaic canvas
        mosaic_width, mosaic_height = mosaic_size
        mosaic = np.zeros((mosaic_height, mosaic_width, 3), dtype=np.uint8)
        coverage_mask = np.zeros((mosaic_height, mosaic_width), dtype=np.uint8)
        
        # Calculate bounds
        self.calculate_mosaic_bounds()
        
        # Process images
        successful_placements = 0
        
        for idx, row in self.df.iterrows():
            image_path = self.image_directory / row['filename']
            
            if not image_path.exists():
                logger.warning(f"Image not found: {image_path}")
                continue
            
            # Load and process image with corrected orientation
            heading = row.get('effective_heading', 0)
            target_size = self._calculate_target_image_size(
                self.image_footprints.get(row['filename'], {}), 
                mosaic_width, mosaic_height
            )
            
            img = self.load_and_process_image(
                image_path, target_size, 
                apply_orientation=use_orientation, 
                heading=heading
            )
            
            if img is None:
                continue
            
            # Convert to float for blending
            img = img.astype(np.float32)
            
            # Calculate placement position
            center_x, center_y = self.gps_to_pixel_coords(
                row['latitude'], row['longitude'], mosaic_width, mosaic_height
            )
            
            # Calculate placement bounds
            img_h, img_w = img.shape[:2]
            start_x = max(0, center_x - img_w // 2)
            end_x = min(mosaic_width, start_x + img_w)
            start_y = max(0, center_y - img_h // 2)
            end_y = min(mosaic_height, start_y + img_h)
            
            # Adjust image crop if needed
            img_start_x = max(0, img_w // 2 - center_x)
            img_end_x = img_start_x + (end_x - start_x)
            img_start_y = max(0, img_h // 2 - center_y)
            img_end_y = img_start_y + (end_y - start_y)
            
            if end_x > start_x and end_y > start_y:
                # Place image in mosaic with alpha blending for overlaps
                img_crop = img[img_start_y:img_end_y, img_start_x:img_end_x]
                
                # Get the target region in the mosaic
                mosaic_region = mosaic[start_y:end_y, start_x:end_x]
                coverage_region = coverage_mask[start_y:end_y, start_x:end_x]
                
                # Ensure shapes match exactly
                target_h, target_w = mosaic_region.shape[:2]
                crop_h, crop_w = img_crop.shape[:2]
                
                if target_h != crop_h or target_w != crop_w:
                    # Resize img_crop to match target region exactly
                    img_crop_pil = Image.fromarray(img_crop)
                    img_crop_pil = img_crop_pil.resize((target_w, target_h), Image.Resampling.LANCZOS)
                    img_crop = np.array(img_crop_pil)
                
                # Simple averaging for overlapping areas
                existing_mask = coverage_region > 0
                
                if np.any(existing_mask):
                    # Blend with existing content
                    alpha = 0.5
                    mosaic_region[existing_mask] = (
                        alpha * mosaic_region[existing_mask] +
                        (1 - alpha) * img_crop[existing_mask]
                    ).astype(np.uint8)
                    
                    # Place new content in non-overlapping areas
                    new_mask = ~existing_mask
                    mosaic_region[new_mask] = img_crop[new_mask]
                else:
                    # No overlap, place directly
                    mosaic_region[:] = img_crop
                
                # Update coverage mask
                coverage_mask[start_y:end_y, start_x:end_x] = 255
                successful_placements += 1
            
            # Clean up memory
            del img
            if idx % 10 == 0:
                gc.collect()
        
        logger.info(f"Successfully placed {successful_placements}/{len(self.df)} images in mosaic")
        
        return mosaic
    
    def save_mosaics(self, output_dir: str, project_name: str = "drone_survey") -> Dict[str, str]:
        """
        Generate and save both high-resolution and preview mosaics
        
        Parameters:
        -----------
        output_dir : str
            Directory to save output files
        project_name : str
            Base name for output files
            
        Returns:
        --------
        dict : Paths to saved files
        """
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)
        
        # Generate mosaics
        high_res_mosaic, preview_mosaic = self.create_high_resolution_mosaic()
        
        # Save high-resolution mosaic as TIFF (lossless)
        high_res_path = output_path / f"{project_name}_mosaic_high_res.tiff"
        high_res_pil = Image.fromarray(high_res_mosaic)
        high_res_pil.save(high_res_path, format='TIFF', compression='lzw')
        logger.info(f"High-resolution mosaic saved: {high_res_path}")
        
        # Save preview as PNG
        preview_path = output_path / f"{project_name}_mosaic_preview.png"
        preview_pil = Image.fromarray(preview_mosaic)
        preview_pil.save(preview_path, format='PNG', optimize=True)
        logger.info(f"Preview mosaic saved: {preview_path}")
        
        # Save JPEG version for web viewing
        jpeg_path = output_path / f"{project_name}_mosaic_web.jpg"
        preview_pil.save(jpeg_path, format='JPEG', quality=85, optimize=True)
        logger.info(f"Web-optimized mosaic saved: {jpeg_path}")
        
        return {
            'high_res': str(high_res_path),
            'preview': str(preview_path),
            'web': str(jpeg_path)
        }
    
    def create_mosaic_with_flight_overlay(self, flights_data: List[pd.DataFrame], 
                                        mosaic_size: Tuple[int, int] = (2000, 1500),
                                        output_path: str = None) -> np.ndarray:
        """
        Create mosaic with flight path overlay
        
        Parameters:
        -----------
        flights_data : list
            List of flight DataFrames from FlightPathAnalyzer
        mosaic_size : tuple
            Size of the output mosaic (width, height)
        output_path : str
            Path to save the output image
            
        Returns:
        --------
        np.ndarray : The mosaic with flight overlay
        """
        logger.info("Creating mosaic with flight path overlay...")
        
        # Create base mosaic
        mosaic = self.create_simple_mosaic(mosaic_size)
        
        # Convert to PIL Image for matplotlib overlay
        mosaic_pil = Image.fromarray(mosaic)
        
        # Create matplotlib figure
        fig, ax = plt.subplots(figsize=(12, 9))
        ax.imshow(mosaic_pil)
        
        # Calculate bounds for coordinate conversion
        mosaic_width, mosaic_height = mosaic_size
        
        # Plot flight paths
        colors = plt.cm.tab10(np.linspace(0, 1, len(flights_data)))
        
        for i, flight in enumerate(flights_data):
            if len(flight) < 2:
                continue
            
            # Convert GPS coordinates to pixel coordinates
            pixel_coords = []
            for _, row in flight.iterrows():
                x, y = self.gps_to_pixel_coords(row['latitude'], row['longitude'], 
                                              mosaic_width, mosaic_height)
                pixel_coords.append((x, y))
            
            if len(pixel_coords) < 2:
                continue
            
            # Plot flight path
            xs, ys = zip(*pixel_coords)
            ax.plot(xs, ys, 'o-', color=colors[i], linewidth=2, markersize=4,
                   label=f'Flight {flight["flight_number"].iloc[0]}', alpha=0.8)
            
            # Mark start and end points
            ax.plot(xs[0], ys[0], 's', color=colors[i], markersize=8, 
                   markeredgecolor='white', markeredgewidth=1)
            ax.plot(xs[-1], ys[-1], '^', color=colors[i], markersize=8,
                   markeredgecolor='white', markeredgewidth=1)
        
        # Customize plot
        ax.set_xlim(0, mosaic_width)
        ax.set_ylim(mosaic_height, 0)  # Flip Y axis
        ax.set_aspect('equal')
        ax.legend(loc='upper right', framealpha=0.8)
        ax.set_title('Drone Survey Mosaic with Flight Paths', fontsize=14, fontweight='bold')
        ax.axis('off')  # Hide axes for cleaner look
        
        # Save if output path provided
        if output_path:
            plt.savefig(output_path, dpi=300, bbox_inches='tight', 
                       facecolor='white', edgecolor='none')
            logger.info(f"Mosaic with flight overlay saved to: {output_path}")
        
        # Convert back to numpy array
        fig.canvas.draw()
        buf = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
        width, height = fig.canvas.get_width_height()
        buf = buf.reshape((height, width, 3))
        
        plt.close(fig)
        
        return buf
    
    def create_coverage_heatmap(self, flights_data: List[pd.DataFrame],
                              output_path: str = None) -> np.ndarray:
        """
        Create a coverage heatmap showing image density with black background
        
        Parameters:
        -----------
        flights_data : list
            List of flight DataFrames
        output_path : str
            Path to save the output image
            
        Returns:
        --------
        np.ndarray : The coverage heatmap
        """
        logger.info("Creating coverage heatmap...")
        
        # Combine all flight data
        all_data = pd.concat(flights_data, ignore_index=True)
        
        # Create figure with black background
        fig, ax = plt.subplots(figsize=(12, 9), facecolor='black')
        ax.set_facecolor('black')
        
        # Create 2D histogram of image positions
        if 'utm_x' in all_data.columns and 'utm_y' in all_data.columns:
            # Use UTM coordinates if available
            hist, xedges, yedges = np.histogram2d(
                all_data['utm_x'], all_data['utm_y'], bins=50
            )
            extent = [xedges[0], xedges[-1], yedges[0], yedges[-1]]
            
            # Create a custom colormap that starts with black (for zero values)
            from matplotlib.colors import LinearSegmentedColormap
            colors_list = ['black', 'darkblue', 'blue', 'cyan', 'yellow', 'red']
            custom_cmap = LinearSegmentedColormap.from_list('coverage', colors_list)
            
            # Plot heatmap with custom colormap
            im = ax.imshow(hist.T, extent=extent, origin='lower', 
                          cmap=custom_cmap, aspect='equal', alpha=1.0)
            
            # Overlay flight paths with bright colors for visibility on black background
            colors = plt.cm.Set1(np.linspace(0, 1, len(flights_data)))
            for i, flight in enumerate(flights_data):
                ax.plot(flight['utm_x'], flight['utm_y'], 'o-', 
                       color=colors[i], linewidth=2, markersize=3,
                       label=f'Flight {flight["flight_number"].iloc[0]}', alpha=0.8)
            
            ax.set_xlabel('UTM Easting (m)', color='white')
            ax.set_ylabel('UTM Northing (m)', color='white')
            
        else:
            # Use lat/lon coordinates
            hist, xedges, yedges = np.histogram2d(
                all_data['longitude'], all_data['latitude'], bins=50
            )
            extent = [xedges[0], xedges[-1], yedges[0], yedges[-1]]
            
            # Create a custom colormap that starts with black (for zero values)
            from matplotlib.colors import LinearSegmentedColormap
            colors_list = ['black', 'darkblue', 'blue', 'cyan', 'yellow', 'red']
            custom_cmap = LinearSegmentedColormap.from_list('coverage', colors_list)
            
            # Plot heatmap with custom colormap
            im = ax.imshow(hist.T, extent=extent, origin='lower', 
                          cmap=custom_cmap, aspect='equal', alpha=1.0)
            
            # Overlay flight paths with bright colors for visibility on black background
            colors = plt.cm.Set1(np.linspace(0, 1, len(flights_data)))
            for i, flight in enumerate(flights_data):
                ax.plot(flight['longitude'], flight['latitude'], 'o-', 
                       color=colors[i], linewidth=2, markersize=3,
                       label=f'Flight {flight["flight_number"].iloc[0]}', alpha=0.8)
            
            ax.set_xlabel('Longitude (°)', color='white')
            ax.set_ylabel('Latitude (°)', color='white')
        
        # Add colorbar with white text
        cbar = plt.colorbar(im, ax=ax, label='Image Count')
        cbar.ax.yaxis.label.set_color('white')
        cbar.ax.tick_params(colors='white')
        
        # Customize plot with white text for visibility on black background
        ax.set_title('Survey Coverage Heatmap', fontsize=14, fontweight='bold', color='white')
        ax.legend(loc='upper right', framealpha=0.9, facecolor='black', edgecolor='white')
        
        # Set legend text color to white
        legend = ax.get_legend()
        if legend:
            for text in legend.get_texts():
                text.set_color('white')
        
        # Grid with white color and low alpha for subtle visibility
        ax.grid(True, alpha=0.2, color='white')
        
        # Set tick colors to white
        ax.tick_params(colors='white')
        
        # Save if output path provided
        if output_path:
            plt.savefig(output_path, dpi=300, bbox_inches='tight', 
                       facecolor='black', edgecolor='none')
            logger.info(f"Coverage heatmap saved to: {output_path}")
        
        # Convert to numpy array
        fig.canvas.draw()
        buf = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
        width, height = fig.canvas.get_width_height()
        buf = buf.reshape((height, width, 3))
        
        plt.close(fig)
        
        return buf
    
    def generate_mosaic_report(self, output_dir: str) -> str:
        """Generate a report about the mosaic generation process"""
        if self.df is None:
            self.load_metadata()
        
        report_path = Path(output_dir) / "mosaic_generation_report.txt"
        
        with open(report_path, 'w') as f:
            f.write("DRONE SURVEY MOSAIC GENERATION REPORT\n")
            f.write("=" * 50 + "\n\n")
            
            f.write("MOSAIC PARAMETERS\n")
            f.write("-" * 20 + "\n")
            f.write(f"Images processed: {len(self.df)}\n")
            if hasattr(self, 'target_size'):
                f.write(f"Target image size: {self.target_size[0]}x{self.target_size[1]} pixels\n")
            f.write(f"High-resolution scale factor: {self.high_res_scale}\n")
            f.write(f"Maximum images limit: {self.max_images if self.max_images else 'No limit'}\n")
            
            if self.mosaic_bounds:
                f.write(f"\nGEOGRAPHIC BOUNDS\n")
                f.write("-" * 20 + "\n")
                f.write(f"Latitude range: {self.mosaic_bounds['min_lat']:.6f}° to {self.mosaic_bounds['max_lat']:.6f}°\n")
                f.write(f"Longitude range: {self.mosaic_bounds['min_lon']:.6f}° to {self.mosaic_bounds['max_lon']:.6f}°\n")
            
            f.write(f"\nIMAGE STATISTICS\n")
            f.write("-" * 20 + "\n")
            f.write(f"Images with GPS: {len(self.df)}\n")
            
            # Check for missing images
            missing_count = 0
            for _, row in self.df.iterrows():
                image_path = self.image_directory / row['filename']
                if not image_path.exists():
                    missing_count += 1
            
            f.write(f"Missing image files: {missing_count}\n")
            f.write(f"Available for mosaic: {len(self.df) - missing_count}\n")
            
            # Add nadir filtering info
            if 'nadir_image' in self.df.columns:
                f.write(f"\nNADIR FILTERING\n")
                f.write("-" * 20 + "\n")
                f.write("- Used nadir_image column for filtering\n")
                f.write("- Only straight-down images included in mosaic\n")
            elif 'gimbal_pitch' in self.df.columns:
                f.write(f"\nNADIR FILTERING\n")
                f.write("-" * 20 + "\n")
                f.write("- Filtered using gimbal pitch (-95° to -85°)\n")
                f.write("- Only near-nadir images included\n")
            
            f.write(f"\nPROCESSING FEATURES\n")
            f.write("-" * 20 + "\n")
            f.write("- Advanced weighted blending for overlapping areas\n")
            f.write("- Drone heading correction for proper orientation\n")
            f.write("- Distance-based image footprint calculation\n")
            f.write("- High-resolution and preview outputs\n")
            f.write("- Nadir image filtering for quality assurance\n")
            
            f.write(f"\nNOTES\n")
            f.write("-" * 10 + "\n")
            f.write("- Mosaic uses GPS positioning with orientation correction\n")
            f.write("- Images are rotated based on drone heading\n")
            f.write("- Overlapping areas use weighted blending\n")
            f.write("- For photogrammetric precision, use bundle adjustment results\n")
        
        logger.info(f"Mosaic report saved to: {report_path}")
        return str(report_path)


# Maintain backward compatibility
class ImageMosaicGenerator(AdvancedImageMosaicGenerator):
    """Backward compatibility wrapper"""
    def __init__(self, metadata_csv: str, image_directory: str, 
                 max_images: int = 50, target_size: Tuple[int, int] = (800, 600)):
        super().__init__(metadata_csv, image_directory, max_images, high_res_scale=2.0)
        self.target_size = target_size

def main():
    """Example usage of the Advanced Image Mosaic Generator"""
    # Initialize generator
    generator = AdvancedImageMosaicGenerator(
        metadata_csv="image_metadata_with_xmp_corrected_gps_coordinates.csv",
        image_directory="path/to/images",
        max_images=None,  # Use all nadir images
        high_res_scale=4.0
    )
    
    try:
        # Load and filter metadata
        generator.load_metadata()
        
        # Create and save mosaics
        print("Creating high-resolution and preview mosaics...")
        output_paths = generator.save_mosaics(".", "drone_survey")
        
        print(f"High-resolution mosaic: {output_paths['high_res']}")
        print(f"Preview mosaic: {output_paths['preview']}")
        print(f"Web-optimized mosaic: {output_paths['web']}")
        
        # Generate report
        generator.generate_mosaic_report(".")
        
    except Exception as e:
        print(f"Error creating mosaic: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
