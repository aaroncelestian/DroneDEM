#!/usr/bin/env python3
"""
Professional Mosaic Generator for Drone Survey Data
Creates seamless, satellite-quality mosaics with advanced blending and color correction
"""

import cv2
import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
from PIL import Image, ImageEnhance
import logging
from typing import List, Tuple, Optional, Dict
import gc
import math
from scipy import ndimage
from skimage import exposure, filters
from sklearn.preprocessing import StandardScaler

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ProfessionalMosaicGenerator:
    """
    Professional-grade mosaic generator with advanced blending, color correction, and seamless stitching
    """
    
    def __init__(self, metadata_csv: str, image_directory: str, max_images: int = None):
        """Initialize professional mosaic generator"""
        self.metadata_csv = metadata_csv
        self.image_directory = Path(image_directory)
        self.max_images = max_images
        self.df = None
        self.mosaic_bounds = None
        self.reference_histogram = None
        self.ground_sample_distance = None  # Will be calculated from altitude and camera parameters
        
    def load_metadata(self) -> pd.DataFrame:
        """Load and filter metadata for nadir images"""
        logger.info("Loading metadata...")
        self.df = pd.read_csv(self.metadata_csv)
        
        # Filter for valid GPS coordinates
        gps_data = self.df.dropna(subset=['latitude', 'longitude']).copy()
        
        if gps_data.empty:
            raise ValueError("No valid GPS coordinates found!")
        
        # Filter for nadir images
        if 'nadir_image' in gps_data.columns:
            gps_data = gps_data[gps_data['nadir_image'] == True].copy()
            logger.info(f"Filtered to {len(gps_data)} nadir images")
        elif 'gimbal_pitch_degree' in gps_data.columns:
            nadir_mask = (gps_data['gimbal_pitch_degree'].notna() & 
                         (gps_data['gimbal_pitch_degree'] >= -95) & 
                         (gps_data['gimbal_pitch_degree'] <= -85))
            gps_data = gps_data[nadir_mask].copy()
            logger.info(f"Filtered to {len(gps_data)} nadir images using gimbal pitch")
        
        if gps_data.empty:
            raise ValueError("No nadir images found!")
        
        # Limit images if specified
        if self.max_images and len(gps_data) > self.max_images:
            indices = np.linspace(0, len(gps_data)-1, self.max_images, dtype=int)
            gps_data = gps_data.iloc[indices].copy()
            logger.info(f"Limited to {self.max_images} images")
        
        self.df = gps_data.reset_index(drop=True)
        self._calculate_gsd()
        return self.df
    
    def _calculate_gsd(self):
        """Calculate ground sample distance"""
        if 'altitude' in self.df.columns and 'focal_length_mm' in self.df.columns:
            sensor_width_mm = 6.3  # DJI typical
            image_width_pixels = 4000
            mean_altitude = self.df['altitude'].mean()
            mean_focal_length = self.df['focal_length_mm'].mean()
            
            if mean_focal_length > 0:
                self.ground_sample_distance = (mean_altitude * sensor_width_mm) / (mean_focal_length * image_width_pixels)
                logger.info(f"Calculated GSD: {self.ground_sample_distance:.3f} m/pixel")
    
    def calculate_mosaic_bounds(self) -> Dict[str, float]:
        """Calculate geographic bounds with proper padding"""
        if self.df is None:
            self.load_metadata()
        
        bounds = {
            'min_lat': self.df['latitude'].min(),
            'max_lat': self.df['latitude'].max(),
            'min_lon': self.df['longitude'].min(),
            'max_lon': self.df['longitude'].max()
        }
        
        # Add padding
        padding = self.ground_sample_distance * 1000 / 111000  # Convert to degrees
        bounds['min_lat'] -= padding
        bounds['max_lat'] += padding
        bounds['min_lon'] -= padding
        bounds['max_lon'] += padding
        
        self.mosaic_bounds = bounds
        return bounds
    
    def load_and_enhance_image(self, image_path: Path, target_size: Tuple[int, int] = None) -> Optional[np.ndarray]:
        """Load image with enhancement and color correction"""
        try:
            # Load image
            with Image.open(image_path) as img:
                if img.mode != 'RGB':
                    img = img.convert('RGB')
                
                # Resize if needed
                if target_size:
                    img = img.resize(target_size, Image.Resampling.LANCZOS)
                
                # Convert to numpy
                img_array = np.array(img)
                
                # Apply histogram equalization for better contrast
                img_array = self._enhance_image_quality(img_array)
                
                return img_array
                
        except Exception as e:
            logger.warning(f"Failed to load {image_path}: {e}")
            return None
    
    def _enhance_image_quality(self, img: np.ndarray) -> np.ndarray:
        """Apply quality enhancements to image with brightness correction"""
        # First, apply gamma correction to brighten dark images
        gamma = 1.2  # Brighten the image
        img_gamma = np.power(img / 255.0, 1.0 / gamma) * 255.0
        img_gamma = np.clip(img_gamma, 0, 255).astype(np.uint8)
        
        # Convert to LAB color space for better processing
        img_lab = cv2.cvtColor(img_gamma, cv2.COLOR_RGB2LAB)
        
        # Apply CLAHE to L channel for contrast enhancement (more aggressive)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        img_lab[:, :, 0] = clahe.apply(img_lab[:, :, 0])
        
        # Boost the L channel slightly for better brightness
        img_lab[:, :, 0] = np.clip(img_lab[:, :, 0] * 1.1, 0, 255).astype(np.uint8)
        
        # Convert back to RGB
        enhanced = cv2.cvtColor(img_lab, cv2.COLOR_LAB2RGB)
        
        # Apply histogram stretching for better dynamic range
        for channel in range(3):
            channel_data = enhanced[:, :, channel]
            # Stretch histogram to full range
            min_val, max_val = np.percentile(channel_data, [2, 98])
            if max_val > min_val:
                enhanced[:, :, channel] = np.clip(
                    255 * (channel_data - min_val) / (max_val - min_val), 0, 255
                )
        
        # Apply slight denoising (less aggressive to preserve brightness)
        enhanced = cv2.bilateralFilter(enhanced, 3, 30, 30)
        
        return enhanced.astype(np.uint8)
    
    def _match_histogram(self, source: np.ndarray, reference: np.ndarray) -> np.ndarray:
        """Match histogram of source image to reference"""
        matched = np.zeros_like(source)
        
        for channel in range(3):
            matched[:, :, channel] = exposure.match_histograms(
                source[:, :, channel], reference[:, :, channel]
            )
        
        return matched.astype(np.uint8)
    
    def gps_to_pixel_coords(self, lat: float, lon: float, mosaic_width: int, mosaic_height: int) -> Tuple[int, int]:
        """Convert GPS to pixel coordinates"""
        if self.mosaic_bounds is None:
            self.calculate_mosaic_bounds()
        
        lat_norm = (lat - self.mosaic_bounds['min_lat']) / (self.mosaic_bounds['max_lat'] - self.mosaic_bounds['min_lat'])
        lon_norm = (lon - self.mosaic_bounds['min_lon']) / (self.mosaic_bounds['max_lon'] - self.mosaic_bounds['min_lon'])
        
        x = int(lon_norm * mosaic_width)
        y = int((1 - lat_norm) * mosaic_height)
        
        return x, y
    
    def _create_feather_mask(self, img_shape: Tuple[int, int], feather_size: int = 50) -> np.ndarray:
        """Create feathered mask for seamless blending"""
        h, w = img_shape[:2]
        mask = np.ones((h, w), dtype=np.float32)
        
        # Create distance transform from edges
        mask[:feather_size, :] = np.linspace(0, 1, feather_size)[:, np.newaxis]
        mask[-feather_size:, :] = np.linspace(1, 0, feather_size)[:, np.newaxis]
        mask[:, :feather_size] = np.minimum(mask[:, :feather_size], np.linspace(0, 1, feather_size)[np.newaxis, :])
        mask[:, -feather_size:] = np.minimum(mask[:, -feather_size:], np.linspace(1, 0, feather_size)[np.newaxis, :])
        
        # Apply Gaussian smoothing for smoother transitions
        mask = cv2.GaussianBlur(mask, (21, 21), 0)
        
        return mask
    
    def _multiband_blend(self, img1: np.ndarray, img2: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """Advanced multiband blending for seamless transitions"""
        # Create Gaussian and Laplacian pyramids
        def build_gaussian_pyramid(img, levels=6):
            pyramid = [img.astype(np.float32)]
            for i in range(levels):
                img = cv2.pyrDown(img)
                pyramid.append(img)
            return pyramid
        
        def build_laplacian_pyramid(gaussian_pyramid):
            laplacian_pyramid = []
            for i in range(len(gaussian_pyramid) - 1):
                size = (gaussian_pyramid[i].shape[1], gaussian_pyramid[i].shape[0])
                expanded = cv2.pyrUp(gaussian_pyramid[i + 1], dstsize=size)
                laplacian = gaussian_pyramid[i] - expanded
                laplacian_pyramid.append(laplacian)
            laplacian_pyramid.append(gaussian_pyramid[-1])
            return laplacian_pyramid
        
        # Build pyramids for both images
        levels = min(6, int(np.log2(min(img1.shape[:2]))) - 2)
        
        # Resize images to same size if needed
        if img1.shape != img2.shape:
            h, w = min(img1.shape[0], img2.shape[0]), min(img1.shape[1], img2.shape[1])
            img1 = img1[:h, :w]
            img2 = img2[:h, :w]
            mask = cv2.resize(mask, (w, h))
        
        # Build pyramids
        gauss_pyr1 = build_gaussian_pyramid(img1, levels)
        gauss_pyr2 = build_gaussian_pyramid(img2, levels)
        lap_pyr1 = build_laplacian_pyramid(gauss_pyr1)
        lap_pyr2 = build_laplacian_pyramid(gauss_pyr2)
        
        # Build mask pyramid
        mask_pyr = build_gaussian_pyramid(mask[:, :, np.newaxis], levels)
        
        # Blend pyramids
        blended_pyr = []
        for i in range(levels + 1):
            if len(mask_pyr) > i:
                m = mask_pyr[i]
                if m.shape[:2] != lap_pyr1[i].shape[:2]:
                    m = cv2.resize(m, (lap_pyr1[i].shape[1], lap_pyr1[i].shape[0]))
                blended = lap_pyr1[i] * m + lap_pyr2[i] * (1 - m)
            else:
                blended = lap_pyr1[i] * 0.5 + lap_pyr2[i] * 0.5
            blended_pyr.append(blended)
        
        # Reconstruct image
        result = blended_pyr[-1]
        for i in range(levels - 1, -1, -1):
            size = (blended_pyr[i].shape[1], blended_pyr[i].shape[0])
            result = cv2.pyrUp(result, dstsize=size) + blended_pyr[i]
        
        return np.clip(result, 0, 255).astype(np.uint8)
    
    def create_professional_mosaic(self, output_size: Tuple[int, int] = (4000, 3000)) -> np.ndarray:
        """Create professional-quality mosaic with advanced blending"""
        if self.df is None:
            self.load_metadata()
        
        logger.info(f"Creating professional mosaic with {len(self.df)} images...")
        
        mosaic_width, mosaic_height = output_size
        mosaic = np.zeros((mosaic_height, mosaic_width, 3), dtype=np.float32)
        weight_map = np.zeros((mosaic_height, mosaic_width), dtype=np.float32)
        
        self.calculate_mosaic_bounds()
        
        # Load reference image for histogram matching
        reference_img = None
        
        # Process images
        successful_placements = 0
        
        for idx, row in self.df.iterrows():
            image_path = self.image_directory / row['filename']
            
            if not image_path.exists():
                continue
            
            # Load and enhance image
            img = self.load_and_enhance_image(image_path, target_size=(600, 450))
            if img is None:
                continue
            
            # Set first good image as reference for histogram matching
            if reference_img is None:
                reference_img = img.copy()
            else:
                # Match histogram to reference
                img = self._match_histogram(img, reference_img)
            
            # Get position
            lat, lon = row['latitude'], row['longitude']
            center_x, center_y = self.gps_to_pixel_coords(lat, lon, mosaic_width, mosaic_height)
            
            # Create feathered mask for blending
            feather_mask = self._create_feather_mask(img.shape, feather_size=30)
            
            # Place image with advanced blending
            self._place_image_professional(mosaic, weight_map, img, feather_mask, center_x, center_y)
            
            successful_placements += 1
            
            if idx % 10 == 0:
                logger.info(f"Processed {idx+1}/{len(self.df)} images")
                gc.collect()
        
        # Normalize and finalize
        valid_mask = weight_map > 0
        mosaic[valid_mask] = mosaic[valid_mask] / weight_map[valid_mask, np.newaxis]
        
        # Apply final enhancement
        mosaic = np.clip(mosaic, 0, 255).astype(np.uint8)
        mosaic = self._apply_final_enhancement(mosaic)
        
        logger.info(f"Successfully created mosaic with {successful_placements} images")
        return mosaic
    
    def _place_image_professional(self, mosaic: np.ndarray, weight_map: np.ndarray, 
                                img: np.ndarray, mask: np.ndarray, center_x: int, center_y: int):
        """Place image with professional blending techniques"""
        img_h, img_w = img.shape[:2]
        mosaic_h, mosaic_w = mosaic.shape[:2]
        
        # Calculate placement bounds
        start_x = max(0, center_x - img_w // 2)
        end_x = min(mosaic_w, start_x + img_w)
        start_y = max(0, center_y - img_h // 2)
        end_y = min(mosaic_h, start_y + img_h)
        
        # Calculate crop bounds
        img_start_x = max(0, img_w // 2 - center_x)
        img_end_x = img_start_x + (end_x - start_x)
        img_start_y = max(0, img_h // 2 - center_y)
        img_end_y = img_start_y + (end_y - start_y)
        
        if end_x > start_x and end_y > start_y:
            # Get regions
            mosaic_region = mosaic[start_y:end_y, start_x:end_x]
            weight_region = weight_map[start_y:end_y, start_x:end_x]
            
            target_h, target_w = mosaic_region.shape[:2]
            
            # Crop and resize image and mask
            img_crop = img[img_start_y:img_start_y + target_h, img_start_x:img_start_x + target_w]
            mask_crop = mask[img_start_y:img_start_y + target_h, img_start_x:img_start_x + target_w]
            
            if img_crop.shape[:2] != (target_h, target_w):
                img_crop = cv2.resize(img_crop, (target_w, target_h))
                mask_crop = cv2.resize(mask_crop, (target_w, target_h))
            
            # Convert to float for blending
            img_crop = img_crop.astype(np.float32)
            
            # Apply weighted blending
            mosaic_region += img_crop * mask_crop[:, :, np.newaxis]
            weight_region += mask_crop
    
    def _apply_final_enhancement(self, mosaic: np.ndarray) -> np.ndarray:
        """Apply final enhancement to the complete mosaic with brightness correction"""
        # Apply gamma correction to brighten the final mosaic
        gamma = 0.8  # Brighten (values < 1 brighten, > 1 darken)
        mosaic_gamma = np.power(mosaic / 255.0, gamma) * 255.0
        mosaic_gamma = np.clip(mosaic_gamma, 0, 255).astype(np.uint8)
        
        # Convert to LAB for better processing
        lab = cv2.cvtColor(mosaic_gamma, cv2.COLOR_RGB2LAB)
        
        # Enhance contrast in L channel (more aggressive)
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(16, 16))
        lab[:, :, 0] = clahe.apply(lab[:, :, 0])
        
        # Boost brightness in L channel
        lab[:, :, 0] = np.clip(lab[:, :, 0] * 1.15, 0, 255).astype(np.uint8)
        
        # Convert back
        enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        
        # Apply global histogram stretching
        for channel in range(3):
            channel_data = enhanced[:, :, channel]
            # Use more aggressive stretching
            min_val, max_val = np.percentile(channel_data[channel_data > 0], [1, 99])
            if max_val > min_val:
                enhanced[:, :, channel] = np.clip(
                    255 * (channel_data - min_val) / (max_val - min_val), 0, 255
                )
        
        # Apply subtle sharpening
        kernel = np.array([[-1,-1,-1], [-1,9,-1], [-1,-1,-1]])
        sharpened = cv2.filter2D(enhanced, -1, kernel * 0.15)
        enhanced = sharpened * 0.7 + enhanced * 0.3  # More sharpening
        
        # Final brightness boost if still too dark
        mean_brightness = np.mean(enhanced)
        if mean_brightness < 80:  # If still too dark
            brightness_boost = min(1.3, 120 / mean_brightness)
            enhanced = np.clip(enhanced * brightness_boost, 0, 255)
        
        return np.clip(enhanced, 0, 255).astype(np.uint8)
    
    def save_professional_mosaic(self, output_dir: str, project_name: str = "professional_mosaic") -> Dict[str, str]:
        """Generate and save professional-quality mosaic"""
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)
        
        # Create high-quality mosaic
        logger.info("Generating professional mosaic...")
        mosaic = self.create_professional_mosaic(output_size=(20000, 15000))
        
        # Save high-resolution TIFF
        high_res_path = output_path / f"{project_name}_professional.tiff"
        high_res_pil = Image.fromarray(mosaic)
        high_res_pil.save(high_res_path, format='TIFF', compression='lzw')
        logger.info(f"High-resolution mosaic saved: {high_res_path}")
        
        # Create and save preview
        preview_mosaic = self.create_professional_mosaic(output_size=(3000, 2250))
        preview_path = output_path / f"{project_name}_preview.png"
        preview_pil = Image.fromarray(preview_mosaic)
        preview_pil.save(preview_path, format='PNG', optimize=True)
        logger.info(f"Preview mosaic saved: {preview_path}")
        
        # Save web version
        web_path = output_path / f"{project_name}_web.jpg"
        preview_pil.save(web_path, format='JPEG', quality=90, optimize=True)
        logger.info(f"Web mosaic saved: {web_path}")
        
        return {
            'high_res': str(high_res_path),
            'preview': str(preview_path),
            'web': str(web_path)
        }

def main():
    """Example usage"""
    generator = ProfessionalMosaicGenerator(
        metadata_csv="image_metadata_with_xmp_corrected_gps_coordinates.csv",
        image_directory="path/to/images",
        max_images=100
    )
    
    try:
        generator.load_metadata()
        output_paths = generator.save_professional_mosaic(".", "satellite_quality")
        print(f"Professional mosaic created: {output_paths}")
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
