#!/usr/bin/env python3
"""
Simple Raw Mosaic Generator - No Image Processing
Preserves original image quality without any enhancements
"""

import cv2
import numpy as np
import pandas as pd
from pathlib import Path
from PIL import Image
import logging
from typing import Tuple, Optional

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class SimpleRawMosaic:
    """Simple mosaic generator with zero image processing"""
    
    def __init__(self, metadata_csv: str, image_directory: str, max_images: int = 50):
        self.metadata_csv = metadata_csv
        self.image_directory = Path(image_directory)
        self.max_images = max_images
        self.df = None
        self.mosaic_bounds = None
    
    def load_metadata(self):
        """Load metadata without any filtering"""
        logger.info("Loading metadata...")
        self.df = pd.read_csv(self.metadata_csv)
        
        # Only filter for valid GPS
        gps_data = self.df.dropna(subset=['latitude', 'longitude']).copy()
        
        if self.max_images and len(gps_data) > self.max_images:
            indices = np.linspace(0, len(gps_data)-1, self.max_images, dtype=int)
            gps_data = gps_data.iloc[indices].copy()
        
        self.df = gps_data.reset_index(drop=True)
        logger.info(f"Loaded {len(self.df)} images")
        return self.df
    
    def calculate_bounds(self):
        """Calculate geographic bounds"""
        bounds = {
            'min_lat': self.df['latitude'].min(),
            'max_lat': self.df['latitude'].max(),
            'min_lon': self.df['longitude'].min(),
            'max_lon': self.df['longitude'].max()
        }
        
        # Add small padding
        padding = 0.001
        bounds['min_lat'] -= padding
        bounds['max_lat'] += padding
        bounds['min_lon'] -= padding
        bounds['max_lon'] += padding
        
        self.mosaic_bounds = bounds
        return bounds
    
    def gps_to_pixel(self, lat: float, lon: float, width: int, height: int) -> Tuple[int, int]:
        """Convert GPS to pixel coordinates"""
        lat_norm = (lat - self.mosaic_bounds['min_lat']) / (self.mosaic_bounds['max_lat'] - self.mosaic_bounds['min_lat'])
        lon_norm = (lon - self.mosaic_bounds['min_lon']) / (self.mosaic_bounds['max_lon'] - self.mosaic_bounds['min_lon'])
        
        x = int(lon_norm * width)
        y = int((1 - lat_norm) * height)
        
        return x, y
    
    def load_raw_image(self, image_path: Path, target_size: Tuple[int, int] = (400, 300)) -> Optional[np.ndarray]:
        """Load image with ZERO processing - preserve original quality"""
        try:
            with Image.open(image_path) as img:
                if img.mode != 'RGB':
                    img = img.convert('RGB')
                
                # Only resize - no other processing
                if target_size:
                    img = img.resize(target_size, Image.Resampling.LANCZOS)
                
                # Return raw numpy array
                return np.array(img, dtype=np.uint8)
                
        except Exception as e:
            logger.warning(f"Failed to load {image_path}: {e}")
            return None
    
    def create_raw_mosaic(self, output_size: Tuple[int, int] = (2000, 1500)) -> np.ndarray:
        """Create mosaic with raw image placement - no blending artifacts"""
        if self.df is None:
            self.load_metadata()
        
        logger.info(f"Creating raw mosaic with {len(self.df)} images...")
        
        width, height = output_size
        mosaic = np.zeros((height, width, 3), dtype=np.uint8)
        
        self.calculate_bounds()
        
        placed_count = 0
        
        for i, row in self.df.iterrows():
            if i >= self.max_images:
                break
                
            filename = row['filename']
            image_path = Path(self.image_directory) / filename
            
            if not image_path.exists():
                logger.warning(f"Image not found: {image_path}")
                continue
            
            # Load raw image
            img = self.load_raw_image(image_path)
            if img is None:
                continue
            
            # Get position
            center_x, center_y = self.gps_to_pixel(row['latitude'], row['longitude'], width, height)
            
            # Place image on mosaic (simple center placement)
            img_h, img_w = img.shape[:2]
            
            # Calculate placement bounds
            start_x = max(0, center_x - img_w // 2)
            end_x = min(width, center_x + img_w // 2)
            start_y = max(0, center_y - img_h // 2)
            end_y = min(height, center_y + img_h // 2)
            
            # Calculate actual dimensions that will fit
            actual_w = end_x - start_x
            actual_h = end_y - start_y
            
            if actual_w > 0 and actual_h > 0:
                # Crop image to fit the available space
                img_start_x = max(0, (img_w - actual_w) // 2)
                img_start_y = max(0, (img_h - actual_h) // 2)
                img_crop = img[img_start_y:img_start_y + actual_h, img_start_x:img_start_x + actual_w]
                
                # Direct placement - no blending
                mosaic[start_y:end_y, start_x:end_x] = img_crop
                placed_count += 1
        
        logger.info(f"Placed {placed_count} images")
        return mosaic
    
    def save_raw_mosaic(self, output_dir: str = "raw_mosaic_test") -> str:
        """Save raw mosaic"""
        Path(output_dir).mkdir(exist_ok=True)
        
        mosaic = self.create_raw_mosaic()
        
        output_path = Path(output_dir) / "raw_mosaic.png"
        mosaic_pil = Image.fromarray(mosaic)
        mosaic_pil.save(output_path, format='PNG')
        
        logger.info(f"Raw mosaic saved: {output_path}")
        return str(output_path)

def main():
    """Test raw mosaic generation"""
    # Try multiple possible image directories
    possible_dirs = [
        "/Users/aaroncelestian/Library/CloudStorage/Dropbox/Data/Drone/DJI_002",
        "/Users/aaroncelestian/Library/CloudStorage/Dropbox/Data/Drone/DJI_002/eldorado bar",
        ".",
        "../images",
        "images"
    ]
    
    image_dir = "."
    for dir_path in possible_dirs:
        if Path(dir_path).exists():
            # Check if it contains DNG files
            if any(Path(dir_path).glob("*.DNG")) or any(Path(dir_path).glob("*.dng")):
                image_dir = dir_path
                print(f"Found images in: {image_dir}")
                break
    
    generator = SimpleRawMosaic(
        metadata_csv="image_metadata_with_xmp_corrected_gps_coordinates.csv",
        image_directory=image_dir,
        max_images=None  # Use all available images
    )
    
    try:
        output_path = generator.save_raw_mosaic()
        print(f"✅ Raw mosaic created: {output_path}")
        print("This preserves original image quality with zero processing.")
    except Exception as e:
        print(f"❌ Error: {e}")

if __name__ == "__main__":
    main()
