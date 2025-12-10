#!/usr/bin/env python3
"""
Simple GPS-based mosaic generator
Minimal, working implementation without complexity
"""

import pandas as pd
import numpy as np
from PIL import Image
import cv2
from pathlib import Path
import utm
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class SimpleGPSMosaic:
    def __init__(self, metadata_csv, image_directory, gsd_correction_factor=1.0):
        self.metadata_csv = Path(metadata_csv)
        self.image_directory = Path(image_directory)
        self.gsd_correction_factor = gsd_correction_factor
        
    def create_mosaic(self, output_path, max_images=100, target_size=(8000, 6000)):
        """Create simple GPS-based mosaic"""
        logger.info(f"Creating simple GPS mosaic with max {max_images} images")
        
        # Load metadata
        df = pd.read_csv(self.metadata_csv)
        
        # Filter for nadir images only (gimbal pitch close to -90 degrees)
        if 'gimbal_pitch_degree' in df.columns:
            nadir_threshold = 5.0  # degrees deviation from -90
            nadir_mask = abs(df['gimbal_pitch_degree'] + 90) <= nadir_threshold
            df = df[nadir_mask].copy()
            logger.info(f"Filtered to {len(df)} nadir images (±{nadir_threshold}° from -90°)")
        elif 'nadir_image' in df.columns:
            df = df[df['nadir_image'] == True].copy()
            logger.info(f"Filtered to {len(df)} nadir images using nadir_image column")
        else:
            logger.info("No gimbal pitch data - assuming all images are nadir")
        
        if len(df) > max_images:
            df = df.head(max_images)
        
        # Calculate GSD
        if 'relative_altitude' in df.columns:
            avg_altitude = df['relative_altitude'].mean()
        else:
            avg_altitude = 80.0  # Default
            
        gsd = (avg_altitude * 9.6) / (6.72 * 4000) * self.gsd_correction_factor
        logger.info(f"Using GSD: {gsd:.4f} m/px (altitude: {avg_altitude:.1f}m, correction: {self.gsd_correction_factor:.3f})")
        
        # Convert GPS to UTM
        utm_coords = []
        for _, row in df.iterrows():
            utm_coord = utm.from_latlon(row['latitude'], row['longitude'])
            utm_coords.append((utm_coord[0], utm_coord[1]))
        
        utm_coords = np.array(utm_coords)
        
        # Calculate bounds
        min_x, min_y = utm_coords.min(axis=0)
        max_x, max_y = utm_coords.max(axis=0)
        
        # Calculate reasonable mosaic size with better overlap
        survey_width = max_x - min_x
        survey_height = max_y - min_y
        
        # Use target size but maintain aspect ratio
        aspect_ratio = survey_width / survey_height
        if aspect_ratio > target_size[0] / target_size[1]:
            mosaic_width = target_size[0]
            mosaic_height = int(target_size[0] / aspect_ratio)
        else:
            mosaic_height = target_size[1]
            mosaic_width = int(target_size[1] * aspect_ratio)
            
        # Increase mosaic size by 20% to allow for better image overlap
        mosaic_width = int(mosaic_width * 1.2)
        mosaic_height = int(mosaic_height * 1.2)
            
        logger.info(f"Survey area: {survey_width:.1f}m x {survey_height:.1f}m")
        logger.info(f"Mosaic size: {mosaic_width} x {mosaic_height} pixels")
        
        # Create mosaic canvas
        mosaic = np.zeros((mosaic_height, mosaic_width, 3), dtype=np.uint8)
        
        # Scale factors
        scale_x = mosaic_width / survey_width
        scale_y = mosaic_height / survey_height
        
        # Image size in pixels - increased for better overlap and detail
        img_size = 600  # Increased from 400 for better coverage
        
        count = 0
        for i, (_, row) in enumerate(df.iterrows()):
            # Load image
            img_path = self.image_directory / row['filename']
            if not img_path.exists():
                continue
                
            try:
                with Image.open(img_path) as img:
                    # Resize image
                    img = img.convert('RGB')
                    img = img.resize((img_size, int(img_size * 0.75)), Image.Resampling.LANCZOS)
                    img_array = np.array(img)
                    
                    # Calculate position
                    utm_x, utm_y = utm_coords[i]
                    pixel_x = int((utm_x - min_x) * scale_x)
                    pixel_y = int((max_y - utm_y) * scale_y)  # Flip Y
                    
                    # Place image (simple overlay)
                    h, w = img_array.shape[:2]
                    x1 = max(0, pixel_x - w//2)
                    y1 = max(0, pixel_y - h//2)
                    x2 = min(mosaic_width, x1 + w)
                    y2 = min(mosaic_height, y1 + h)
                    
                    if x2 > x1 and y2 > y1:
                        # Crop image to fit
                        img_x1 = max(0, w//2 - pixel_x)
                        img_y1 = max(0, h//2 - pixel_y)
                        img_x2 = img_x1 + (x2 - x1)
                        img_y2 = img_y1 + (y2 - y1)
                        
                        if img_x2 <= w and img_y2 <= h:
                            mosaic[y1:y2, x1:x2] = img_array[img_y1:img_y2, img_x1:img_x2]
                            count += 1
                            
                            if count % 50 == 0:
                                logger.info(f"Placed {count} images...")
                                
            except Exception as e:
                logger.warning(f"Failed to load {img_path}: {e}")
                continue
        
        logger.info(f"Mosaic completed: {count} images placed")
        
        # Save mosaic
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Save as PNG
        png_path = output_path.with_suffix('.png')
        Image.fromarray(mosaic).save(png_path, 'PNG', optimize=True)
        logger.info(f"Mosaic saved: {png_path}")
        
        return str(png_path)

def main():
    """Test the simple mosaic generator"""
    # Find metadata and images
    metadata_files = [
        "image_metadata.csv",
        "image_metadata_with_xmp_corrected.csv"
    ]
    
    metadata_csv = None
    for f in metadata_files:
        if Path(f).exists():
            metadata_csv = f
            break
    
    if not metadata_csv:
        print("No metadata file found")
        return
        
    # Find image directory
    image_dirs = [
        Path("/Users/aaroncelestian/Library/CloudStorage/Dropbox/Data/Drone/DJI_002/Flight1"),
        Path(".")
    ]
    
    image_directory = None
    for d in image_dirs:
        if d.exists() and any(d.glob("*.DNG")):
            image_directory = d
            break
    
    if not image_directory:
        print("No image directory found")
        return
        
    print(f"Using metadata: {metadata_csv}")
    print(f"Using images: {image_directory}")
    
    # Create mosaic
    generator = SimpleGPSMosaic(metadata_csv, image_directory, gsd_correction_factor=1.104)
    output_path = "simple_gps_mosaic.png"
    
    try:
        result = generator.create_mosaic(output_path, max_images=200)
        print(f"✅ Simple mosaic created: {result}")
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
