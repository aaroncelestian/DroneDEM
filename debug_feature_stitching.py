#!/usr/bin/env python3
"""
Debug script to analyze feature stitching transformation issues
"""

import cv2
import numpy as np
import pandas as pd
import json
from pathlib import Path
import logging
from PIL import Image
import matplotlib.pyplot as plt

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)

def analyze_homography_scales():
    """Analyze the scale of homography transformations"""
    
    base_dir = Path("/Users/aaroncelestian/Library/CloudStorage/Dropbox/Python/DroneDEM")
    
    # Load feature matches
    with open(base_dir / "feature_matching/feature_matches.json", 'r') as f:
        feature_matches = json.load(f)
    
    logger.info("Analyzing homography transformations...")
    
    scales = []
    valid_homographies = 0
    
    for match_key, match_data in list(feature_matches.items())[:20]:  # Sample first 20
        matches = match_data.get('matches', [])
        if len(matches) < 8:
            continue
        
        # Extract point correspondences
        pts1 = np.array([[m['pt1'][0], m['pt1'][1]] for m in matches], dtype=np.float32)
        pts2 = np.array([[m['pt2'][0], m['pt2'][1]] for m in matches], dtype=np.float32)
        
        try:
            # Calculate homography
            homography, mask = cv2.findHomography(
                pts2, pts1,
                cv2.RANSAC,
                ransacReprojThreshold=5.0,
                confidence=0.99
            )
            
            if homography is not None:
                # Analyze scale by transforming unit vectors
                unit_x = np.array([[1, 0, 1]]).T
                unit_y = np.array([[0, 1, 1]]).T
                
                transformed_x = homography @ unit_x
                transformed_y = homography @ unit_y
                
                # Normalize by homogeneous coordinate
                transformed_x = transformed_x[:2] / transformed_x[2]
                transformed_y = transformed_y[:2] / transformed_y[2]
                
                # Calculate scales
                scale_x = np.linalg.norm(transformed_x)
                scale_y = np.linalg.norm(transformed_y)
                avg_scale = (scale_x + scale_y) / 2
                
                scales.append(avg_scale)
                valid_homographies += 1
                
                logger.info(f"Match {match_key[:20]}... - Scale: {avg_scale:.2f}")
                
        except Exception as e:
            logger.warning(f"Failed to process {match_key}: {e}")
    
    if scales:
        logger.info(f"Homography scale analysis:")
        logger.info(f"  Valid homographies: {valid_homographies}")
        logger.info(f"  Scale range: {min(scales):.2f} to {max(scales):.2f}")
        logger.info(f"  Average scale: {np.mean(scales):.2f}")
        logger.info(f"  Scale std dev: {np.std(scales):.2f}")
        
        # Check for extreme scales
        extreme_scales = [s for s in scales if s > 100 or s < 0.01]
        if extreme_scales:
            logger.warning(f"Found {len(extreme_scales)} extreme scales: {extreme_scales}")

def create_simple_sequential_stitcher():
    """Create a simple sequential stitcher without complex transformations"""
    
    base_dir = Path("/Users/aaroncelestian/Library/CloudStorage/Dropbox/Python/DroneDEM")
    image_dir = Path("/Users/aaroncelestian/Library/CloudStorage/Dropbox/Data/Drone/DJI_002")
    
    # Load metadata
    df = pd.read_csv(base_dir / "image_metadata_with_xmp_corrected.csv")
    
    # Filter for nadir images
    if 'gimbal_pitch_degree' in df.columns:
        nadir_mask = (df['gimbal_pitch_degree'].notna() & 
                     (df['gimbal_pitch_degree'] >= -95) & 
                     (df['gimbal_pitch_degree'] <= -85))
        df = df[nadir_mask].copy()
    
    # Sort by timestamp and take first few
    if 'timestamp' in df.columns:
        df = df.sort_values('timestamp')
    
    df = df.head(10)  # Start with just 10 images
    
    logger.info(f"Creating simple sequential mosaic with {len(df)} images...")
    
    # Load feature matches
    with open(base_dir / "feature_matching/feature_matches.json", 'r') as f:
        feature_matches = json.load(f)
    
    # Create mosaic canvas
    canvas_width, canvas_height = 8000, 6000
    mosaic = np.zeros((canvas_height, canvas_width, 3), dtype=np.float32)
    weight_map = np.zeros((canvas_height, canvas_width), dtype=np.float32)
    
    # Load first image as reference
    first_filename = df.iloc[0]['filename']
    first_img_path = image_dir / first_filename
    
    if not first_img_path.exists():
        first_img_path = image_dir / f"{first_filename}.DNG"
    
    if first_img_path.exists():
        with Image.open(first_img_path) as img:
            if img.mode != 'RGB':
                img = img.convert('RGB')
            # Resize to reasonable size
            img = img.resize((1200, 900), Image.Resampling.LANCZOS)
            first_img = np.array(img)
        
        # Place first image in center
        img_h, img_w = first_img.shape[:2]
        start_x = (canvas_width - img_w) // 2
        start_y = (canvas_height - img_h) // 2
        
        mosaic[start_y:start_y+img_h, start_x:start_x+img_w] = first_img.astype(np.float32)
        weight_map[start_y:start_y+img_h, start_x:start_x+img_w] = 1.0
        
        logger.info(f"Placed reference image: {first_filename}")
        
        # Try to place one adjacent image using simple translation
        for i in range(1, min(3, len(df))):  # Just try 2 more images
            next_filename = df.iloc[i]['filename']
            
            # Find feature match between first and next image
            match_key = None
            for key, match_data in feature_matches.items():
                if ((match_data['image1'] == first_filename.replace('.DNG', '') and 
                     match_data['image2'] == next_filename.replace('.DNG', '')) or
                    (match_data['image2'] == first_filename.replace('.DNG', '') and 
                     match_data['image1'] == next_filename.replace('.DNG', ''))):
                    match_key = key
                    break
            
            if match_key:
                matches = feature_matches[match_key]['matches']
                if len(matches) > 20:
                    # Calculate simple translation offset
                    pts1 = np.array([[m['pt1'][0], m['pt1'][1]] for m in matches])
                    pts2 = np.array([[m['pt2'][0], m['pt2'][1]] for m in matches])
                    
                    # Use median offset
                    offset = np.median(pts2 - pts1, axis=0)
                    
                    # Load next image
                    next_img_path = image_dir / next_filename
                    if not next_img_path.exists():
                        next_img_path = image_dir / f"{next_filename}.DNG"
                    
                    if next_img_path.exists():
                        with Image.open(next_img_path) as img:
                            if img.mode != 'RGB':
                                img = img.convert('RGB')
                            img = img.resize((1200, 900), Image.Resampling.LANCZOS)
                            next_img = np.array(img)
                        
                        # Place with simple offset
                        offset_x = int(offset[0] * 0.3)  # Scale down offset
                        offset_y = int(offset[1] * 0.3)
                        
                        place_x = start_x + offset_x
                        place_y = start_y + offset_y
                        
                        # Ensure within bounds
                        place_x = max(0, min(place_x, canvas_width - img_w))
                        place_y = max(0, min(place_y, canvas_height - img_h))
                        
                        # Simple overlay
                        end_x = min(place_x + img_w, canvas_width)
                        end_y = min(place_y + img_h, canvas_height)
                        
                        if end_x > place_x and end_y > place_y:
                            region_w = end_x - place_x
                            region_h = end_y - place_y
                            
                            mosaic[place_y:end_y, place_x:end_x] = next_img[:region_h, :region_w].astype(np.float32)
                            weight_map[place_y:end_y, place_x:end_x] = 1.0
                            
                            logger.info(f"Placed image {i+1}: {next_filename} at offset ({offset_x}, {offset_y})")
    
    # Normalize and save
    valid_mask = weight_map > 0
    mosaic[valid_mask] = mosaic[valid_mask] / weight_map[valid_mask, np.newaxis]
    mosaic = np.clip(mosaic, 0, 255).astype(np.uint8)
    
    # Save result
    output_path = "simple_sequential_mosaic.png"
    mosaic_pil = Image.fromarray(mosaic)
    mosaic_pil.save(output_path, format='PNG')
    
    logger.info(f"Simple sequential mosaic saved: {output_path}")
    return output_path

if __name__ == "__main__":
    print("🔍 Debugging Feature Stitching Issues")
    print("=" * 50)
    
    print("\n1. Analyzing homography scales...")
    analyze_homography_scales()
    
    print("\n2. Creating simple sequential mosaic...")
    create_simple_sequential_stitcher()
