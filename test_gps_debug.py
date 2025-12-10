#!/usr/bin/env python3
"""
Test script to debug GPS mosaic alignment issues with enhanced logging
"""

import logging
import sys
from pathlib import Path
import pandas as pd
import numpy as np
from gps_feature_mosaic_stitcher import GPSFeatureMosaicStitcher
import utm

# Set up detailed logging
logging.basicConfig(
    level=logging.DEBUG,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler('gps_debug.log')
    ]
)

def main():
    """Run GPS mosaic generation with debug output"""
    
    # Project paths
    project_path = Path.cwd()
    metadata_path = project_path / "image_metadata_with_xmp_corrected_gps_coordinates.csv"
    image_directory = project_path / "assets"
    
    print(f"Project path: {project_path}")
    print(f"Metadata path: {metadata_path}")
    print(f"Image directory: {image_directory}")
    
    # Check if files exist
    if not metadata_path.exists():
        print(f"ERROR: Metadata file not found: {metadata_path}")
        return
    
    if not image_directory.exists():
        print(f"ERROR: Image directory not found: {image_directory}")
        return
    
    # Load metadata
    print("\n=== Loading Metadata ===")
    try:
        df = pd.read_csv(metadata_path)
        print(f"Loaded {len(df)} images from metadata")
        
        # Check required columns and convert GPS to UTM if needed
        required_cols = ['filename', 'latitude', 'longitude']
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            print(f"ERROR: Missing required columns: {missing_cols}")
            return
        
        # Convert GPS coordinates to UTM
        print("Converting GPS coordinates to UTM...")
        utm_coords = []
        for _, row in df.iterrows():
            try:
                utm_x, utm_y, zone_num, zone_letter = utm.from_latlon(row['latitude'], row['longitude'])
                utm_coords.append({'utm_x': utm_x, 'utm_y': utm_y, 'zone': f"{zone_num}{zone_letter}"})
            except Exception as e:
                print(f"ERROR converting GPS for {row['filename']}: {e}")
                utm_coords.append({'utm_x': np.nan, 'utm_y': np.nan, 'zone': 'unknown'})
        
        # Add UTM coordinates to dataframe
        utm_df = pd.DataFrame(utm_coords)
        df = pd.concat([df, utm_df], axis=1)
        
        # Add relative altitude if not present
        if 'relative_altitude' not in df.columns:
            if 'altitude' in df.columns:
                # Estimate ground level as minimum altitude
                ground_level = df['altitude'].min()
                df['relative_altitude'] = df['altitude'] - ground_level
                print(f"Estimated relative altitude (AGL) from MSL altitude (ground level: {ground_level:.1f}m)")
            else:
                df['relative_altitude'] = 80.0  # Default altitude
                print("Using default relative altitude of 80m")
        
        # Add flight heading if not present (use 0 for now)
        if 'flight_heading' not in df.columns:
            df['flight_heading'] = 0.0
            print("No flight heading data - using 0° (north-facing)")
        
        print(f"UTM Zone: {utm_df['zone'].iloc[0] if len(utm_df) > 0 else 'unknown'}")
        
        # Show metadata summary
        print(f"Available columns: {list(df.columns)}")
        print(f"UTM X range: {df['utm_x'].min():.1f} to {df['utm_x'].max():.1f}")
        print(f"UTM Y range: {df['utm_y'].min():.1f} to {df['utm_y'].max():.1f}")
        
        if 'flight_heading' in df.columns:
            print(f"Flight heading range: {df['flight_heading'].min():.1f}° to {df['flight_heading'].max():.1f}°")
        
        if 'relative_altitude' in df.columns:
            print(f"Altitude range: {df['relative_altitude'].min():.1f}m to {df['relative_altitude'].max():.1f}m")
        
    except Exception as e:
        print(f"ERROR loading metadata: {e}")
        return
    
    # Use subset for debugging (first 20 images)
    debug_count = min(20, len(df))
    df_subset = df.head(debug_count).copy()
    print(f"\nUsing subset of {debug_count} images for debugging")
    
    # Initialize GPS mosaic stitcher
    print("\n=== Initializing GPS Mosaic Stitcher ===")
    try:
        stitcher = GPSFeatureMosaicStitcher(
            metadata_csv=str(metadata_path),
            image_directory=str(image_directory),
            feature_matches_json=None  # No feature matches for pure GPS test
        )
        
        # Override dataframe with subset
        stitcher.df = df_subset
        
        print("GPS Mosaic Stitcher initialized successfully")
        
    except Exception as e:
        print(f"ERROR initializing stitcher: {e}")
        return
    
    # Generate mosaic with debug output
    print("\n=== Generating GPS Mosaic ===")
    try:
        output_path = project_path / "gps_debug_mosaic.png"
        
        # Load metadata and feature matches
        stitcher.load_metadata()
        stitcher.load_feature_matches()
        
        # Calculate initial positions (this will trigger our GPS analysis)
        stitcher.calculate_initial_positions()
        
        # Generate mosaic using the correct method
        result = stitcher.save_mosaic(
            output_path=str(output_path),
            mosaic_size=(4000, 3000)  # Smaller for faster debugging
        )
        
        if result:
            print(f"\nMosaic generated successfully: {output_path}")
            print("Check the log output above for GPS accuracy analysis")
        else:
            print("ERROR: Mosaic generation failed")
            
    except Exception as e:
        print(f"ERROR during mosaic generation: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
