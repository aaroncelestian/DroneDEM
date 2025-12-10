#!/usr/bin/env python3
"""
Debug script to test GPS positioning and image rotation fixes
"""

import sys
import logging
from pathlib import Path
import pandas as pd

# Add current directory to path for imports
sys.path.append(str(Path(__file__).parent))

from gps_image_overlay_visualizer import GPSImageOverlayVisualizer

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def test_gps_positioning():
    """Test the improved GPS positioning and rotation logic"""
    
    # Use the corrected metadata CSV
    metadata_csv = "/Users/aaroncelestian/Library/CloudStorage/Dropbox/Python/DroneDEM/image_metadata_with_xmp_corrected.csv"
    
    # Check if metadata file exists
    if not Path(metadata_csv).exists():
        logger.error(f"Metadata CSV not found: {metadata_csv}")
        return
    
    # Load and examine the metadata
    df = pd.read_csv(metadata_csv)
    logger.info(f"Loaded {len(df)} images from metadata")
    
    # Show sample of GPS coordinates and headings
    logger.info("\nSample GPS coordinates and headings:")
    sample_df = df.head(10)[['filename', 'latitude', 'longitude', 'flight_heading', 'gimbal_yaw_degree']]
    for _, row in sample_df.iterrows():
        logger.info(f"  {row['filename']}: lat={row['latitude']:.6f}, lon={row['longitude']:.6f}, heading={row['flight_heading']:.1f}°")
    
    # Create visualizer with image directory from metadata filepath
    logger.info("\nCreating GPS image overlay visualizer...")
    # Get image directory from first filepath in metadata
    first_filepath = df.iloc[0]['filepath']
    image_directory = str(Path(first_filepath).parent)
    logger.info(f"Using image directory: {image_directory}")
    
    visualizer = GPSImageOverlayVisualizer(metadata_csv=metadata_csv, image_directory=image_directory)
    
    # Test GPS coordinate validation
    logger.info("\nTesting GPS coordinate validation...")
    valid_coords = visualizer._validate_gps_coordinates(df)
    logger.info(f"Valid coordinates: {len(valid_coords)} out of {len(df)} total")
    
    # Test image rotation calculation
    logger.info("\nTesting image rotation calculations:")
    for i in range(min(5, len(df))):
        row = df.iloc[i]
        rotation = visualizer._calculate_image_rotation(row)
        logger.info(f"  {row['filename']}: flight_heading={row['flight_heading']:.1f}° → rotation={rotation:.1f}°")
    
    # Create test overlay map with fewer images for faster processing
    logger.info("\nCreating test overlay map...")
    output_dir = Path("gps_positioning_debug")
    output_dir.mkdir(exist_ok=True)
    
    try:
        overlay_path = visualizer.create_gps_image_overlay_map(
            output_path="positioning_debug_overlay.png",
            max_images=20,  # Limit for faster testing
            image_size=(80, 80),
            figsize=(16, 12),
            show_flight_path=True,
            output_dir=str(output_dir)
        )
        logger.info(f"Test overlay map created: {overlay_path}")
        
        # Create coverage map too
        coverage_path = visualizer.create_detailed_coverage_map(
            output_path="positioning_debug_coverage.png",
            coverage_radius_m=50,
            figsize=(14, 10)
        )
        logger.info(f"Test coverage map created: {coverage_path}")
        
    except Exception as e:
        logger.error(f"Error creating overlay map: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_gps_positioning()
