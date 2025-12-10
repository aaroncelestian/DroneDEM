#!/usr/bin/env python3
"""
Test script for improved GPS-based mosaic generation
"""

from improved_mosaic_generator import ImprovedMosaicGenerator
from pathlib import Path
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def main():
    """Test the improved mosaic generator"""
    
    # Paths
    metadata_csv = "image_metadata_with_xmp_corrected_gps_coordinates.csv"
    image_directory = "/Users/aaroncelestian/Library/CloudStorage/Dropbox/Data/Drone/DJI_002"
    output_dir = "improved_mosaic_test"
    
    # Create output directory
    Path(output_dir).mkdir(exist_ok=True)
    
    try:
        logger.info("Initializing improved mosaic generator...")
        
        # Initialize generator with limited images for testing
        generator = ImprovedMosaicGenerator(
            metadata_csv=metadata_csv,
            image_directory=image_directory,
            max_images=100  # Test with 100 images
        )
        
        logger.info("Loading metadata...")
        df = generator.load_metadata()
        logger.info(f"Loaded {len(df)} nadir images")
        
        logger.info("Creating improved mosaic...")
        
        # Create and save mosaic
        output_path = Path(output_dir) / "improved_mosaic_test.png"
        mosaic_path = generator.save_improved_mosaic(str(output_path), (3000, 2250))
        logger.info(f"Improved mosaic saved: {mosaic_path}")
        
        # Also create a smaller preview version
        preview_path = Path(output_dir) / "improved_mosaic_preview.png"
        generator.save_improved_mosaic(str(preview_path), (1500, 1125))
        logger.info(f"Preview mosaic saved: {preview_path}")
        
        logger.info("Improved mosaic generation completed successfully!")
        
    except Exception as e:
        logger.error(f"Error in improved mosaic generation: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
