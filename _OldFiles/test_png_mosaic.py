#!/usr/bin/env python3
"""
Test PNG mosaic generation with minimal processing
Focus on preserving original image quality
"""

import sys
from pathlib import Path
import logging
from image_mosaic_generator import AdvancedImageMosaicGenerator

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def test_png_mosaic():
    """Test PNG mosaic with minimal processing"""
    
    # Use the existing metadata file
    metadata_csv = "image_metadata_with_xmp_corrected_gps_coordinates.csv"
    
    # Check if metadata file exists
    if not Path(metadata_csv).exists():
        # Try alternative names
        alternatives = [
            "image_metadata_with_xmp_corrected.csv",
            "image_metadata_with_xmp.csv", 
            "image_metadata.csv"
        ]
        
        for alt in alternatives:
            if Path(alt).exists():
                metadata_csv = alt
                break
        else:
            logger.error("No metadata CSV file found!")
            return False
    
    # Use current directory for images
    image_directory = "."
    
    logger.info(f"Using metadata: {metadata_csv}")
    logger.info(f"Using image directory: {image_directory}")
    
    try:
        # Initialize generator with minimal processing
        generator = AdvancedImageMosaicGenerator(
            metadata_csv=metadata_csv,
            image_directory=image_directory,
            max_images=50,  # Limit for testing
            high_res_scale=1.0  # No scaling for test
        )
        
        # Load and filter metadata
        logger.info("Loading metadata...")
        df = generator.load_metadata()
        logger.info(f"Loaded {len(df)} nadir images")
        
        # Create output directory
        output_dir = "png_test"
        Path(output_dir).mkdir(exist_ok=True)
        
        # Create just the preview PNG (2000x1500)
        logger.info("Creating PNG preview mosaic with minimal processing...")
        preview_mosaic = generator.create_advanced_mosaic(
            output_size=(2000, 1500), 
            use_orientation=True
        )
        
        # Save PNG
        from PIL import Image
        preview_path = Path(output_dir) / "test_preview.png"
        preview_pil = Image.fromarray(preview_mosaic)
        preview_pil.save(preview_path, format='PNG', optimize=True)
        
        print("\n" + "="*50)
        print("PNG MOSAIC TEST COMPLETE")
        print("="*50)
        print(f"Preview PNG saved: {preview_path}")
        print(f"Image size: {preview_mosaic.shape[1]} x {preview_mosaic.shape[0]} pixels")
        print(f"Processing: Minimal (preserves original quality)")
        
        return True
        
    except Exception as e:
        logger.error(f"Error creating PNG mosaic: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    print("PNG Mosaic Quality Test")
    print("="*30)
    
    success = test_png_mosaic()
    
    if success:
        print(f"\n✅ PNG mosaic test completed successfully!")
        print("Check the png_test/test_preview.png file for quality.")
    else:
        print("❌ PNG mosaic test failed.")
        sys.exit(1)
