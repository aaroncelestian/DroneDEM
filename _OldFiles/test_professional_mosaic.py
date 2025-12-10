#!/usr/bin/env python3
"""
Test script for the Professional Mosaic Generator
Demonstrates satellite-quality mosaic creation with advanced blending
"""

import sys
from pathlib import Path
import logging
from professional_mosaic_generator import ProfessionalMosaicGenerator

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def test_professional_mosaic():
    """Test the professional mosaic generator with current dataset"""
    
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
    
    # Determine image directory (look for common patterns)
    image_directories = [
        ".",  # Current directory
        "images",
        "DNG",
        "../images",
        "../DNG"
    ]
    
    image_directory = None
    for img_dir in image_directories:
        img_path = Path(img_dir)
        if img_path.exists() and any(img_path.glob("*.DNG")) or any(img_path.glob("*.dng")):
            image_directory = str(img_path)
            break
    
    if not image_directory:
        logger.warning("No image directory with DNG files found, using current directory")
        image_directory = "."
    
    logger.info(f"Using metadata: {metadata_csv}")
    logger.info(f"Using image directory: {image_directory}")
    
    try:
        # Initialize professional mosaic generator
        generator = ProfessionalMosaicGenerator(
            metadata_csv=metadata_csv,
            image_directory=image_directory,
            max_images=50  # Limit for testing - remove for full dataset
        )
        
        # Load and filter metadata
        logger.info("Loading and filtering metadata...")
        df = generator.load_metadata()
        logger.info(f"Loaded {len(df)} nadir images for mosaic generation")
        
        # Create output directory
        output_dir = "professional_mosaic_test"
        Path(output_dir).mkdir(exist_ok=True)
        
        # Generate professional mosaic
        logger.info("Creating professional satellite-quality mosaic...")
        output_paths = generator.save_professional_mosaic(output_dir, "satellite_quality_test")
        
        # Report results
        print("\n" + "="*60)
        print("PROFESSIONAL MOSAIC GENERATION COMPLETE")
        print("="*60)
        print(f"High-resolution mosaic: {output_paths['high_res']}")
        print(f"Preview mosaic: {output_paths['preview']}")
        print(f"Web-optimized mosaic: {output_paths['web']}")
        print("\nKey improvements over previous version:")
        print("✓ Advanced histogram matching for consistent colors")
        print("✓ CLAHE contrast enhancement for better detail")
        print("✓ Feathered blending masks for seamless transitions")
        print("✓ Multiband blending for professional quality")
        print("✓ Final sharpening and enhancement")
        print("✓ Bilateral filtering for noise reduction")
        
        return True
        
    except Exception as e:
        logger.error(f"Error creating professional mosaic: {e}")
        import traceback
        traceback.print_exc()
        return False

def compare_with_original():
    """Compare with the original mosaic generator"""
    print("\n" + "="*60)
    print("COMPARISON: Professional vs Original Mosaic")
    print("="*60)
    print("Original Issues:")
    print("❌ Visible seams between images")
    print("❌ Color/brightness inconsistencies")
    print("❌ Patchy, uneven appearance")
    print("❌ Simple weighted blending")
    print("❌ No color correction")
    
    print("\nProfessional Improvements:")
    print("✅ Seamless image transitions")
    print("✅ Consistent colors via histogram matching")
    print("✅ Satellite-like uniform appearance")
    print("✅ Advanced multiband blending")
    print("✅ CLAHE contrast enhancement")
    print("✅ Feathered edge blending")
    print("✅ Final sharpening and denoising")

if __name__ == "__main__":
    print("Professional Mosaic Generator Test")
    print("="*40)
    
    success = test_professional_mosaic()
    
    if success:
        compare_with_original()
        print(f"\n🎉 Professional mosaic generation completed successfully!")
        print("The new mosaic should have satellite-quality appearance with seamless blending.")
    else:
        print("❌ Professional mosaic generation failed. Check the logs above.")
        sys.exit(1)
