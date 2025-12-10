#!/usr/bin/env python3
"""
Test script for the Advanced Image Mosaic Generator
Demonstrates the improved mosaic generation with nadir filtering and orientation correction
"""

import sys
from pathlib import Path
import pandas as pd

# Add the current directory to Python path
sys.path.append(str(Path(__file__).parent))

from image_mosaic_generator import AdvancedImageMosaicGenerator

def test_advanced_mosaic():
    """Test the advanced mosaic generation"""
    
    # Configuration
    metadata_csv = "image_metadata_with_xmp_corrected.csv"
    image_directory = "/Users/aaroncelestian/Library/CloudStorage/Dropbox/Data/Drone/DJI_002"
    output_dir = "advanced_mosaic_test"
    
    print("=== Advanced Mosaic Generator Test ===")
    print(f"Metadata file: {metadata_csv}")
    print(f"Image directory: {image_directory}")
    print(f"Output directory: {output_dir}")
    print()
    
    try:
        # Initialize advanced mosaic generator
        generator = AdvancedImageMosaicGenerator(
            metadata_csv=metadata_csv,
            image_directory=image_directory,
            max_images=50,  # Limit for testing
            high_res_scale=3.0
        )
        
        # Load and filter metadata
        print("Loading and filtering metadata...")
        df = generator.load_metadata()
        print(f"✓ Loaded {len(df)} nadir images")
        
        # Check what columns are available
        print(f"Available columns: {list(df.columns)}")
        
        # Check for nadir filtering
        if 'gimbal_pitch_degree' in df.columns:
            pitch_values = df['gimbal_pitch_degree'].unique()
            print(f"Gimbal pitch values: {pitch_values}")
        
        # Check for heading data
        if 'flight_heading' in df.columns:
            heading_range = (df['flight_heading'].min(), df['flight_heading'].max())
            print(f"Flight heading range: {heading_range[0]:.1f}° to {heading_range[1]:.1f}°")
        
        # Create output directory
        Path(output_dir).mkdir(exist_ok=True)
        
        # Generate mosaics
        print("\nGenerating high-resolution and preview mosaics...")
        output_paths = generator.save_mosaics(output_dir, "drone_survey_test")
        
        print(f"\n✓ Mosaic generation completed!")
        print(f"High-resolution mosaic: {output_paths['high_res']}")
        print(f"Preview mosaic: {output_paths['preview']}")
        print(f"Web-optimized mosaic: {output_paths['web']}")
        
        # Generate report
        report_path = generator.generate_mosaic_report(output_dir)
        print(f"Report: {report_path}")
        
        # Test single advanced mosaic creation
        print("\nTesting single advanced mosaic creation...")
        mosaic = generator.create_advanced_mosaic(output_size=(1600, 1200), use_orientation=True)
        print(f"✓ Created advanced mosaic with shape: {mosaic.shape}")
        
        # Save test mosaic
        from PIL import Image
        test_mosaic_path = Path(output_dir) / "test_advanced_mosaic.png"
        Image.fromarray(mosaic).save(test_mosaic_path)
        print(f"✓ Test mosaic saved: {test_mosaic_path}")
        
    except Exception as e:
        print(f"❌ Error during mosaic generation: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    return True

def check_dependencies():
    """Check if all required dependencies are available"""
    print("Checking dependencies...")
    
    try:
        import cv2
        print(f"✓ OpenCV: {cv2.__version__}")
    except ImportError:
        print("❌ OpenCV not available")
        return False
    
    try:
        import numpy as np
        print(f"✓ NumPy: {np.__version__}")
    except ImportError:
        print("❌ NumPy not available")
        return False
    
    try:
        import pandas as pd
        print(f"✓ Pandas: {pd.__version__}")
    except ImportError:
        print("❌ Pandas not available")
        return False
    
    try:
        import PIL
        print(f"✓ PIL: {PIL.__version__}")
    except ImportError:
        print("❌ PIL not available")
        return False
    
    try:
        import matplotlib
        print(f"✓ Matplotlib: {matplotlib.__version__}")
    except ImportError:
        print("❌ Matplotlib not available")
        return False
    
    try:
        import scipy
        print(f"✓ SciPy: {scipy.__version__}")
    except ImportError:
        print("❌ SciPy not available - some features may be limited")
    
    try:
        import sklearn
        print(f"✓ Scikit-learn: {sklearn.__version__}")
    except ImportError:
        print("❌ Scikit-learn not available - some features may be limited")
    
    print()
    return True

if __name__ == "__main__":
    print("Advanced Image Mosaic Generator Test")
    print("=" * 50)
    
    # Check dependencies
    if not check_dependencies():
        print("❌ Missing required dependencies")
        sys.exit(1)
    
    # Run test
    success = test_advanced_mosaic()
    
    if success:
        print("\n🎉 Advanced mosaic generation test completed successfully!")
        print("\nKey improvements implemented:")
        print("✓ Nadir image filtering using gimbal pitch data")
        print("✓ Drone heading correction for proper orientation")
        print("✓ Advanced weighted blending for seamless overlaps")
        print("✓ High-resolution and preview output options")
        print("✓ Improved image footprint calculation")
        print("✓ Better gap handling with proper image positioning")
    else:
        print("\n❌ Test failed - check error messages above")
        sys.exit(1)
