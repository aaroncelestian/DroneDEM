#!/usr/bin/env python3
"""
Run Advanced Mosaic Generation on Full Dataset
Creates high-quality stitched mosaics with nadir filtering and orientation correction
"""

import sys
from pathlib import Path
import pandas as pd

# Add the current directory to Python path
sys.path.append(str(Path(__file__).parent))

from image_mosaic_generator import AdvancedImageMosaicGenerator

def run_full_mosaic_generation():
    """Run advanced mosaic generation on the full dataset"""
    
    # Configuration
    metadata_csv = "image_metadata_with_xmp_corrected.csv"
    image_directory = "/Users/aaroncelestian/Library/CloudStorage/Dropbox/Data/Drone/DJI_002"
    output_dir = "advanced_mosaic_output"
    
    print("=== Advanced Mosaic Generation - Full Dataset ===")
    print(f"Metadata file: {metadata_csv}")
    print(f"Image directory: {image_directory}")
    print(f"Output directory: {output_dir}")
    print()
    
    try:
        # Initialize advanced mosaic generator for full dataset
        generator = AdvancedImageMosaicGenerator(
            metadata_csv=metadata_csv,
            image_directory=image_directory,
            max_images=None,  # Use ALL nadir images
            high_res_scale=4.0  # 4x high resolution
        )
        
        # Load and filter metadata
        print("Loading and filtering metadata...")
        df = generator.load_metadata()
        print(f"✓ Loaded {len(df)} nadir images from dataset")
        
        # Display filtering statistics
        if 'gimbal_pitch_degree' in df.columns:
            pitch_values = df['gimbal_pitch_degree'].unique()
            print(f"Gimbal pitch values: {pitch_values}")
            nadir_count = len(df[df['gimbal_pitch_degree'] == -90.0])
            print(f"Perfect nadir images (-90°): {nadir_count}")
        
        # Display coverage area
        bounds = generator.calculate_mosaic_bounds()
        lat_range = bounds['max_lat'] - bounds['min_lat']
        lon_range = bounds['max_lon'] - bounds['min_lon']
        print(f"Survey area: {lat_range:.6f}° lat × {lon_range:.6f}° lon")
        
        # Create output directory
        Path(output_dir).mkdir(exist_ok=True)
        
        # Generate mosaics
        print(f"\nGenerating high-resolution mosaics from {len(df)} images...")
        print("This may take several minutes for large datasets...")
        
        output_paths = generator.save_mosaics(output_dir, "drone_survey_complete")
        
        print(f"\n🎉 Mosaic generation completed successfully!")
        print(f"\nOutput files:")
        print(f"📸 High-resolution mosaic (TIFF): {output_paths['high_res']}")
        print(f"🖼️  Preview mosaic (PNG): {output_paths['preview']}")
        print(f"🌐 Web-optimized (JPEG): {output_paths['web']}")
        
        # Generate comprehensive report
        report_path = generator.generate_mosaic_report(output_dir)
        print(f"📄 Generation report: {report_path}")
        
        # Display file sizes
        for name, path in output_paths.items():
            if Path(path).exists():
                size_mb = Path(path).stat().st_size / (1024 * 1024)
                print(f"   {name}: {size_mb:.1f} MB")
        
        print(f"\n✨ Key improvements in this mosaic:")
        print(f"   • Only nadir images used (gimbal pitch = -90°)")
        print(f"   • Drone heading corrections applied")
        print(f"   • Advanced weighted blending for seamless overlaps")
        print(f"   • High-resolution output (4x scale factor)")
        print(f"   • Proper image footprint calculations")
        print(f"   • Gap-free coverage with overlap handling")
        
    except Exception as e:
        print(f"❌ Error during mosaic generation: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    return True

def create_quick_preview():
    """Create a quick preview mosaic with limited images"""
    
    print("\n=== Creating Quick Preview Mosaic ===")
    
    try:
        # Initialize for quick preview
        generator = AdvancedImageMosaicGenerator(
            metadata_csv="image_metadata_with_xmp_corrected.csv",
            image_directory="/Users/aaroncelestian/Library/CloudStorage/Dropbox/Data/Drone/DJI_002",
            max_images=100,  # Limit for quick preview
            high_res_scale=2.0
        )
        
        # Load metadata
        df = generator.load_metadata()
        print(f"Using {len(df)} images for quick preview")
        
        # Create preview mosaic
        preview_mosaic = generator.create_advanced_mosaic(
            output_size=(2000, 1500), 
            use_orientation=True
        )
        
        # Save preview
        from PIL import Image
        preview_path = "quick_preview_mosaic.png"
        Image.fromarray(preview_mosaic).save(preview_path)
        print(f"✓ Quick preview saved: {preview_path}")
        
        return True
        
    except Exception as e:
        print(f"❌ Error creating preview: {e}")
        return False

if __name__ == "__main__":
    print("Advanced Image Mosaic Generator")
    print("=" * 50)
    
    # Check if metadata file exists
    if not Path("image_metadata_with_xmp_corrected.csv").exists():
        print("❌ Metadata file not found. Please run metadata extraction first.")
        sys.exit(1)
    
    # Ask user for preference
    print("Choose an option:")
    print("1. Full dataset mosaic (high quality, may take time)")
    print("2. Quick preview mosaic (100 images)")
    print("3. Both")
    
    choice = input("Enter choice (1-3): ").strip()
    
    if choice == "1":
        success = run_full_mosaic_generation()
    elif choice == "2":
        success = create_quick_preview()
    elif choice == "3":
        success = create_quick_preview() and run_full_mosaic_generation()
    else:
        print("Invalid choice")
        sys.exit(1)
    
    if success:
        print("\n🎉 Mosaic generation completed successfully!")
    else:
        print("\n❌ Mosaic generation failed")
        sys.exit(1)
