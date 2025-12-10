#!/usr/bin/env python3
"""
Run time-lapse generation for drone survey flights.
This script helps locate your drone images and generate the time-lapse video.
"""

import os
import sys
from pathlib import Path
from flight_timelapse_generator import FlightTimelapseGenerator

def find_drone_images():
    """Find drone image directories by searching common locations."""
    current_dir = Path(__file__).parent
    
    # Common locations to search for drone images
    search_paths = [
        current_dir / "assets",
        current_dir / "images", 
        current_dir / "drone_images",
        current_dir / "DNG_files",
        current_dir.parent / "drone_images",
        current_dir.parent / "DNG_files",
        Path.home() / "Desktop" / "drone_images",
        Path.home() / "Documents" / "drone_images"
    ]
    
    print("Searching for drone images...")
    for search_path in search_paths:
        if search_path.exists():
            # Look for DNG files
            dng_files = list(search_path.glob("**/*.DNG")) + list(search_path.glob("**/*.dng"))
            if dng_files:
                print(f"Found {len(dng_files)} DNG files in: {search_path}")
                return search_path
            
            # Look for JPEG files as fallback
            jpg_files = list(search_path.glob("**/*.jpg")) + list(search_path.glob("**/*.JPG"))
            if jpg_files:
                print(f"Found {len(jpg_files)} JPEG files in: {search_path}")
                return search_path
    
    return None

def main():
    """Main function to run time-lapse generation."""
    current_dir = Path(__file__).parent
    metadata_csv = current_dir / "image_metadata_with_xmp_corrected_gps_coordinates.csv"
    
    print("🎬 Drone Flight Time-lapse Generator")
    print("=" * 50)
    
    # Check metadata file
    if not metadata_csv.exists():
        print(f"❌ Error: Metadata CSV not found at {metadata_csv}")
        print("Please ensure the metadata file exists.")
        return 1
    
    # Find drone images
    image_directory = find_drone_images()
    
    if image_directory is None:
        print("\n❌ Could not find drone images automatically.")
        print("\nPlease specify the path to your drone images:")
        print("Example locations:")
        print("  - Desktop/drone_survey_images/")
        print("  - Documents/DJI_Photos/")
        print("  - External drive with drone data/")
        
        # Prompt user for path
        user_path = input("\nEnter the full path to your drone images directory: ").strip()
        if user_path:
            image_directory = Path(user_path)
            if not image_directory.exists():
                print(f"❌ Directory not found: {image_directory}")
                return 1
        else:
            print("❌ No path provided. Exiting.")
            return 1
    
    print(f"\n📁 Using image directory: {image_directory}")
    print(f"📊 Using metadata: {metadata_csv}")
    
    # Create generator
    generator = FlightTimelapseGenerator(
        str(image_directory),
        str(metadata_csv),
        str(current_dir)
    )
    
    # Ask user for preferences
    print("\n⚙️  Time-lapse Configuration:")
    
    try:
        fps = int(input("Frame rate (FPS) [default: 10]: ") or "10")
    except ValueError:
        fps = 10
    
    try:
        max_images_input = input("Maximum images to process [default: all]: ").strip()
        max_images = int(max_images_input) if max_images_input else None
    except ValueError:
        max_images = None
    
    resolution_input = input("Video resolution [default: 1920x1080]: ").strip() or "1920x1080"
    try:
        width, height = map(int, resolution_input.split('x'))
        generator.frame_width = width
        generator.frame_height = height
    except ValueError:
        print("Invalid resolution format, using default 1920x1080")
    
    # Configure overlays
    show_flight_path = input("Show flight path overlay? [Y/n]: ").strip().lower() != 'n'
    show_metadata = input("Show metadata overlay? [Y/n]: ").strip().lower() != 'n'
    
    generator.show_flight_path = show_flight_path
    generator.show_metadata = show_metadata
    
    # Generate output filename
    output_name = input("Output filename [default: flight_timelapse.mp4]: ").strip() or "flight_timelapse.mp4"
    if not output_name.endswith('.mp4'):
        output_name += '.mp4'
    
    print(f"\n🎬 Generating time-lapse video...")
    print(f"   📹 Output: {output_name}")
    print(f"   🎯 FPS: {fps}")
    print(f"   📐 Resolution: {generator.frame_width}x{generator.frame_height}")
    print(f"   🖼️  Max images: {max_images or 'all'}")
    print(f"   🗺️  Flight path: {'Yes' if show_flight_path else 'No'}")
    print(f"   📊 Metadata: {'Yes' if show_metadata else 'No'}")
    
    # Generate time-lapse
    success = generator.generate_timelapse(
        fps=fps,
        max_images=max_images,
        output_filename=output_name
    )
    
    if success:
        print(f"\n✅ Time-lapse video generated successfully!")
        print(f"📹 Video: {current_dir / output_name}")
        print(f"📄 Report: {current_dir / output_name.replace('.mp4', '.txt')}")
        print(f"\n🎉 You can now view your drone survey time-lapse!")
    else:
        print(f"\n❌ Time-lapse generation failed. Check the logs above for details.")
    
    return 0 if success else 1

if __name__ == "__main__":
    sys.exit(main())
