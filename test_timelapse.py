#!/usr/bin/env python3
"""
Test script for flight time-lapse generation.
"""

import os
import sys
from pathlib import Path
from flight_timelapse_generator import FlightTimelapseGenerator

def test_timelapse_generation():
    """Test time-lapse generation with a subset of images."""
    
    # Define paths
    current_dir = Path(__file__).parent
    image_directory = current_dir / "assets"  # Assuming images are in assets folder
    metadata_csv = current_dir / "image_metadata_with_xmp_corrected_gps_coordinates.csv"
    
    print("Testing Flight Time-lapse Generator")
    print("=" * 40)
    print(f"Image directory: {image_directory}")
    print(f"Metadata CSV: {metadata_csv}")
    
    # Check if paths exist
    if not metadata_csv.exists():
        print(f"Error: Metadata CSV not found at {metadata_csv}")
        return False
    
    if not image_directory.exists():
        print(f"Warning: Image directory not found at {image_directory}")
        print("Please specify the correct path to your drone images.")
        return False
    
    # Create generator
    generator = FlightTimelapseGenerator(
        str(image_directory),
        str(metadata_csv),
        str(current_dir)
    )
    
    # Configure for test (smaller video, fewer images)
    generator.frame_width = 1280
    generator.frame_height = 720
    
    print("\nGenerating test time-lapse video...")
    print("- Using first 100 images for quick test")
    print("- Output resolution: 1280x720")
    print("- Frame rate: 15 FPS")
    
    # Generate time-lapse with limited images for testing
    success = generator.generate_timelapse(
        fps=15,
        max_images=100,  # Limit to first 100 images for quick test
        output_filename="test_flight_timelapse.mp4"
    )
    
    if success:
        print("\n✅ Test time-lapse generation completed successfully!")
        print(f"Output video: {current_dir}/test_flight_timelapse.mp4")
        print(f"Report: {current_dir}/test_flight_timelapse.txt")
    else:
        print("\n❌ Test time-lapse generation failed.")
    
    return success

if __name__ == "__main__":
    success = test_timelapse_generation()
    sys.exit(0 if success else 1)
