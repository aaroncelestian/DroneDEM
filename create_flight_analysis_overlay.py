#!/usr/bin/env python3
"""
Create flight analysis map with actual image overlays in the flight_analysis directory
"""

from gps_image_overlay_visualizer import GPSImageOverlayVisualizer
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def create_flight_analysis_overlay():
    """Create flight analysis map with actual image overlays"""
    
    # Initialize visualizer
    visualizer = GPSImageOverlayVisualizer(
        metadata_csv="image_metadata_with_xmp_corrected.csv",
        image_directory="/Users/aaroncelestian/Library/CloudStorage/Dropbox/Data/Drone/DJI_002/Flight1"
    )
    
    # Create flight_analysis directory if it doesn't exist
    flight_analysis_dir = Path("flight_analysis")
    flight_analysis_dir.mkdir(exist_ok=True)
    
    try:
        # Create GPS image overlay map with actual thumbnails
        overlay_path = visualizer.create_gps_image_overlay_map(
            output_path="flight_analysis_with_image_overlays.png",
            max_images=40,  # Show more images for detailed analysis
            image_size=(80, 80),  # Larger images for better visibility
            figsize=(18, 14),  # Larger figure
            show_flight_path=True,
            output_dir="flight_analysis"
        )
        print(f"Flight analysis overlay map created: {overlay_path}")
        
        # Also create detailed coverage map in flight_analysis
        coverage_path = visualizer.create_detailed_coverage_map(
            output_path="flight_analysis/flight_coverage_analysis.png",
            coverage_radius_m=50,
            figsize=(16, 12)
        )
        print(f"Flight coverage analysis created: {coverage_path}")
        
        return overlay_path, coverage_path
        
    except Exception as e:
        print(f"Error creating flight analysis overlays: {e}")
        import traceback
        traceback.print_exc()
        return None, None

if __name__ == "__main__":
    create_flight_analysis_overlay()
