#!/usr/bin/env python3
"""
Test script for feature-based mosaic generation
"""

from feature_based_mosaic_generator import FeatureBasedMosaicGenerator
from pathlib import Path
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def main():
    """Test the feature-based mosaic generator"""
    
    # Paths
    metadata_csv = "image_metadata_with_xmp_corrected_gps_coordinates.csv"
    image_directory = "/Users/aaroncelestian/Library/CloudStorage/Dropbox/Data/Drone/DJI_002"
    feature_matches_json = "feature_matching/feature_matches.json"
    output_dir = "feature_based_mosaic_test"
    
    # Create output directory
    Path(output_dir).mkdir(exist_ok=True)
    
    try:
        logger.info("Initializing feature-based mosaic generator...")
        
        # Initialize generator with limited images for testing
        generator = FeatureBasedMosaicGenerator(
            metadata_csv=metadata_csv,
            image_directory=image_directory,
            feature_matches_json=feature_matches_json,
            max_images=50  # Start with 50 images for testing
        )
        
        logger.info("Loading metadata and feature matches...")
        
        # Load data
        df = generator.load_metadata()
        logger.info(f"Loaded {len(df)} nadir images")
        
        matches = generator.load_feature_matches()
        logger.info(f"Loaded {len(matches)} feature match pairs")
        
        logger.info("Building overlap graph...")
        
        # Build overlap graph
        overlap_graph = generator.build_overlap_graph()
        logger.info(f"Built overlap graph with {len(overlap_graph.nodes)} nodes and {len(overlap_graph.edges)} edges")
        
        if len(overlap_graph.edges) == 0:
            logger.error("No overlapping images found! Check feature matching results.")
            return
        
        logger.info("Selecting reference image and calculating transforms...")
        
        # Select reference and calculate transforms
        ref_image = generator.select_reference_image()
        transforms = generator.calculate_image_transforms()
        logger.info(f"Calculated transforms for {len(transforms)} images")
        
        if len(transforms) < 2:
            logger.error("Insufficient image transforms calculated for mosaic generation")
            return
        
        logger.info("Creating feature-based mosaic...")
        
        # Create and save mosaic
        output_path = Path(output_dir) / "feature_based_mosaic_test.png"
        mosaic_path = generator.save_mosaic(str(output_path), (3000, 2250))
        logger.info(f"Feature-based mosaic saved: {mosaic_path}")
        
        # Generate report
        logger.info("Generating overlap report...")
        report_path = generator.generate_overlap_report(output_dir)
        logger.info(f"Report saved: {report_path}")
        
        logger.info("Feature-based mosaic generation completed successfully!")
        
        # Also create a smaller preview version
        preview_path = Path(output_dir) / "feature_based_mosaic_preview.png"
        generator.save_mosaic(str(preview_path), (1500, 1125))
        logger.info(f"Preview mosaic saved: {preview_path}")
        
    except Exception as e:
        logger.error(f"Error in feature-based mosaic generation: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
