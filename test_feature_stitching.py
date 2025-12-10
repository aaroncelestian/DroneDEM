#!/usr/bin/env python3
"""
Test script for pure feature-based stitching using GUI project structure
"""

import sys
from pathlib import Path
import logging

# Add GUI modules to path
sys.path.append(str(Path(__file__).parent / "gui_tabs"))

from pure_feature_stitcher import PureFeatureStitcher

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(levelname)s:%(name)s:%(message)s')
logger = logging.getLogger(__name__)

def test_with_gui_settings():
    """Test feature stitching using typical GUI project settings"""
    
    # Common project paths - adjust these based on your actual setup
    base_dir = Path(__file__).parent
    
    # Try different metadata files that might exist
    metadata_files = [
        "image_metadata_with_xmp_corrected.csv",
        "image_metadata_with_xmp_corrected_gps_coordinates.csv", 
        "image_metadata.csv"
    ]
    
    # Try different image directories
    image_dirs = [
        "assets",
        "../assets", 
        "images",
        "../images"
    ]
    
    feature_matches_file = "feature_matching/feature_matches.json"
    
    # Find existing files
    metadata_csv = None
    for mf in metadata_files:
        if (base_dir / mf).exists():
            metadata_csv = str(base_dir / mf)
            logger.info(f"Found metadata file: {mf}")
            break
    
    if not metadata_csv:
        logger.error("No metadata CSV file found!")
        return
    
    image_directory = None
    for img_dir in image_dirs:
        img_path = base_dir / img_dir
        if img_path.exists() and any(img_path.iterdir()):
            image_directory = str(img_path)
            logger.info(f"Found image directory: {img_dir}")
            break
    
    if not image_directory:
        logger.warning("No image directory with files found - will test algorithm only")
        image_directory = str(base_dir / "assets")  # Use default
    
    if not (base_dir / feature_matches_file).exists():
        logger.error(f"Feature matches file not found: {feature_matches_file}")
        return
    
    # Test the stitcher
    logger.info("Testing pure feature-based stitching...")
    
    stitcher = PureFeatureStitcher(
        metadata_csv=metadata_csv,
        image_directory=image_directory,
        feature_matches_json=str(base_dir / feature_matches_file)
    )
    
    try:
        # Test with small subset first
        output_path = stitcher.create_mosaic(
            output_path="test_feature_mosaic.png",
            max_images=20,  # Start small
            target_size=(4000, 3000)  # Smaller canvas for testing
        )
        
        logger.info(f"✅ Feature stitching test completed: {output_path}")
        
        # Print connectivity analysis
        if stitcher.image_graph:
            logger.info(f"Graph connectivity: {stitcher.image_graph.number_of_nodes()} nodes, {stitcher.image_graph.number_of_edges()} edges")
            logger.info(f"Connected components: {len(list(stitcher.image_graph.connected_components()))}")
            
            # Show largest connected component
            largest_cc = max(stitcher.image_graph.connected_components(), key=len)
            logger.info(f"Largest connected component: {len(largest_cc)} images")
        
    except Exception as e:
        logger.error(f"Feature stitching failed: {e}")
        import traceback
        traceback.print_exc()

def analyze_feature_connectivity():
    """Analyze the feature matching connectivity without image loading"""
    
    base_dir = Path(__file__).parent
    feature_matches_file = base_dir / "feature_matching/feature_matches.json"
    
    if not feature_matches_file.exists():
        logger.error("Feature matches file not found")
        return
    
    import json
    import networkx as nx
    
    # Load feature matches
    with open(feature_matches_file, 'r') as f:
        feature_matches = json.load(f)
    
    logger.info(f"Loaded {len(feature_matches)} feature match pairs")
    
    # Build connectivity graph
    graph = nx.Graph()
    
    for match_key, match_data in feature_matches.items():
        matches = match_data.get('matches', [])
        if len(matches) < 20:  # Quality threshold
            continue
        
        img1 = match_data['image1']
        img2 = match_data['image2']
        
        graph.add_edge(img1, img2, weight=len(matches))
    
    logger.info(f"Feature connectivity graph: {graph.number_of_nodes()} nodes, {graph.number_of_edges()} edges")
    
    # Analyze connectivity
    connected_components = list(nx.connected_components(graph))
    logger.info(f"Connected components: {len(connected_components)}")
    
    for i, cc in enumerate(connected_components):
        logger.info(f"Component {i+1}: {len(cc)} images")
        if len(cc) > 10:  # Show details for large components
            # Find most connected node in this component
            subgraph = graph.subgraph(cc)
            degrees = dict(subgraph.degree())
            most_connected = max(degrees, key=degrees.get)
            logger.info(f"  Most connected: {most_connected} (degree: {degrees[most_connected]})")

if __name__ == "__main__":
    print("=== Feature Matching Connectivity Analysis ===")
    analyze_feature_connectivity()
    
    print("\n=== Pure Feature Stitching Test ===")
    test_with_gui_settings()
