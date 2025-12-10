#!/usr/bin/env python3
"""
Sequential Image Stitcher
Finds connected chains of overlapping images and stitches them sequentially
"""

import cv2
import numpy as np
import pandas as pd
from pathlib import Path
import json
from typing import List, Tuple, Optional, Dict
import logging
import networkx as nx

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class SequentialImageStitcher:
    """
    Sequential image stitcher that finds connected image chains and stitches them
    """
    
    def __init__(self, metadata_csv: str, image_directory: str, feature_matches_json: str):
        self.metadata_csv = metadata_csv
        self.image_directory = Path(image_directory)
        self.feature_matches_json = feature_matches_json
        self.df = None
        self.feature_matches = None
        
    def load_metadata(self) -> pd.DataFrame:
        """Load metadata"""
        logger.info("Loading metadata...")
        self.df = pd.read_csv(self.metadata_csv)
        
        # Filter for nadir images if available
        if 'nadir_image' in self.df.columns:
            nadir_count_before = len(self.df)
            self.df = self.df[self.df['nadir_image'] == True].copy()
            logger.info(f"Filtered to {len(self.df)} nadir images (from {nadir_count_before} total)")
        
        return self.df
    
    def load_feature_matches(self) -> Dict:
        """Load feature matches"""
        logger.info("Loading feature matches...")
        with open(self.feature_matches_json, 'r') as f:
            self.feature_matches = json.load(f)
        logger.info(f"Loaded {len(self.feature_matches)} feature match pairs")
        return self.feature_matches
    
    def build_image_graph(self, min_matches: int = 100) -> nx.Graph:
        """Build graph of connected images based on feature matches"""
        if self.feature_matches is None:
            self.load_feature_matches()
        
        if self.df is None:
            self.load_metadata()
        
        # Get available image names
        available_images = set()
        for _, row in self.df.iterrows():
            filename = row['filename']
            image_name = Path(filename).stem
            available_images.add(image_name)
        
        # Build graph
        graph = nx.Graph()
        
        # Add nodes for available images
        for image_name in available_images:
            graph.add_node(image_name)
        
        # Add edges for good matches
        edge_count = 0
        for match_data in self.feature_matches.values():
            image1 = match_data['image1']
            image2 = match_data['image2']
            num_inliers = match_data['num_matches_inliers']
            
            if (image1 in available_images and image2 in available_images and 
                num_inliers >= min_matches):
                graph.add_edge(image1, image2, weight=num_inliers)
                edge_count += 1
        
        logger.info(f"Built graph with {len(graph.nodes)} nodes and {edge_count} edges")
        return graph
    
    def find_image_chains(self, graph: nx.Graph, min_chain_length: int = 3) -> List[List[str]]:
        """Find connected chains of images"""
        chains = []
        
        # Find connected components
        components = list(nx.connected_components(graph))
        logger.info(f"Found {len(components)} connected components")
        
        for component in components:
            if len(component) >= min_chain_length:
                # Convert to subgraph
                subgraph = graph.subgraph(component)
                
                # Find a path through the component
                # Start from a node with degree 1 or 2 (end of chain)
                degrees = dict(subgraph.degree())
                start_nodes = [node for node, degree in degrees.items() if degree <= 2]
                
                if start_nodes:
                    start_node = start_nodes[0]
                    # Try to find a path through all nodes
                    try:
                        # For small components, try to visit all nodes
                        if len(component) <= 10:
                            # Use DFS to create a path
                            visited = set()
                            path = []
                            
                            def dfs(node):
                                if node in visited:
                                    return
                                visited.add(node)
                                path.append(node)
                                
                                # Visit neighbors in order of match strength
                                neighbors = list(subgraph.neighbors(node))
                                neighbors.sort(key=lambda n: subgraph[node][n]['weight'], reverse=True)
                                
                                for neighbor in neighbors:
                                    if neighbor not in visited:
                                        dfs(neighbor)
                            
                            dfs(start_node)
                            
                            if len(path) >= min_chain_length:
                                chains.append(path)
                        else:
                            # For larger components, just take a subset
                            chain = list(component)[:min_chain_length]
                            chains.append(chain)
                            
                    except Exception as e:
                        logger.warning(f"Failed to create path for component: {e}")
        
        logger.info(f"Found {len(chains)} image chains")
        for i, chain in enumerate(chains):
            logger.info(f"Chain {i+1}: {len(chain)} images")
        
        return chains
    
    def load_image(self, image_name: str) -> Optional[np.ndarray]:
        """Load image by name"""
        # Find matching filename in metadata
        matching_rows = self.df[self.df['filename'].str.contains(image_name)]
        if matching_rows.empty:
            return None
            
        filename = matching_rows.iloc[0]['filename']
        image_path = self.image_directory / filename
        
        if not image_path.exists():
            return None
        
        # Load image
        img = cv2.imread(str(image_path))
        if img is not None:
            # Resize for faster stitching
            height, width = img.shape[:2]
            if width > 800:
                scale = 800 / width
                new_width = int(width * scale)
                new_height = int(height * scale)
                img = cv2.resize(img, (new_width, new_height))
        
        return img
    
    def stitch_image_pair(self, img1: np.ndarray, img2: np.ndarray) -> Optional[np.ndarray]:
        """Stitch two images together"""
        try:
            # Use OpenCV stitcher for just two images
            stitcher = cv2.Stitcher.create(cv2.Stitcher_PANORAMA)
            status, stitched = stitcher.stitch([img1, img2])
            
            if status == cv2.Stitcher_OK:
                return stitched
            else:
                logger.warning(f"Failed to stitch pair: status {status}")
                return None
                
        except Exception as e:
            logger.warning(f"Error stitching pair: {e}")
            return None
    
    def stitch_chain_sequential(self, image_chain: List[str]) -> Optional[np.ndarray]:
        """Stitch a chain of images sequentially"""
        logger.info(f"Stitching chain of {len(image_chain)} images")
        
        # Load first image
        result = self.load_image(image_chain[0])
        if result is None:
            logger.error(f"Failed to load first image: {image_chain[0]}")
            return None
        
        logger.info(f"Starting with image: {image_chain[0]}")
        
        # Sequentially add each image
        for i in range(1, len(image_chain)):
            next_img = self.load_image(image_chain[i])
            if next_img is None:
                logger.warning(f"Failed to load image: {image_chain[i]}")
                continue
            
            logger.info(f"Adding image {i+1}/{len(image_chain)}: {image_chain[i]}")
            
            # Try to stitch with current result
            stitched = self.stitch_image_pair(result, next_img)
            
            if stitched is not None:
                result = stitched
                logger.info(f"Successfully added image {i+1}")
            else:
                logger.warning(f"Failed to add image {i+1}, continuing with current result")
        
        return result
    
    def create_sequential_mosaic(self, output_path: str = None) -> Optional[np.ndarray]:
        """Create mosaic by stitching sequential chains"""
        # Load data
        self.load_metadata()
        self.load_feature_matches()
        
        # Build image graph
        graph = self.build_image_graph(min_matches=50)  # Lower threshold
        
        if len(graph.edges) == 0:
            logger.error("No overlapping images found")
            return None
        
        # Find image chains
        chains = self.find_image_chains(graph, min_chain_length=2)
        
        if not chains:
            logger.error("No image chains found")
            return None
        
        # Stitch the longest chain
        longest_chain = max(chains, key=len)
        logger.info(f"Stitching longest chain with {len(longest_chain)} images")
        
        result = self.stitch_chain_sequential(longest_chain)
        
        if result is not None and output_path:
            cv2.imwrite(output_path, result)
            logger.info(f"Sequential mosaic saved to: {output_path}")
        
        return result


def main():
    """Test the sequential image stitcher"""
    
    # Paths
    metadata_csv = "image_metadata_with_xmp_corrected_gps_coordinates.csv"
    image_directory = "/Users/aaroncelestian/Library/CloudStorage/Dropbox/Data/Drone/DJI_002"
    feature_matches_json = "feature_matching/feature_matches.json"
    
    try:
        logger.info("Initializing sequential image stitcher...")
        
        stitcher = SequentialImageStitcher(
            metadata_csv=metadata_csv,
            image_directory=image_directory,
            feature_matches_json=feature_matches_json
        )
        
        # Create sequential mosaic
        output_path = "sequential_stitched_mosaic.jpg"
        stitched = stitcher.create_sequential_mosaic(output_path=output_path)
        
        if stitched is not None:
            logger.info(f"Success! Sequential mosaic shape: {stitched.shape}")
        else:
            logger.error("Sequential stitching failed")
        
    except Exception as e:
        logger.error(f"Error in sequential stitching: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
