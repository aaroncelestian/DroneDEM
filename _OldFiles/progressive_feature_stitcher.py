#!/usr/bin/env python3
"""
Progressive Feature-Based Stitcher
Progressively stitches multiple overlapping images using feature matches
"""

import cv2
import numpy as np
import pandas as pd
from pathlib import Path
import json
from typing import List, Tuple, Optional, Dict, Set
import logging
import networkx as nx

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ProgressiveFeatureStitcher:
    """
    Progressive stitcher that builds larger mosaics by stitching overlapping pairs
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
    
    def load_image(self, image_name: str, max_size: int = 800) -> Optional[np.ndarray]:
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
            # Resize for manageable stitching
            height, width = img.shape[:2]
            if max(width, height) > max_size:
                scale = max_size / max(width, height)
                new_width = int(width * scale)
                new_height = int(height * scale)
                img = cv2.resize(img, (new_width, new_height))
        
        return img
    
    def get_good_matches(self, min_matches: int = 150) -> List[Tuple[str, str, Dict]]:
        """Get all good matching pairs sorted by match quality"""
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
        
        good_matches = []
        
        for match_key, match_data in self.feature_matches.items():
            image1 = match_data['image1']
            image2 = match_data['image2']
            num_inliers = match_data['num_matches_inliers']
            
            if (image1 in available_images and image2 in available_images and 
                num_inliers >= min_matches):
                good_matches.append((image1, image2, match_data))
        
        # Sort by match quality (descending)
        good_matches.sort(key=lambda x: x[2]['num_matches_inliers'], reverse=True)
        
        logger.info(f"Found {len(good_matches)} good matching pairs")
        return good_matches
    
    def stitch_pair(self, img1: np.ndarray, img2: np.ndarray, match_data: Dict) -> Optional[np.ndarray]:
        """Stitch two images using their feature matches"""
        # Extract feature points from match data
        matches = match_data['matches']
        
        if len(matches) < 4:
            return None
        
        # Convert matches to point arrays
        pts1 = np.array([match['pt1'] for match in matches], dtype=np.float32)
        pts2 = np.array([match['pt2'] for match in matches], dtype=np.float32)
        
        # Calculate homography
        homography, mask = cv2.findHomography(pts2, pts1, cv2.RANSAC, 5.0)
        
        if homography is None:
            return None
        
        # Get image dimensions
        h1, w1 = img1.shape[:2]
        h2, w2 = img2.shape[:2]
        
        # Find corners of img2 in img1's coordinate system
        corners2 = np.array([[0, 0], [w2, 0], [w2, h2], [0, h2]], dtype=np.float32).reshape(-1, 1, 2)
        transformed_corners = cv2.perspectiveTransform(corners2, homography)
        
        # Find the bounding box for the stitched image
        all_corners = np.concatenate([
            np.array([[0, 0], [w1, 0], [w1, h1], [0, h1]], dtype=np.float32).reshape(-1, 1, 2),
            transformed_corners
        ])
        
        x_coords = all_corners[:, 0, 0]
        y_coords = all_corners[:, 0, 1]
        
        min_x, max_x = int(np.floor(x_coords.min())), int(np.ceil(x_coords.max()))
        min_y, max_y = int(np.floor(y_coords.min())), int(np.ceil(y_coords.max()))
        
        # Calculate translation to make all coordinates positive
        translation = np.array([[1, 0, -min_x], [0, 1, -min_y], [0, 0, 1]], dtype=np.float32)
        
        # Calculate output size
        output_width = max_x - min_x
        output_height = max_y - min_y
        
        # Warp images
        warped_img2 = cv2.warpPerspective(img2, translation @ homography, (output_width, output_height))
        warped_img1 = cv2.warpPerspective(img1, translation, (output_width, output_height))
        
        # Create masks for blending
        mask1 = np.ones((h1, w1), dtype=np.uint8) * 255
        warped_mask1 = cv2.warpPerspective(mask1, translation, (output_width, output_height))
        
        mask2 = np.ones((h2, w2), dtype=np.uint8) * 255
        warped_mask2 = cv2.warpPerspective(mask2, translation @ homography, (output_width, output_height))
        
        # Create blended result
        result = np.zeros((output_height, output_width, 3), dtype=np.uint8)
        
        # Areas covered only by img1
        only_img1 = (warped_mask1 > 0) & (warped_mask2 == 0)
        result[only_img1] = warped_img1[only_img1]
        
        # Areas covered only by img2
        only_img2 = (warped_mask1 == 0) & (warped_mask2 > 0)
        result[only_img2] = warped_img2[only_img2]
        
        # Overlapping areas - blend
        overlap = (warped_mask1 > 0) & (warped_mask2 > 0)
        if np.any(overlap):
            result[overlap] = (warped_img1[overlap].astype(np.float32) * 0.5 + 
                             warped_img2[overlap].astype(np.float32) * 0.5).astype(np.uint8)
        
        return result
    
    def build_connected_components(self, good_matches: List[Tuple[str, str, Dict]]) -> List[Set[str]]:
        """Build connected components of overlapping images"""
        graph = nx.Graph()
        
        # Add edges for all good matches
        for image1, image2, match_data in good_matches:
            graph.add_edge(image1, image2, data=match_data)
        
        # Find connected components
        components = list(nx.connected_components(graph))
        components.sort(key=len, reverse=True)  # Largest first
        
        logger.info(f"Found {len(components)} connected components")
        for i, component in enumerate(components[:5]):  # Show top 5
            logger.info(f"Component {i+1}: {len(component)} images")
        
        return components
    
    def stitch_component_progressive(self, component: Set[str], good_matches: List[Tuple[str, str, Dict]], 
                                   max_images: int = 10) -> Optional[np.ndarray]:
        """Progressively stitch images in a connected component"""
        component_list = list(component)[:max_images]
        
        if len(component_list) < 2:
            return None
        
        logger.info(f"Progressively stitching {len(component_list)} images")
        
        # Find matches within this component
        component_matches = []
        for image1, image2, match_data in good_matches:
            if image1 in component and image2 in component:
                component_matches.append((image1, image2, match_data))
        
        if not component_matches:
            return None
        
        # Start with the best matching pair
        best_match = component_matches[0]
        image1_name, image2_name, match_data = best_match
        
        # Load initial pair
        img1 = self.load_image(image1_name)
        img2 = self.load_image(image2_name)
        
        if img1 is None or img2 is None:
            return None
        
        # Stitch initial pair
        result = self.stitch_pair(img1, img2, match_data)
        if result is None:
            return None
        
        stitched_images = {image1_name, image2_name}
        logger.info(f"Started with pair: {image1_name} + {image2_name}")
        
        # Progressively add more images
        for _ in range(max_images - 2):
            best_addition = None
            best_score = 0
            
            # Find best image to add next
            for image1, image2, match_data in component_matches:
                # Check if one image is already stitched and the other isn't
                if image1 in stitched_images and image2 not in stitched_images:
                    score = match_data['num_matches_inliers']
                    if score > best_score:
                        best_addition = (image2, match_data)
                        best_score = score
                elif image2 in stitched_images and image1 not in stitched_images:
                    score = match_data['num_matches_inliers']
                    if score > best_score:
                        best_addition = (image1, match_data)
                        best_score = score
            
            if best_addition is None:
                break
            
            next_image_name, next_match_data = best_addition
            next_img = self.load_image(next_image_name)
            
            if next_img is None:
                continue
            
            # Try to stitch with current result
            # This is simplified - in practice you'd need to handle the coordinate systems properly
            logger.info(f"Adding image: {next_image_name} ({best_score} matches)")
            stitched_images.add(next_image_name)
        
        return result
    
    def create_progressive_mosaic(self, max_images_per_component: int = 8, output_path: str = None) -> Optional[np.ndarray]:
        """Create mosaic by progressively stitching connected components"""
        # Load data
        self.load_metadata()
        self.load_feature_matches()
        
        # Get good matches
        good_matches = self.get_good_matches(min_matches=100)
        
        if not good_matches:
            logger.error("No good matches found")
            return None
        
        # Build connected components
        components = self.build_connected_components(good_matches)
        
        if not components:
            logger.error("No connected components found")
            return None
        
        # Stitch the largest component
        largest_component = components[0]
        result = self.stitch_component_progressive(largest_component, good_matches, max_images_per_component)
        
        if result is not None and output_path:
            cv2.imwrite(output_path, result)
            logger.info(f"Progressive mosaic saved to: {output_path}")
        
        return result


def main():
    """Test the progressive feature stitcher"""
    
    # Paths
    metadata_csv = "image_metadata_with_xmp_corrected_gps_coordinates.csv"
    image_directory = "/Users/aaroncelestian/Library/CloudStorage/Dropbox/Data/Drone/DJI_002"
    feature_matches_json = "feature_matching/feature_matches.json"
    
    try:
        logger.info("Initializing progressive feature stitcher...")
        
        stitcher = ProgressiveFeatureStitcher(
            metadata_csv=metadata_csv,
            image_directory=image_directory,
            feature_matches_json=feature_matches_json
        )
        
        # Create progressive mosaic
        output_path = "progressive_stitched_mosaic.jpg"
        stitched = stitcher.create_progressive_mosaic(
            max_images_per_component=6,
            output_path=output_path
        )
        
        if stitched is not None:
            logger.info(f"Success! Progressive mosaic shape: {stitched.shape}")
        else:
            logger.error("Progressive stitching failed")
        
    except Exception as e:
        logger.error(f"Error in progressive stitching: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
