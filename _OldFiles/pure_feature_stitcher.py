#!/usr/bin/env python3
"""
Pure Feature-Based Image Stitcher
Creates mosaics using only feature matching results without GPS dependency
"""

import cv2
import numpy as np
import pandas as pd
import json
from pathlib import Path
import logging
from typing import List, Tuple, Optional, Dict, Any
from PIL import Image
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import minimum_spanning_tree
import networkx as nx

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class PureFeatureStitcher:
    """
    Pure feature-based stitcher that creates mosaics using only feature matching
    without any GPS positioning dependency
    """
    
    def __init__(self, metadata_csv: str, image_directory: str, feature_matches_json: str):
        """Initialize pure feature stitcher"""
        self.metadata_csv = metadata_csv
        self.image_directory = Path(image_directory)
        self.feature_matches_json = feature_matches_json
        
        self.df = None
        self.feature_matches = None
        self.image_graph = None
        self.image_transforms = {}
        self.reference_image = None
        
    def load_data(self) -> Tuple[pd.DataFrame, Dict]:
        """Load metadata and feature matching results"""
        logger.info("Loading metadata and feature matching results...")
        
        # Load metadata
        self.df = pd.read_csv(self.metadata_csv)
        
        # Filter for nadir images
        gps_data = self.df.dropna(subset=['latitude', 'longitude']).copy()
        
        if 'nadir_image' in gps_data.columns:
            gps_data = gps_data[gps_data['nadir_image'] == True].copy()
            logger.info(f"Filtered to {len(gps_data)} nadir images")
        elif 'gimbal_pitch_degree' in gps_data.columns:
            nadir_mask = (gps_data['gimbal_pitch_degree'].notna() & 
                         (gps_data['gimbal_pitch_degree'] >= -95) & 
                         (gps_data['gimbal_pitch_degree'] <= -85))
            gps_data = gps_data[nadir_mask].copy()
            logger.info(f"Filtered to {len(gps_data)} nadir images using gimbal pitch")
        
        self.df = gps_data.reset_index(drop=True)
        
        # Load feature matches
        with open(self.feature_matches_json, 'r') as f:
            self.feature_matches = json.load(f)
        
        logger.info(f"Loaded {len(self.feature_matches)} feature match pairs")
        return self.df, self.feature_matches
    
    def build_image_graph(self) -> nx.Graph:
        """Build graph of image connections based on feature matches"""
        logger.info("Building image connectivity graph...")
        
        # Create filename mapping
        filename_map = {}
        for _, row in self.df.iterrows():
            filename = row['filename']
            base_name = filename.replace('.DNG', '')
            filename_map[base_name] = filename
        
        # Build graph
        graph = nx.Graph()
        
        # Add all images as nodes
        for filename in filename_map.values():
            graph.add_node(filename)
        
        # Add edges based on feature matches
        for match_key, match_data in self.feature_matches.items():
            matches = match_data.get('matches', [])
            if len(matches) < 20:  # Require minimum match quality
                continue
            
            img1_name = match_data['image1']
            img2_name = match_data['image2']
            
            # Map to actual filenames
            img1_actual = filename_map.get(img1_name, img1_name)
            img2_actual = filename_map.get(img2_name, img2_name)
            
            if img1_actual in graph and img2_actual in graph:
                # Weight by number of inlier matches
                weight = len(matches)
                graph.add_edge(img1_actual, img2_actual, 
                             weight=weight, matches=matches, match_data=match_data)
        
        logger.info(f"Built graph with {graph.number_of_nodes()} nodes and {graph.number_of_edges()} edges")
        self.image_graph = graph
        return graph
    
    def select_reference_image(self) -> str:
        """Select reference image (most connected node)"""
        if self.image_graph is None:
            self.build_image_graph()
        
        # Find node with highest degree (most connections)
        degrees = dict(self.image_graph.degree())
        reference = max(degrees, key=degrees.get)
        
        logger.info(f"Selected reference image: {reference} (degree: {degrees[reference]})")
        self.reference_image = reference
        return reference
    
    def calculate_transforms_from_reference(self) -> Dict[str, np.ndarray]:
        """Calculate transformation matrices from reference image using BFS"""
        if self.reference_image is None:
            self.select_reference_image()
        
        logger.info("Calculating transformations from reference image...")
        
        transforms = {self.reference_image: np.eye(3, dtype=np.float32)}
        visited = {self.reference_image}
        queue = [self.reference_image]
        
        while queue:
            current_image = queue.pop(0)
            current_transform = transforms[current_image]
            
            # Process all neighbors
            for neighbor in self.image_graph.neighbors(current_image):
                if neighbor in visited:
                    continue
                
                # Get edge data
                edge_data = self.image_graph[current_image][neighbor]
                matches = edge_data['matches']
                
                # Calculate relative transformation
                relative_transform = self._calculate_pairwise_transform(
                    current_image, neighbor, matches
                )
                
                if relative_transform is not None:
                    # Chain transformations
                    neighbor_transform = current_transform @ relative_transform
                    transforms[neighbor] = neighbor_transform
                    visited.add(neighbor)
                    queue.append(neighbor)
                    
                    logger.debug(f"Calculated transform for {neighbor} via {current_image}")
        
        logger.info(f"Calculated transforms for {len(transforms)} images")
        self.image_transforms = transforms
        return transforms
    
    def _calculate_pairwise_transform(self, img1: str, img2: str, matches: List[Dict]) -> Optional[np.ndarray]:
        """Calculate transformation matrix between two images"""
        if len(matches) < 8:  # Need minimum points for homography
            return None
        
        # Extract point correspondences
        pts1 = np.array([[m['pt1'][0], m['pt1'][1]] for m in matches], dtype=np.float32)
        pts2 = np.array([[m['pt2'][0], m['pt2'][1]] for m in matches], dtype=np.float32)
        
        try:
            # Calculate homography with RANSAC
            homography, mask = cv2.findHomography(
                pts2, pts1,  # Transform img2 points to img1 coordinate system
                cv2.RANSAC,
                ransacReprojThreshold=5.0,
                confidence=0.99,
                maxIters=2000
            )
            
            if homography is not None:
                # Count inliers
                inliers = np.sum(mask)
                inlier_ratio = inliers / len(matches)
                
                if inlier_ratio > 0.3:  # Require good inlier ratio
                    return homography.astype(np.float32)
            
        except Exception as e:
            logger.warning(f"Failed to calculate homography between {img1} and {img2}: {e}")
        
        return None
    
    def create_mosaic(self, output_path: str, max_images: int = None, 
                     target_size: Tuple[int, int] = (8000, 6000)) -> str:
        """Create pure feature-based mosaic"""
        logger.info("Creating pure feature-based mosaic...")
        
        # Load data and build graph
        self.load_data()
        
        # Limit images if specified
        if max_images and len(self.df) > max_images:
            self.df = self.df.head(max_images).copy()
            logger.info(f"Limited to {max_images} images")
        
        # Build connectivity graph
        self.build_image_graph()
        
        # Calculate transformations
        transforms = self.calculate_transforms_from_reference()
        
        if len(transforms) < 2:
            raise ValueError("Insufficient connected images for mosaic generation")
        
        # Create mosaic canvas
        mosaic_width, mosaic_height = target_size
        mosaic = np.zeros((mosaic_height, mosaic_width, 3), dtype=np.float32)
        weight_map = np.zeros((mosaic_height, mosaic_width), dtype=np.float32)
        
        # Calculate canvas bounds and scaling
        canvas_transform = self._calculate_canvas_transform(transforms, target_size)
        
        # Process each image with calculated transform
        successful_placements = 0
        for filename, transform in transforms.items():
            # Load image
            img = self._load_image(filename)
            if img is None:
                continue
            
            # Combine with canvas transform
            final_transform = canvas_transform @ transform
            
            # Place image in mosaic
            if self._place_transformed_image(img, final_transform, mosaic, weight_map):
                successful_placements += 1
                logger.debug(f"Placed image: {filename}")
        
        # Normalize mosaic
        valid_mask = weight_map > 0
        mosaic[valid_mask] = mosaic[valid_mask] / weight_map[valid_mask, np.newaxis]
        
        # Convert to uint8 and save
        mosaic = np.clip(mosaic, 0, 255).astype(np.uint8)
        
        # Save mosaic
        output_path = Path(output_path)
        mosaic_pil = Image.fromarray(mosaic)
        mosaic_pil.save(output_path, format='PNG', optimize=True)
        
        logger.info(f"Pure feature-based mosaic completed: {successful_placements}/{len(transforms)} images placed")
        logger.info(f"Mosaic saved: {output_path}")
        
        return str(output_path)
    
    def _calculate_canvas_transform(self, transforms: Dict[str, np.ndarray], 
                                  target_size: Tuple[int, int]) -> np.ndarray:
        """Calculate transformation to fit all images in canvas"""
        # Assume standard image size for bounds calculation
        img_width, img_height = 4000, 3000
        
        # Calculate bounds of all transformed images
        all_corners = []
        for transform in transforms.values():
            # Image corners in original coordinate system
            corners = np.array([
                [0, 0, 1],
                [img_width, 0, 1],
                [img_width, img_height, 1],
                [0, img_height, 1]
            ]).T
            
            # Transform corners
            transformed_corners = transform @ corners
            transformed_corners = transformed_corners[:2] / transformed_corners[2]  # Normalize
            all_corners.extend(transformed_corners.T)
        
        all_corners = np.array(all_corners)
        
        # Calculate bounds
        min_x, min_y = all_corners.min(axis=0)
        max_x, max_y = all_corners.max(axis=0)
        
        # Calculate scale to fit in target canvas
        content_width = max_x - min_x
        content_height = max_y - min_y
        
        scale_x = target_size[0] * 0.9 / content_width  # 90% of canvas
        scale_y = target_size[1] * 0.9 / content_height
        scale = min(scale_x, scale_y)
        
        # Calculate translation to center content
        center_x = target_size[0] / 2
        center_y = target_size[1] / 2
        content_center_x = (min_x + max_x) / 2
        content_center_y = (min_y + max_y) / 2
        
        # Create canvas transformation matrix
        canvas_transform = np.array([
            [scale, 0, center_x - content_center_x * scale],
            [0, scale, center_y - content_center_y * scale],
            [0, 0, 1]
        ], dtype=np.float32)
        
        logger.info(f"Canvas transform: scale={scale:.4f}, bounds=({content_width:.1f}x{content_height:.1f})")
        return canvas_transform
    
    def _place_transformed_image(self, img: np.ndarray, transform: np.ndarray,
                               mosaic: np.ndarray, weight_map: np.ndarray) -> bool:
        """Place transformed image in mosaic with blending"""
        mosaic_h, mosaic_w = mosaic.shape[:2]
        
        # Warp image to mosaic coordinate system
        try:
            warped = cv2.warpPerspective(img, transform, (mosaic_w, mosaic_h),
                                       flags=cv2.INTER_LINEAR)
            
            # Create mask for valid pixels
            mask = np.ones((img.shape[0], img.shape[1]), dtype=np.uint8) * 255
            warped_mask = cv2.warpPerspective(mask, transform, (mosaic_w, mosaic_h),
                                            flags=cv2.INTER_LINEAR)
            
            # Convert to float for blending
            warped = warped.astype(np.float32)
            warped_mask = warped_mask.astype(np.float32) / 255.0
            
            # Create distance-based weights for smooth blending
            valid_pixels = warped_mask > 0.1
            if not np.any(valid_pixels):
                return False
            
            # Simple center-weighted blending
            img_h, img_w = img.shape[:2]
            y_coords, x_coords = np.ogrid[:mosaic_h, :mosaic_w]
            
            # Find image center in mosaic coordinates
            center_orig = np.array([[img_w/2, img_h/2, 1]]).T
            center_mosaic = transform @ center_orig
            center_mosaic = center_mosaic[:2] / center_mosaic[2]
            
            # Distance-based weights
            distances = np.sqrt((x_coords - center_mosaic[0])**2 + (y_coords - center_mosaic[1])**2)
            max_distance = max(img_w, img_h) / 2
            weights = np.exp(-distances / max_distance) * warped_mask
            
            # Apply weighted blending
            valid_mask = weights > 0.01
            mosaic[valid_mask] += warped[valid_mask] * weights[valid_mask, np.newaxis]
            weight_map[valid_mask] += weights[valid_mask]
            
            return True
            
        except Exception as e:
            logger.warning(f"Failed to place transformed image: {e}")
            return False
    
    def _load_image(self, filename: str, target_width: int = 1200) -> Optional[np.ndarray]:
        """Load and resize image for mosaic processing"""
        image_path = self.image_directory / filename
        
        if not image_path.exists():
            # Try with .DNG extension
            image_path = self.image_directory / f"{filename}.DNG"
            if not image_path.exists():
                logger.warning(f"Image not found: {filename}")
                return None
        
        try:
            with Image.open(image_path) as img:
                if img.mode != 'RGB':
                    img = img.convert('RGB')
                
                # Resize for performance while maintaining quality
                width, height = img.size
                if width > target_width:
                    new_height = int(height * target_width / width)
                    img = img.resize((target_width, new_height), Image.Resampling.LANCZOS)
                
                return np.array(img)
        
        except Exception as e:
            logger.warning(f"Failed to load {filename}: {e}")
            return None


def main():
    """Test the pure feature stitcher"""
    stitcher = PureFeatureStitcher(
        metadata_csv="image_metadata_with_xmp_corrected.csv",
        image_directory="/Users/aaroncelestian/Library/CloudStorage/Dropbox/Python/DroneDEM/assets",
        feature_matches_json="feature_matching/feature_matches.json"
    )
    
    try:
        output_path = stitcher.create_mosaic(
            output_path="pure_feature_mosaic.png",
            max_images=50,
            target_size=(8000, 6000)
        )
        print(f"Pure feature-based mosaic saved: {output_path}")
        
    except Exception as e:
        print(f"Error creating mosaic: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
