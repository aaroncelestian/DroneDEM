#!/usr/bin/env python3
"""
Feature-Based Mosaic Generator for Drone Survey Data
Uses existing feature matches to create properly aligned mosaics with overlap detection
"""

import cv2
import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
import json
from typing import List, Tuple, Optional, Dict, Set
import logging
from PIL import Image
import networkx as nx
from collections import defaultdict
import gc

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class FeatureBasedMosaicGenerator:
    """
    Feature-based mosaic generator that uses existing feature matches for proper image alignment
    """
    
    def __init__(self, metadata_csv: str, image_directory: str, feature_matches_json: str,
                 max_images: int = None):
        """
        Initialize feature-based mosaic generator
        
        Parameters:
        -----------
        metadata_csv : str
            Path to CSV file containing image metadata with GPS coordinates
        image_directory : str
            Directory containing the drone images
        feature_matches_json : str
            Path to JSON file containing feature matches from feature matching pipeline
        max_images : int, optional
            Maximum number of images to use for mosaic (None for all)
        """
        self.metadata_csv = metadata_csv
        self.image_directory = Path(image_directory)
        self.feature_matches_json = feature_matches_json
        self.max_images = max_images
        self.df = None
        self.feature_matches = None
        self.overlap_graph = None
        self.image_transforms = {}
        self.reference_image = None
        
    def load_metadata(self) -> pd.DataFrame:
        """Load and filter metadata for nadir images with GPS coordinates"""
        logger.info("Loading metadata...")
        self.df = pd.read_csv(self.metadata_csv)
        
        # Filter for images with valid GPS coordinates
        gps_data = self.df.dropna(subset=['latitude', 'longitude']).copy()
        
        if gps_data.empty:
            raise ValueError("No valid GPS coordinates found in metadata!")
        
        # Use nadir_image column if available (from gimbal pitch filtering)
        if 'nadir_image' in gps_data.columns:
            nadir_count_before = len(gps_data)
            gps_data = gps_data[gps_data['nadir_image'] == True].copy()
            logger.info(f"Filtered to {len(gps_data)} nadir images (from {nadir_count_before} total)")
        elif 'gimbal_pitch_degree' in gps_data.columns:
            # Use gimbal_pitch_degree column for filtering
            has_gimbal_data = gps_data['gimbal_pitch_degree'].notna().any()
            if has_gimbal_data:
                nadir_count_before = len(gps_data)
                nadir_mask = (gps_data['gimbal_pitch_degree'].notna() & 
                             (gps_data['gimbal_pitch_degree'] >= -95) & 
                             (gps_data['gimbal_pitch_degree'] <= -85))
                gps_data = gps_data[nadir_mask].copy()
                logger.info(f"Filtered to {len(gps_data)} nadir images using gimbal pitch (from {nadir_count_before} total)")
        
        if gps_data.empty:
            raise ValueError("No nadir images found after filtering!")
        
        # Limit number of images if specified
        if self.max_images and len(gps_data) > self.max_images:
            # Sample evenly across the dataset
            indices = np.linspace(0, len(gps_data)-1, self.max_images, dtype=int)
            gps_data = gps_data.iloc[indices].copy()
            logger.info(f"Sampled {self.max_images} images for mosaic generation")
        
        self.df = gps_data.reset_index(drop=True)
        return self.df
    
    def load_feature_matches(self) -> Dict:
        """Load feature matches from JSON file"""
        logger.info("Loading feature matches...")
        
        with open(self.feature_matches_json, 'r') as f:
            self.feature_matches = json.load(f)
        
        logger.info(f"Loaded {len(self.feature_matches)} feature match pairs")
        return self.feature_matches
    
    def build_overlap_graph(self) -> nx.Graph:
        """Build a graph of overlapping images based on feature matches"""
        logger.info("Building overlap graph from feature matches...")
        
        if self.feature_matches is None:
            self.load_feature_matches()
        
        if self.df is None:
            self.load_metadata()
        
        # Create set of available image filenames (without extension)
        available_images = set()
        filename_to_stem = {}  # Map from stem to full filename
        
        for _, row in self.df.iterrows():
            filename = row['filename']
            # Remove extension to match feature match keys
            image_name = Path(filename).stem
            available_images.add(image_name)
            filename_to_stem[image_name] = filename
        
        logger.info(f"Available images in metadata: {len(available_images)}")
        
        # Check what image names are in feature matches
        feature_match_images = set()
        for match_data in self.feature_matches.values():
            feature_match_images.add(match_data['image1'])
            feature_match_images.add(match_data['image2'])
        
        logger.info(f"Images in feature matches: {len(feature_match_images)}")
        
        # Find intersection
        common_images = available_images.intersection(feature_match_images)
        logger.info(f"Common images between metadata and feature matches: {len(common_images)}")
        
        if len(common_images) < 2:
            logger.warning("Very few common images found. Checking for partial matches...")
            # Try partial matching for debugging
            sample_metadata = list(available_images)[:5]
            sample_features = list(feature_match_images)[:5]
            logger.info(f"Sample metadata names: {sample_metadata}")
            logger.info(f"Sample feature match names: {sample_features}")
        
        # Build graph
        self.overlap_graph = nx.Graph()
        
        # Add common images as nodes
        for image_name in common_images:
            self.overlap_graph.add_node(image_name)
        
        # Add edges for overlapping images
        overlap_count = 0
        match_quality_stats = []
        
        for match_key, match_data in self.feature_matches.items():
            image1 = match_data['image1']
            image2 = match_data['image2']
            
            # Only include if both images are in our filtered dataset
            if image1 in common_images and image2 in common_images:
                num_inliers = match_data['num_matches_inliers']
                match_quality_stats.append(num_inliers)
                
                # Use very low threshold to capture any reasonable matches
                if num_inliers >= 10:  # Very low threshold for testing
                    self.overlap_graph.add_edge(image1, image2, 
                                              weight=num_inliers,
                                              match_data=match_data)
                    overlap_count += 1
        
        # Log match quality statistics
        if match_quality_stats:
            logger.info(f"Match quality stats - Min: {min(match_quality_stats)}, "
                       f"Max: {max(match_quality_stats)}, "
                       f"Mean: {np.mean(match_quality_stats):.1f}, "
                       f"Matches with >=10 inliers: {sum(1 for x in match_quality_stats if x >= 10)}")
        else:
            logger.warning("No match quality statistics available")
        
        logger.info(f"Built overlap graph with {len(self.overlap_graph.nodes)} images and {overlap_count} overlaps")
        
        # Find largest connected component
        if len(self.overlap_graph.nodes) > 0:
            components = list(nx.connected_components(self.overlap_graph))
            if components:
                largest_cc = max(components, key=len)
                logger.info(f"Largest connected component has {len(largest_cc)} images")
                
                # Filter to largest connected component for better stitching
                self.overlap_graph = self.overlap_graph.subgraph(largest_cc).copy()
        
        return self.overlap_graph
    
    def select_reference_image(self) -> str:
        """Select reference image (most connected image in overlap graph)"""
        if self.overlap_graph is None:
            self.build_overlap_graph()
        
        if len(self.overlap_graph.nodes) == 0:
            raise ValueError("No overlapping images found in feature matches!")
        
        # Select image with most connections (highest degree)
        degrees = dict(self.overlap_graph.degree())
        self.reference_image = max(degrees.keys(), key=lambda x: degrees[x])
        
        logger.info(f"Selected reference image: {self.reference_image} (degree: {degrees[self.reference_image]})")
        return self.reference_image
    
    def calculate_image_transforms(self) -> Dict[str, np.ndarray]:
        """Calculate homography transforms for all images relative to reference"""
        logger.info("Calculating image transforms...")
        
        if self.overlap_graph is None:
            self.build_overlap_graph()
        
        if self.reference_image is None:
            self.select_reference_image()
        
        # Initialize transforms dictionary
        self.image_transforms = {}
        self.image_transforms[self.reference_image] = np.eye(3)  # Identity for reference
        
        # Use BFS to propagate transforms from reference image
        visited = set([self.reference_image])
        queue = [self.reference_image]
        
        while queue:
            current_image = queue.pop(0)
            current_transform = self.image_transforms[current_image]
            
            # Check all neighbors
            for neighbor in self.overlap_graph.neighbors(current_image):
                if neighbor not in visited:
                    # Get match data
                    edge_data = self.overlap_graph[current_image][neighbor]
                    match_data = edge_data['match_data']
                    
                    # Calculate homography between current and neighbor
                    homography = self._calculate_homography_from_matches(match_data, 
                                                                       current_image, neighbor)
                    
                    if homography is not None:
                        # Compose transforms: neighbor_to_ref = current_to_ref * neighbor_to_current
                        self.image_transforms[neighbor] = current_transform @ homography
                        visited.add(neighbor)
                        queue.append(neighbor)
        
        logger.info(f"Calculated transforms for {len(self.image_transforms)} images")
        return self.image_transforms
    
    def _calculate_homography_from_matches(self, match_data: Dict, image1: str, image2: str) -> Optional[np.ndarray]:
        """Calculate homography from feature match data"""
        try:
            matches = match_data['matches']
            
            if len(matches) < 4:
                return None
            
            # Extract point correspondences
            pts1 = []
            pts2 = []
            
            for match in matches:
                pts1.append(match['pt1'])
                pts2.append(match['pt2'])
            
            pts1 = np.array(pts1, dtype=np.float32)
            pts2 = np.array(pts2, dtype=np.float32)
            
            # Determine which image is which based on match_data
            if match_data['image1'] == image1:
                # pts1 is image1, pts2 is image2
                src_pts = pts2  # We want transform from image2 to image1
                dst_pts = pts1
            else:
                # pts1 is image2, pts2 is image1  
                src_pts = pts1  # We want transform from image1 to image2
                dst_pts = pts2
            
            # Calculate homography using RANSAC
            homography, mask = cv2.findHomography(src_pts, dst_pts, 
                                                cv2.RANSAC, 
                                                ransacReprojThreshold=5.0,
                                                confidence=0.99)
            
            return homography
            
        except Exception as e:
            logger.warning(f"Failed to calculate homography between {image1} and {image2}: {e}")
            return None
    
    def load_image(self, image_name: str, target_size: Tuple[int, int] = None) -> Optional[np.ndarray]:
        """Load image by name"""
        # Find the full filename in metadata
        matching_rows = self.df[self.df['filename'].str.contains(image_name)]
        
        if matching_rows.empty:
            logger.warning(f"Image {image_name} not found in metadata")
            return None
        
        filename = matching_rows.iloc[0]['filename']
        image_path = self.image_directory / filename
        
        if not image_path.exists():
            logger.warning(f"Image file not found: {image_path}")
            return None
        
        try:
            # Load with PIL for better format support
            with Image.open(image_path) as img:
                if img.mode != 'RGB':
                    img = img.convert('RGB')
                
                if target_size:
                    img = img.resize(target_size, Image.Resampling.LANCZOS)
                
                return np.array(img)
                
        except Exception as e:
            logger.warning(f"Failed to load image {image_path}: {e}")
            return None
    
    def create_feature_based_mosaic(self, output_size: Tuple[int, int] = (4000, 3000)) -> np.ndarray:
        """
        Create mosaic using feature-based alignment
        
        Parameters:
        -----------
        output_size : tuple
            Size of the output mosaic (width, height)
            
        Returns:
        --------
        np.ndarray : The aligned mosaic image
        """
        logger.info("Creating feature-based mosaic...")
        
        # Calculate transforms if not done already
        if not self.image_transforms:
            self.calculate_image_transforms()
        
        if not self.image_transforms:
            raise ValueError("No image transforms calculated - insufficient feature matches")
        
        # Initialize mosaic canvas
        mosaic_width, mosaic_height = output_size
        mosaic = np.zeros((mosaic_height, mosaic_width, 3), dtype=np.float32)
        weight_map = np.zeros((mosaic_height, mosaic_width), dtype=np.float32)
        
        # Load reference image to determine scale
        ref_img = self.load_image(self.reference_image)
        if ref_img is None:
            raise ValueError(f"Could not load reference image: {self.reference_image}")
        
        ref_height, ref_width = ref_img.shape[:2]
        
        # Calculate scale to fit in mosaic
        scale_x = mosaic_width / (ref_width * 2)  # Allow for expansion
        scale_y = mosaic_height / (ref_height * 2)
        scale = min(scale_x, scale_y)
        
        # Create scaling transform
        scale_transform = np.array([
            [scale, 0, mosaic_width // 4],
            [0, scale, mosaic_height // 4],
            [0, 0, 1]
        ], dtype=np.float32)
        
        # Process each image
        successful_placements = 0
        
        for image_name, transform in self.image_transforms.items():
            logger.info(f"Processing image: {image_name}")
            
            # Load image
            img = self.load_image(image_name)
            if img is None:
                continue
            
            # Combine transforms: scale * transform
            final_transform = scale_transform @ transform
            
            # Warp image to mosaic coordinate system
            warped = cv2.warpPerspective(img, final_transform, 
                                       (mosaic_width, mosaic_height),
                                       flags=cv2.INTER_LINEAR)
            
            # Create mask for valid pixels
            mask = np.ones((img.shape[0], img.shape[1]), dtype=np.uint8) * 255
            warped_mask = cv2.warpPerspective(mask, final_transform,
                                            (mosaic_width, mosaic_height),
                                            flags=cv2.INTER_LINEAR)
            
            # Convert to float for blending
            warped = warped.astype(np.float32)
            warped_mask = warped_mask.astype(np.float32) / 255.0
            
            # Create distance-based weights for smooth blending
            # Distance from edges
            h, w = warped_mask.shape
            y_coords, x_coords = np.ogrid[:h, :w]
            
            # Find valid region bounds
            valid_pixels = warped_mask > 0.1
            if not np.any(valid_pixels):
                continue
            
            valid_y, valid_x = np.where(valid_pixels)
            min_y, max_y = valid_y.min(), valid_y.max()
            min_x, max_x = valid_x.min(), valid_x.max()
            
            # Create distance weights within valid region
            center_y = (min_y + max_y) / 2
            center_x = (min_x + max_x) / 2
            
            # Distance from center, normalized
            dist_y = np.abs(y_coords - center_y) / max(1, (max_y - min_y) / 2)
            dist_x = np.abs(x_coords - center_x) / max(1, (max_x - min_x) / 2)
            distance = np.sqrt(dist_x**2 + dist_y**2)
            
            # Create weight (higher at center, lower at edges)
            weight = np.exp(-distance * 1.5) * warped_mask
            
            # Apply weighted blending
            valid_mask = weight > 0.01
            mosaic[valid_mask] += warped[valid_mask] * weight[valid_mask, np.newaxis]
            weight_map[valid_mask] += weight[valid_mask]
            
            successful_placements += 1
            
            # Clean up memory
            del warped, warped_mask, weight
            gc.collect()
        
        # Normalize by weights
        valid_mask = weight_map > 0
        mosaic[valid_mask] = mosaic[valid_mask] / weight_map[valid_mask, np.newaxis]
        
        # Convert back to uint8
        mosaic = np.clip(mosaic, 0, 255).astype(np.uint8)
        
        logger.info(f"Successfully placed {successful_placements}/{len(self.image_transforms)} images")
        
        return mosaic
    
    def save_mosaic(self, output_path: str, mosaic_size: Tuple[int, int] = (4000, 3000)) -> str:
        """
        Generate and save feature-based mosaic
        
        Parameters:
        -----------
        output_path : str
            Path to save the mosaic image
        mosaic_size : tuple
            Size of the output mosaic
            
        Returns:
        --------
        str : Path to saved mosaic
        """
        logger.info("Generating feature-based mosaic...")
        
        # Create mosaic
        mosaic = self.create_feature_based_mosaic(mosaic_size)
        
        # Save as high-quality PNG
        output_path = Path(output_path)
        mosaic_pil = Image.fromarray(mosaic)
        mosaic_pil.save(output_path, format='PNG', optimize=True)
        
        logger.info(f"Feature-based mosaic saved: {output_path}")
        return str(output_path)
    
    def generate_overlap_report(self, output_dir: str) -> str:
        """Generate a report about image overlaps and stitching"""
        if self.overlap_graph is None:
            self.build_overlap_graph()
        
        report_path = Path(output_dir) / "feature_based_mosaic_report.txt"
        
        with open(report_path, 'w') as f:
            f.write("FEATURE-BASED MOSAIC GENERATION REPORT\n")
            f.write("=" * 50 + "\n\n")
            
            f.write("OVERLAP ANALYSIS\n")
            f.write("-" * 20 + "\n")
            f.write(f"Total images in dataset: {len(self.df) if self.df is not None else 0}\n")
            f.write(f"Images with feature matches: {len(self.overlap_graph.nodes)}\n")
            f.write(f"Overlap connections: {len(self.overlap_graph.edges)}\n")
            
            if self.reference_image:
                f.write(f"Reference image: {self.reference_image}\n")
            
            f.write(f"\nTRANSFORM CALCULATION\n")
            f.write("-" * 20 + "\n")
            f.write(f"Images with calculated transforms: {len(self.image_transforms)}\n")
            
            # Connected components analysis
            components = list(nx.connected_components(self.overlap_graph))
            f.write(f"Connected components: {len(components)}\n")
            
            if components:
                largest_component = max(components, key=len)
                f.write(f"Largest component size: {len(largest_component)}\n")
            
            f.write(f"\nFEATURE MATCH QUALITY\n")
            f.write("-" * 20 + "\n")
            
            # Analyze match quality
            match_counts = []
            for _, edge_data in self.overlap_graph.edges(data=True):
                match_counts.append(edge_data['weight'])
            
            if match_counts:
                f.write(f"Average inlier matches per overlap: {np.mean(match_counts):.1f}\n")
                f.write(f"Minimum inlier matches: {np.min(match_counts)}\n")
                f.write(f"Maximum inlier matches: {np.max(match_counts)}\n")
            
            f.write(f"\nSTITCHING METHOD\n")
            f.write("-" * 20 + "\n")
            f.write("- Uses feature matches for precise image alignment\n")
            f.write("- Homography-based geometric transformation\n")
            f.write("- Distance-weighted blending for seamless overlaps\n")
            f.write("- RANSAC-based outlier rejection\n")
            f.write("- Connected component analysis for optimal stitching\n")
        
        logger.info(f"Overlap report saved to: {report_path}")
        return str(report_path)


def main():
    """Example usage of the Feature-Based Mosaic Generator"""
    # Initialize generator
    generator = FeatureBasedMosaicGenerator(
        metadata_csv="image_metadata_with_xmp_corrected_gps_coordinates.csv",
        image_directory="path/to/images",
        feature_matches_json="feature_matching/feature_matches.json",
        max_images=100  # Limit for testing
    )
    
    try:
        # Load data
        generator.load_metadata()
        generator.load_feature_matches()
        
        # Build overlap graph
        generator.build_overlap_graph()
        
        # Create and save mosaic
        print("Creating feature-based mosaic...")
        output_path = generator.save_mosaic("feature_based_mosaic.png", (4000, 3000))
        print(f"Mosaic saved: {output_path}")
        
        # Generate report
        generator.generate_overlap_report(".")
        
    except Exception as e:
        print(f"Error creating feature-based mosaic: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
