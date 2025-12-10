#!/usr/bin/env python3
"""
Constrained Feature Aligner with Neighbor Weighting and Validation
Addresses issues with unconstrained transformations and poor feature matching
"""

import cv2
import numpy as np
import pandas as pd
from pathlib import Path
import logging
from typing import List, Tuple, Optional, Dict
import utm
from scipy.spatial.distance import cdist
from sklearn.neighbors import NearestNeighbors

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ConstrainedFeatureAligner:
    """
    Improved alignment with constraints and validation:
    1. Transformation constraints (max scale, rotation limits)
    2. Neighbor weighting and smoothing
    3. Feature quality validation
    4. Multi-scale feature detection for better terrain matching
    """
    
    def __init__(self, metadata_csv: str, image_directory: str):
        self.metadata_csv = metadata_csv
        self.image_directory = Path(image_directory)
        
        self.df = None
        self.image_positions = {}
        self.image_transforms = {}
        self.neighbor_graph = {}
        
        # Transformation constraints
        self.max_scale_change = 0.2  # ±20% scale change max
        self.max_rotation_change = 15.0  # ±15 degrees max
        self.max_translation_pixels = 100  # Max translation per iteration
        
        # Feature detection parameters
        self.feature_cache = {}
        self.match_cache = {}
        
    def load_data(self):
        """Load metadata and build neighbor graph"""
        logger.info("Loading metadata and building spatial relationships...")
        
        self.df = pd.read_csv(self.metadata_csv)
        self.df = self.df.dropna(subset=['latitude', 'longitude']).copy()
        
        # Convert to UTM
        utm_coords = []
        for _, row in self.df.iterrows():
            utm_x, utm_y, _, _ = utm.from_latlon(row['latitude'], row['longitude'])
            utm_coords.append((utm_x, utm_y))
        
        self.df['utm_x'] = [coord[0] for coord in utm_coords]
        self.df['utm_y'] = [coord[1] for coord in utm_coords]
        
        # Build neighbor graph for constraint propagation
        self._build_neighbor_graph()
        
        # Initialize positions
        self._initialize_positions()
        
        logger.info(f"Loaded {len(self.df)} images with neighbor relationships")
    
    def _build_neighbor_graph(self, max_neighbors: int = 8):
        """Build spatial neighbor graph for constraint propagation"""
        positions = np.array([[row['utm_x'], row['utm_y']] for _, row in self.df.iterrows()])
        filenames = self.df['filename'].tolist()
        
        # Use k-nearest neighbors to find spatial relationships
        nbrs = NearestNeighbors(n_neighbors=min(max_neighbors + 1, len(positions))).fit(positions)
        distances, indices = nbrs.kneighbors(positions)
        
        for i, filename in enumerate(filenames):
            neighbors = []
            for j in range(1, len(indices[i])):  # Skip self (index 0)
                neighbor_idx = indices[i][j]
                neighbor_filename = filenames[neighbor_idx]
                distance = distances[i][j]
                neighbors.append((neighbor_filename, distance))
            
            self.neighbor_graph[filename] = neighbors
    
    def _initialize_positions(self):
        """Initialize GPS-based positions with proper scaling"""
        min_x, max_x = self.df['utm_x'].min(), self.df['utm_x'].max()
        min_y, max_y = self.df['utm_y'].min(), self.df['utm_y'].max()
        
        canvas_size = (6000, 4500)
        scale_x = canvas_size[0] / (max_x - min_x)
        scale_y = canvas_size[1] / (max_y - min_y)
        scale = min(scale_x, scale_y) * 0.8
        
        for _, row in self.df.iterrows():
            pixel_x = int((row['utm_x'] - min_x) * scale)
            pixel_y = int((max_y - row['utm_y']) * scale)
            
            rotation = 0
            if 'flight_heading' in row and pd.notna(row['flight_heading']):
                rotation = float(row['flight_heading'])
            
            self.image_positions[row['filename']] = {
                'x': pixel_x, 'y': pixel_y, 'rotation': rotation, 'scale': 1.0
            }
    
    def extract_enhanced_features(self, filename: str) -> Optional[Tuple]:
        """Enhanced SIFT feature detection optimized for coastline/terrain matching"""
        if filename in self.feature_cache:
            return self.feature_cache[filename]
        
        img = self._load_image(filename, target_width=800)
        if img is None:
            return None
        
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Use SIFT exclusively for consistent, high-quality features
        # Optimized parameters for coastline and terrain features
        sift = cv2.SIFT_create(
            nfeatures=1500,           # More features for better coverage
            contrastThreshold=0.015,  # Lower threshold for subtle terrain features
            edgeThreshold=8,          # Good edge response for coastlines
            sigma=1.6                 # Standard sigma for scale-space
        )
        
        keypoints, descriptors = sift.detectAndCompute(gray, None)
        
        if descriptors is None or len(descriptors) < 50:
            return None
        
        result = (keypoints, descriptors)
        self.feature_cache[filename] = result
        return result
    
    def validate_transformation(self, img1: str, img2: str, homography: np.ndarray) -> Tuple[bool, float]:
        """Validate transformation quality and compute confidence score"""
        if homography is None:
            return False, 0.0
        
        # Decompose homography
        try:
            # Extract transformation components
            tx, ty = homography[0, 2], homography[1, 2]
            
            # Scale factors
            scale_x = np.sqrt(homography[0, 0]**2 + homography[1, 0]**2)
            scale_y = np.sqrt(homography[0, 1]**2 + homography[1, 1]**2)
            avg_scale = (scale_x + scale_y) / 2
            
            # Rotation
            rotation = np.arctan2(homography[1, 0], homography[0, 0]) * 180 / np.pi
            
            # Validation checks
            translation_magnitude = np.sqrt(tx**2 + ty**2)
            scale_change = abs(avg_scale - 1.0)
            rotation_magnitude = abs(rotation)
            
            # Check constraints
            valid_translation = translation_magnitude < self.max_translation_pixels
            valid_scale = scale_change < self.max_scale_change
            valid_rotation = rotation_magnitude < self.max_rotation_change
            
            # Compute confidence score
            confidence = 1.0
            if not valid_translation:
                confidence *= 0.5
            if not valid_scale:
                confidence *= 0.3  # Heavy penalty for scale violations
            if not valid_rotation:
                confidence *= 0.7
            
            # Additional penalties for extreme values
            confidence *= max(0.1, 1.0 - translation_magnitude / (self.max_translation_pixels * 2))
            confidence *= max(0.1, 1.0 - scale_change / (self.max_scale_change * 2))
            
            is_valid = valid_translation and valid_scale and valid_rotation
            
            return is_valid, confidence
            
        except Exception as e:
            logger.warning(f"Transformation validation failed: {e}")
            return False, 0.0
    
    def calculate_constrained_homography(self, img1: str, img2: str) -> Optional[Tuple[np.ndarray, float]]:
        """Calculate homography with validation and constraints"""
        cache_key = tuple(sorted([img1, img2]))
        if cache_key in self.match_cache:
            return self.match_cache[cache_key]
        
        # Extract features
        features1 = self.extract_enhanced_features(img1)
        features2 = self.extract_enhanced_features(img2)
        
        if not features1 or not features2:
            self.match_cache[cache_key] = None
            return None
        
        kp1, desc1 = features1
        kp2, desc2 = features2
        
        # Feature matching with FLANN (better for SIFT descriptors)
        FLANN_INDEX_KDTREE = 1
        index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
        search_params = dict(checks=50)
        flann = cv2.FlannBasedMatcher(index_params, search_params)
        
        try:
            matches = flann.knnMatch(desc1, desc2, k=2)
        except Exception:
            self.match_cache[cache_key] = None
            return None
        
        # Improved ratio test for better quality matches
        good_matches = []
        for match_pair in matches:
            if len(match_pair) == 2:
                m, n = match_pair
                if m.distance < 0.75 * n.distance:  # Stricter ratio test
                    good_matches.append(m)
        
        if len(good_matches) < 12:  # Higher threshold for quality
            self.match_cache[cache_key] = None
            return None
        
        # Extract matched points
        pts1 = np.float32([kp1[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
        pts2 = np.float32([kp2[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)
        
        # Calculate homography with stricter RANSAC
        homography, mask = cv2.findHomography(
            pts1, pts2, 
            cv2.RANSAC, 
            ransacReprojThreshold=2.0,  # Stricter threshold
            maxIters=2000,
            confidence=0.995
        )
        
        if homography is None or np.sum(mask) < 8:
            self.match_cache[cache_key] = None
            return None
        
        # Validate transformation
        is_valid, confidence = self.validate_transformation(img1, img2, homography)
        
        if not is_valid or confidence < 0.3:
            self.match_cache[cache_key] = None
            return None
        
        result = (homography, confidence)
        self.match_cache[cache_key] = result
        return result
    
    def _load_image(self, filename: str, target_width: int = 800) -> Optional[np.ndarray]:
        """Load image with proper error handling"""
        possible_paths = [
            self.image_directory / filename,
            Path(filename) if Path(filename).exists() else None,
        ]
        
        for image_path in possible_paths:
            if image_path and image_path.exists():
                try:
                    img = cv2.imread(str(image_path))
                    if img is not None:
                        h, w = img.shape[:2]
                        if w > target_width:
                            target_height = int(h * target_width / w)
                            img = cv2.resize(img, (target_width, target_height), 
                                           interpolation=cv2.INTER_AREA)
                        return img
                except Exception as e:
                    logger.warning(f"Failed to load {image_path}: {e}")
                    continue
        
        return None


    def apply_neighbor_smoothing(self, corrections: Dict[str, Dict]) -> Dict[str, Dict]:
        """Apply neighbor weighting to smooth transformations"""
        smoothed_corrections = {}
        
        for img_name, correction in corrections.items():
            if img_name not in self.neighbor_graph:
                smoothed_corrections[img_name] = correction
                continue
            
            # Get neighbor influences
            neighbors = self.neighbor_graph[img_name]
            
            # Weight corrections based on neighbor consistency
            weighted_correction = {
                'dx': correction['dx'],
                'dy': correction['dy'], 
                'drot': correction['drot'],
                'dscale': correction['dscale'],
                'confidence': correction['confidence']
            }
            
            # Apply neighbor smoothing if we have neighbor corrections
            neighbor_influences = []
            for neighbor_name, distance in neighbors[:4]:  # Top 4 neighbors
                if neighbor_name in corrections:
                    weight = 1.0 / (1.0 + distance / 50.0)  # Distance-based weight
                    neighbor_influences.append((corrections[neighbor_name], weight))
            
            if neighbor_influences:
                total_weight = sum(weight for _, weight in neighbor_influences) + 1.0
                
                # Smooth translation
                neighbor_dx = sum(corr['dx'] * weight for corr, weight in neighbor_influences)
                neighbor_dy = sum(corr['dy'] * weight for corr, weight in neighbor_influences)
                
                weighted_correction['dx'] = (correction['dx'] + neighbor_dx * 0.3) / (1.0 + 0.3)
                weighted_correction['dy'] = (correction['dy'] + neighbor_dy * 0.3) / (1.0 + 0.3)
                
                # Limit scale changes more strictly with neighbors
                neighbor_dscale = sum(corr['dscale'] * weight for corr, weight in neighbor_influences) / sum(weight for _, weight in neighbor_influences)
                scale_diff = abs(correction['dscale'] - neighbor_dscale)
                if scale_diff > 0.1:  # If scale differs significantly from neighbors
                    weighted_correction['dscale'] = neighbor_dscale * 0.7 + correction['dscale'] * 0.3
            
            smoothed_corrections[img_name] = weighted_correction
        
        return smoothed_corrections
    
    def run_constrained_alignment_iteration(self) -> float:
        """Run one iteration with constraints and neighbor smoothing"""
        logger.info("Running constrained alignment iteration...")
        
        # Find overlapping pairs based on current positions
        pairs = self._find_overlapping_pairs()
        logger.info(f"Processing {len(pairs)} image pairs...")
        
        corrections = {}
        successful_matches = 0
        
        for img1, img2 in pairs:
            result = self.calculate_constrained_homography(img1, img2)
            if result is None:
                continue
            
            homography, confidence = result
            
            # Decompose transformation
            tx, ty = homography[0, 2], homography[1, 2]
            scale_x = np.sqrt(homography[0, 0]**2 + homography[1, 0]**2)
            scale_y = np.sqrt(homography[0, 1]**2 + homography[1, 1]**2)
            avg_scale = (scale_x + scale_y) / 2
            rotation = np.arctan2(homography[1, 0], homography[0, 0]) * 180 / np.pi
            
            # Apply damping based on confidence
            damping = 0.1 * confidence  # Lower damping for higher confidence
            
            corrections[img2] = {
                'dx': tx * damping,
                'dy': ty * damping,
                'drot': rotation * damping * 0.5,  # Extra conservative on rotation
                'dscale': 1.0 + (avg_scale - 1.0) * damping * 0.3,  # Very conservative on scale
                'confidence': confidence
            }
            successful_matches += 1
        
        if not corrections:
            logger.info("No valid corrections found")
            return 0.0
        
        # Apply neighbor smoothing
        smoothed_corrections = self.apply_neighbor_smoothing(corrections)
        
        # Apply corrections with validation
        total_correction = 0
        applied_corrections = 0
        
        for img_name, correction in smoothed_corrections.items():
            if img_name in self.image_positions:
                pos = self.image_positions[img_name]
                
                # Validate final correction before applying
                new_scale = pos['scale'] * correction['dscale']
                scale_change = abs(new_scale - pos['scale']) / pos['scale']
                
                if scale_change > self.max_scale_change:
                    # Clamp scale change
                    if new_scale > pos['scale']:
                        correction['dscale'] = 1.0 + self.max_scale_change
                    else:
                        correction['dscale'] = 1.0 - self.max_scale_change
                
                # Apply corrections
                self.image_positions[img_name] = {
                    'x': pos['x'] + correction['dx'],
                    'y': pos['y'] + correction['dy'],
                    'rotation': pos['rotation'] + correction['drot'],
                    'scale': pos['scale'] * correction['dscale']
                }
                
                correction_magnitude = (np.sqrt(correction['dx']**2 + correction['dy']**2) + 
                                      abs(correction['drot']) + 
                                      abs(correction['dscale'] - 1.0) * 50)
                total_correction += correction_magnitude
                applied_corrections += 1
        
        avg_correction = total_correction / applied_corrections if applied_corrections > 0 else 0
        logger.info(f"Applied {applied_corrections} corrections, avg magnitude: {avg_correction:.2f}")
        
        return avg_correction
    
    def _find_overlapping_pairs(self, max_distance: int = 120) -> List[Tuple[str, str]]:
        """Find overlapping pairs based on current positions"""
        pairs = []
        positions = [(name, pos['x'], pos['y']) for name, pos in self.image_positions.items()]
        
        for i, (name1, x1, y1) in enumerate(positions):
            for j, (name2, x2, y2) in enumerate(positions[i+1:], i+1):
                distance = np.sqrt((x1-x2)**2 + (y1-y2)**2)
                if distance < max_distance:
                    pairs.append((name1, name2))
        
        return pairs
    
    def create_constrained_mosaic(self, output_path: str, max_images: int = 100) -> str:
        """Create mosaic with constrained transformations"""
        logger.info("Creating constrained mosaic...")
        
        canvas_size = (6000, 4500)
        mosaic = np.zeros((canvas_size[1], canvas_size[0], 3), dtype=np.uint8)
        
        placed_count = 0
        for filename, pos in self.image_positions.items():
            if placed_count >= max_images:
                break
            
            img = self._load_image(filename, target_width=400)
            if img is None:
                continue
            
            h, w = img.shape[:2]
            
            # Apply constrained transformations
            center = (w//2, h//2)
            
            # Limit scale to reasonable bounds
            scale = max(0.5, min(2.0, pos['scale']))
            rotation = max(-30, min(30, pos['rotation']))  # Limit rotation
            
            rotation_matrix = cv2.getRotationMatrix2D(center, rotation, scale)
            rotated_img = cv2.warpAffine(img, rotation_matrix, (w, h))
            
            # Place image
            x, y = int(pos['x']), int(pos['y'])
            x1, y1 = max(0, x - w//2), max(0, y - h//2)
            x2, y2 = min(canvas_size[0], x1 + w), min(canvas_size[1], y1 + h)
            
            if x2 > x1 and y2 > y1:
                src_x1 = max(0, -x + w//2)
                src_y1 = max(0, -y + h//2)
                src_x2 = src_x1 + (x2 - x1)
                src_y2 = src_y1 + (y2 - y1)
                
                src_x2 = min(src_x2, w)
                src_y2 = min(src_y2, h)
                
                if src_x2 > src_x1 and src_y2 > src_y1:
                    # Ensure dimension matching before placement
                    canvas_slice = mosaic[y1:y2, x1:x2]
                    img_slice = rotated_img[src_y1:src_y2, src_x1:src_x2]
                    
                    if canvas_slice.shape == img_slice.shape:
                        mosaic[y1:y2, x1:x2] = img_slice
                        placed_count += 1
                    else:
                        # Resize image slice to match canvas if needed
                        if canvas_slice.shape[0] > 0 and canvas_slice.shape[1] > 0:
                            img_slice_resized = cv2.resize(img_slice, 
                                                         (canvas_slice.shape[1], canvas_slice.shape[0]))
                            mosaic[y1:y2, x1:x2] = img_slice_resized
                            placed_count += 1
        
        cv2.imwrite(output_path, mosaic)
        logger.info(f"Constrained mosaic saved: {output_path} ({placed_count} images)")
        return output_path
    
    def run_constrained_alignment(self, output_dir: str = "constrained_alignment", 
                                max_iterations: int = 5) -> str:
        """Run complete constrained alignment process"""
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)
        
        logger.info("Starting constrained feature alignment...")
        
        self.load_data()
        
        # Create initial mosaic
        initial_mosaic = str(output_path / "00_initial_constrained_mosaic.png")
        self.create_constrained_mosaic(initial_mosaic)
        
        # Iterative refinement with constraints
        convergence_threshold = 1.0
        
        for iteration in range(max_iterations):
            avg_correction = self.run_constrained_alignment_iteration()
            
            # Create iteration mosaic
            iter_mosaic = str(output_path / f"{iteration+1:02d}_constrained_iteration_{iteration+1}.png")
            self.create_constrained_mosaic(iter_mosaic)
            
            if avg_correction < convergence_threshold:
                logger.info(f"Converged after {iteration+1} iterations")
                break
        
        # Final mosaic
        final_mosaic = str(output_path / "final_constrained_mosaic.png")
        self.create_constrained_mosaic(final_mosaic, max_images=200)
        
        logger.info(f"Constrained alignment complete: {final_mosaic}")
        return final_mosaic


def main():
    """Test the constrained feature aligner"""
    aligner = ConstrainedFeatureAligner(
        metadata_csv="image_metadata_with_xmp_corrected.csv",
        image_directory="/Users/aaroncelestian/Library/CloudStorage/Dropbox/Data/Drone/DJI_002"
    )
    
    final_mosaic = aligner.run_constrained_alignment()
    print(f"Final constrained mosaic: {final_mosaic}")


if __name__ == "__main__":
    main()
