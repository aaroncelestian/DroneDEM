#!/usr/bin/env python3
"""
Fast Iterative GPS Aligner with Rotation Support
Optimized version with homography-based alignment and rotation correction
"""

import cv2
import numpy as np
import pandas as pd
from pathlib import Path
import logging
from typing import List, Tuple, Optional, Dict
from PIL import Image
import utm
from concurrent.futures import ThreadPoolExecutor
import time

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class FastIterativeAligner:
    """
    Fast iterative aligner with rotation support:
    1. GPS positioning first
    2. Homography-based alignment (translation + rotation + scale)
    3. Parallel feature matching for speed
    4. Converges faster with better transforms
    """
    
    def __init__(self, metadata_csv: str, image_directory: str):
        """Initialize with metadata and image directory"""
        self.metadata_csv = metadata_csv
        self.image_directory = Path(image_directory)
        
        self.df = None
        self.image_positions = {}  # (x, y, rotation, scale)
        self.image_transforms = {}  # homography matrices
        self.gsd = 0.029
        self.canvas_size = (6000, 4500)  # Smaller for speed
        self.iteration_count = 0
        self.max_iterations = 3  # Fewer iterations
        
        # Feature matching cache
        self.feature_cache = {}
        self.match_cache = {}
        
    def load_data(self):
        """Load metadata and calculate initial GPS positions"""
        logger.info("Loading metadata and calculating GPS positions...")
        
        # Load metadata
        self.df = pd.read_csv(self.metadata_csv)
        
        # Filter for nadir images with GPS
        self.df = self.df.dropna(subset=['latitude', 'longitude']).copy()
        logger.info(f"Loaded {len(self.df)} images with GPS coordinates")
        
        # Convert GPS to UTM
        utm_coords = []
        for _, row in self.df.iterrows():
            utm_x, utm_y, zone_num, zone_letter = utm.from_latlon(row['latitude'], row['longitude'])
            utm_coords.append((utm_x, utm_y))
        
        self.df['utm_x'] = [coord[0] for coord in utm_coords]
        self.df['utm_y'] = [coord[1] for coord in utm_coords]
        
        # Calculate survey bounds
        min_x, max_x = self.df['utm_x'].min(), self.df['utm_x'].max()
        min_y, max_y = self.df['utm_y'].min(), self.df['utm_y'].max()
        
        # Scale to canvas
        scale_x = self.canvas_size[0] / (max_x - min_x)
        scale_y = self.canvas_size[1] / (max_y - min_y)
        scale = min(scale_x, scale_y) * 0.8
        
        # Calculate initial positions with rotation from metadata
        for _, row in self.df.iterrows():
            pixel_x = int((row['utm_x'] - min_x) * scale)
            pixel_y = int((max_y - row['utm_y']) * scale)
            
            # Get rotation from flight heading if available
            rotation = 0
            if 'flight_heading' in row and pd.notna(row['flight_heading']):
                rotation = float(row['flight_heading'])
            
            self.image_positions[row['filename']] = (pixel_x, pixel_y, rotation, 1.0)
            
            # Initialize identity transform
            self.image_transforms[row['filename']] = np.eye(3, dtype=np.float32)
        
        logger.info(f"Initial GPS positioning complete. Scale: {scale:.2f} pixels/meter")
        
    def extract_features_batch(self, filenames: List[str], detector_type: str = "sift") -> Dict[str, Tuple]:
        """Extract features from multiple images in parallel with detector choice"""
        def extract_single(filename):
            cache_key = f"{filename}_{detector_type}"
            if cache_key in self.feature_cache:
                return filename, self.feature_cache[cache_key]
                
            img = self._load_image(filename, target_width=600)  # Smaller for speed
            if img is None:
                return filename, None
                
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            
            # Choose detector based on speed vs accuracy needs
            if detector_type.lower() == "orb":
                # ORB: Much faster, good for initial alignment
                detector = cv2.ORB_create(nfeatures=1000, scaleFactor=1.2, nlevels=8)
                kp, desc = detector.detectAndCompute(gray, None)
            elif detector_type.lower() == "sift":
                # SIFT: Higher accuracy, better for final alignment
                detector = cv2.SIFT_create(nfeatures=500, contrastThreshold=0.03)
                kp, desc = detector.detectAndCompute(gray, None)
            else:
                # Hybrid: ORB for speed, SIFT for quality
                orb = cv2.ORB_create(nfeatures=800)
                sift = cv2.SIFT_create(nfeatures=200, contrastThreshold=0.04)
                
                kp_orb, desc_orb = orb.detectAndCompute(gray, None)
                kp_sift, desc_sift = sift.detectAndCompute(gray, None)
                
                if desc_orb is not None and desc_sift is not None:
                    # Combine keypoints, use SIFT descriptors for better matching
                    kp = kp_orb + kp_sift
                    desc = desc_sift  # Use SIFT descriptors for accuracy
                elif desc_sift is not None:
                    kp, desc = kp_sift, desc_sift
                elif desc_orb is not None:
                    kp, desc = kp_orb, desc_orb
                else:
                    return filename, None
            
            if desc is None or len(desc) < 20:
                return filename, None
                
            result = (kp, desc)
            self.feature_cache[cache_key] = result
            return filename, result
        
        # Parallel feature extraction
        with ThreadPoolExecutor(max_workers=4) as executor:
            results = list(executor.map(extract_single, filenames))
        
        return {filename: result for filename, result in results if result is not None}
    
    def find_overlapping_pairs_fast(self, max_distance: int = 150) -> List[Tuple[str, str]]:
        """Find overlapping pairs using spatial indexing for speed"""
        positions = [(name, pos[0], pos[1]) for name, pos in self.image_positions.items()]
        pairs = []
        
        # Simple grid-based spatial indexing
        grid_size = max_distance
        grid = {}
        
        for name, x, y in positions:
            grid_x, grid_y = int(x // grid_size), int(y // grid_size)
            if (grid_x, grid_y) not in grid:
                grid[(grid_x, grid_y)] = []
            grid[(grid_x, grid_y)].append((name, x, y))
        
        # Check neighboring grid cells
        for (gx, gy), items in grid.items():
            for dx in [-1, 0, 1]:
                for dy in [-1, 0, 1]:
                    neighbor_key = (gx + dx, gy + dy)
                    if neighbor_key in grid:
                        neighbor_items = grid[neighbor_key]
                        
                        for name1, x1, y1 in items:
                            for name2, x2, y2 in neighbor_items:
                                if name1 < name2:  # Avoid duplicates
                                    distance = np.sqrt((x1-x2)**2 + (y1-y2)**2)
                                    if distance < max_distance:
                                        pairs.append((name1, name2))
        
        logger.info(f"Found {len(pairs)} potentially overlapping pairs")
        return pairs
    
    def calculate_homography_correction(self, img1_name: str, img2_name: str) -> Optional[np.ndarray]:
        """Calculate homography transformation between two images"""
        cache_key = tuple(sorted([img1_name, img2_name]))
        if cache_key in self.match_cache:
            return self.match_cache[cache_key]
        
        # Get features - use current detector (ORB or SIFT)
        features = self.extract_features_batch([img1_name, img2_name])
        if img1_name not in features or img2_name not in features:
            self.match_cache[cache_key] = None
            return None
            
        kp1, desc1 = features[img1_name]
        kp2, desc2 = features[img2_name]
        
        # Choose matcher based on descriptor type
        if desc1.dtype == np.uint8:  # ORB descriptors are binary (uint8)
            # Use BruteForce matcher for binary descriptors (ORB)
            matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
            matches = matcher.knnMatch(desc1, desc2, k=2)
        else:  # SIFT descriptors are float32
            # Use FLANN matcher for float descriptors (SIFT)
            FLANN_INDEX_KDTREE = 1
            index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=3)
            search_params = dict(checks=10)
            flann = cv2.FlannBasedMatcher(index_params, search_params)
            matches = flann.knnMatch(desc1, desc2, k=2)
        
        # Relaxed ratio test for more matches
        good_matches = []
        for match_pair in matches:
            if len(match_pair) == 2:
                m, n = match_pair
                if m.distance < 0.85 * n.distance:  # More relaxed
                    good_matches.append(m)
        
        if len(good_matches) < 8:
            self.match_cache[cache_key] = None
            return None
        
        # Extract points
        pts1 = np.float32([kp1[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
        pts2 = np.float32([kp2[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)
        
        # Calculate homography (includes rotation, scale, translation)
        homography, mask = cv2.findHomography(pts1, pts2, 
                                            cv2.RANSAC, 
                                            ransacReprojThreshold=3.0,
                                            maxIters=1000)
        
        if homography is not None and np.sum(mask) >= 8:
            self.match_cache[cache_key] = homography
            return homography
        
        self.match_cache[cache_key] = None
        return None
    
    def decompose_homography(self, H: np.ndarray) -> Tuple[float, float, float, float]:
        """Decompose homography into translation, rotation, and scale"""
        if H is None:
            return 0, 0, 0, 1
        
        # Extract translation
        tx = H[0, 2]
        ty = H[1, 2]
        
        # Extract rotation and scale
        a = H[0, 0]
        b = H[0, 1]
        c = H[1, 0]
        d = H[1, 1]
        
        # Scale factors
        scale_x = np.sqrt(a*a + c*c)
        scale_y = np.sqrt(b*b + d*d)
        scale = (scale_x + scale_y) / 2
        
        # Rotation angle
        rotation = np.arctan2(c, a) * 180 / np.pi
        
        return tx, ty, rotation, scale
    
    def run_alignment_iteration(self) -> float:
        """Run one iteration of fast alignment refinement"""
        start_time = time.time()
        self.iteration_count += 1
        logger.info(f"Running fast alignment iteration {self.iteration_count}")
        
        # Find overlapping pairs efficiently
        pairs = self.find_overlapping_pairs_fast()
        logger.info(f"Processing {len(pairs)} image pairs for alignment...")
        
        corrections = {}
        successful_matches = 0
        
        for i, (img1, img2) in enumerate(pairs):
            # Progress logging every 100 pairs
            if i % 100 == 0 and i > 0:
                progress = (i / len(pairs)) * 100
                logger.info(f"  Progress: {i}/{len(pairs)} pairs ({progress:.1f}%) - {successful_matches} successful matches so far")
            
            # Calculate homography correction
            homography = self.calculate_homography_correction(img1, img2)
            if homography is None:
                continue
                
            # Decompose homography into translation, rotation, scale
            tx, ty, rotation, scale = self.decompose_homography(homography)
            
            # Apply damped corrections (smaller steps for stability)
            damping = 0.2  # More conservative
            corrections[img2] = (tx * damping, ty * damping, rotation * damping, scale)
            successful_matches += 1
        
        # Apply corrections
        total_correction = 0
        for img_name, (dx, dy, drot, dscale) in corrections.items():
            if img_name in self.image_positions:
                old_x, old_y, old_rot, old_scale = self.image_positions[img_name]
                new_x = old_x + dx
                new_y = old_y + dy
                new_rot = old_rot + drot
                new_scale = old_scale * dscale
                
                self.image_positions[img_name] = (new_x, new_y, new_rot, new_scale)
                
                correction_magnitude = np.sqrt(dx**2 + dy**2) + abs(drot) + abs(dscale - 1.0) * 10
                total_correction += correction_magnitude
        
        avg_correction = total_correction / len(corrections) if corrections else 0
        elapsed = time.time() - start_time
        
        logger.info(f"Iteration {self.iteration_count} complete: {successful_matches}/{len(pairs)} pairs matched successfully")
        
        # Apply corrections and calculate average
        if successful_matches > 0:
            avg_correction = total_correction / successful_matches
            logger.info(f"Average correction magnitude: {avg_correction:.2f} pixels")
        else:
            avg_correction = 0
            logger.info("No successful matches found in this iteration")
        
        return avg_correction
    
    def create_aligned_mosaic_fast(self, output_path: str, max_images: int = 100) -> str:
        """Create mosaic with current aligned positions including rotation"""
        logger.info("Creating fast aligned mosaic...")
        
        # Create blank canvas
        mosaic = np.zeros((self.canvas_size[1], self.canvas_size[0], 3), dtype=np.uint8)
        
        # Place images with rotation
        placed_count = 0
        for filename, (x, y, rotation, scale) in self.image_positions.items():
            if placed_count >= max_images:
                break
                
            # Load and resize image
            img = self._load_image(filename, target_width=int(300 * scale))  # Scale-aware sizing
            if img is None:
                continue
            
            h, w = img.shape[:2]
            
            # Create rotation matrix
            center = (w//2, h//2)
            rotation_matrix = cv2.getRotationMatrix2D(center, rotation, scale)
            
            # Apply rotation
            rotated_img = cv2.warpAffine(img, rotation_matrix, (w, h))
            
            # Get actual dimensions of rotated image
            rot_h, rot_w = rotated_img.shape[:2]
            
            # Place rotated image using its actual dimensions
            x1, y1 = max(0, int(x - rot_w//2)), max(0, int(y - rot_h//2))
            x2, y2 = min(self.canvas_size[0], x1 + rot_w), min(self.canvas_size[1], y1 + rot_h)
            
            if x2 > x1 and y2 > y1:
                src_x1 = max(0, -int(x - rot_w//2))
                src_y1 = max(0, -int(y - rot_h//2))
                src_x2 = src_x1 + (x2 - x1)
                src_y2 = src_y1 + (y2 - y1)
                
                # Ensure bounds match rotated image dimensions
                src_x2 = min(src_x2, rot_w)
                src_y2 = min(src_y2, rot_h)
                
                if src_x2 > src_x1 and src_y2 > src_y1:
                    # Ensure the slices have matching dimensions
                    canvas_slice = mosaic[y1:y2, x1:x2]
                    img_slice = rotated_img[src_y1:src_y2, src_x1:src_x2]
                    
                    # Only place if dimensions match exactly
                    if canvas_slice.shape == img_slice.shape:
                        mosaic[y1:y2, x1:x2] = img_slice
                        placed_count += 1
                    else:
                        # Resize image slice to match canvas slice if needed
                        if canvas_slice.shape[0] > 0 and canvas_slice.shape[1] > 0:
                            img_slice_resized = cv2.resize(img_slice, 
                                                         (canvas_slice.shape[1], canvas_slice.shape[0]))
                            mosaic[y1:y2, x1:x2] = img_slice_resized
                            placed_count += 1
        
        # Save mosaic
        cv2.imwrite(output_path, mosaic)
        logger.info(f"Fast aligned mosaic saved: {output_path} ({placed_count} images)")
        
        return output_path
    
    def run_fast_iterative_alignment(self, output_dir: str = "fast_iterative_alignment", 
                                   convergence_threshold: float = 2.0) -> str:
        """Run complete fast iterative alignment process"""
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)
        
        logger.info("Starting fast iterative GPS-guided alignment with rotation support...")
        
        # Load initial GPS positions
        self.load_data()
        
        # Create initial GPS mosaic
        initial_mosaic = str(output_path / "00_initial_gps_mosaic.png")
        self.create_aligned_mosaic_fast(initial_mosaic)
        
        # Fast iterative refinement
        for iteration in range(self.max_iterations):
            avg_correction = self.run_alignment_iteration()
            
            # Create mosaic for this iteration
            iter_mosaic = str(output_path / f"{iteration+1:02d}_fast_iteration_{iteration+1}_mosaic.png")
            self.create_aligned_mosaic_fast(iter_mosaic)
            
            # Check convergence
            if avg_correction < convergence_threshold:
                logger.info(f"Fast convergence after {iteration+1} iterations (correction: {avg_correction:.2f})")
                break
        
        # Create final mosaic
        final_mosaic = str(output_path / "final_fast_aligned_mosaic.png")
        self.create_aligned_mosaic_fast(final_mosaic, max_images=300)
        
        logger.info(f"Fast iterative alignment complete. Final mosaic: {final_mosaic}")
        return final_mosaic
    
    def _load_image(self, filename: str, target_width: int = 600) -> Optional[np.ndarray]:
        """Load full resolution images - NEVER use thumbnails"""
        # Try different possible paths
        possible_paths = [
            self.image_directory / filename,
            Path(filename) if Path(filename).exists() else None,
        ]
        
        # Also try filepath from metadata if available
        if hasattr(self, 'df') and self.df is not None:
            filepath_row = self.df[self.df['filename'] == filename]
            if not filepath_row.empty and 'filepath' in filepath_row.columns:
                filepath = filepath_row.iloc[0]['filepath']
                if pd.notna(filepath) and Path(filepath).exists():
                    possible_paths.insert(0, Path(filepath))
        
        for image_path in possible_paths:
            if image_path and image_path.exists():
                try:
                    # For DNG files, force full resolution loading - NO THUMBNAILS
                    if str(image_path).lower().endswith('.dng'):
                        try:
                            import rawpy
                            with rawpy.imread(str(image_path)) as raw:
                                # Extract full resolution RGB data
                                rgb = raw.postprocess(
                                    use_camera_wb=True,
                                    half_size=False,  # NEVER use half size
                                    no_auto_bright=True,
                                    output_bps=8
                                )
                            img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                        except ImportError:
                            logger.warning("rawpy not available, falling back to OpenCV (may use thumbnail)")
                            img = cv2.imread(str(image_path))
                        except Exception as e:
                            logger.warning(f"rawpy failed for {image_path}: {e}, falling back to OpenCV")
                            img = cv2.imread(str(image_path))
                    else:
                        img = cv2.imread(str(image_path))
                    
                    if img is not None:
                        # Resize for processing speed but maintain quality
                        h, w = img.shape[:2]
                        if w > target_width:  # Only downsize if larger
                            target_height = int(h * target_width / w)
                            img = cv2.resize(img, (target_width, target_height), 
                                           interpolation=cv2.INTER_AREA)  # Better quality for downsizing
                        return img
                except Exception as e:
                    logger.warning(f"Failed to load {image_path}: {e}")
                    continue
        
        return None


def main():
    """Test the fast iterative aligner"""
    aligner = FastIterativeAligner(
        metadata_csv="image_metadata_with_xmp_corrected.csv",
        image_directory="assets"
    )
    
    final_mosaic = aligner.run_fast_iterative_alignment()
    print(f"Final fast aligned mosaic: {final_mosaic}")


if __name__ == "__main__":
    main()
