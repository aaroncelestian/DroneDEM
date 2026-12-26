#!/usr/bin/env python3
"""
Iterative GPS-Guided Image Aligner
Simple approach: GPS positioning first, then iterative feature-based refinement
"""

import cv2
import numpy as np
import pandas as pd
from pathlib import Path
import logging
from typing import List, Tuple, Optional, Dict
from PIL import Image
import utm

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class IterativeGPSAligner:
    """
    Simple iterative aligner:
    1. Position images using GPS coordinates
    2. Find features in overlapping regions (relaxed thresholds)
    3. Apply small position corrections
    4. Repeat until convergence
    """
    
    def __init__(self, metadata_csv: str, image_directory: str):
        """Initialize with metadata and image directory"""
        self.metadata_csv = metadata_csv
        self.image_directory = Path(image_directory)
        
        self.df = None
        self.image_positions = {}  # pixel positions in mosaic
        self.gsd = 0.029  # Ground Sample Distance
        self.canvas_size = (8000, 6000)
        self.iteration_count = 0
        self.max_iterations = 5
        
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
        scale = min(scale_x, scale_y) * 0.8  # Leave 20% margin
        
        # Calculate initial pixel positions
        for _, row in self.df.iterrows():
            pixel_x = int((row['utm_x'] - min_x) * scale)
            pixel_y = int((max_y - row['utm_y']) * scale)  # Flip Y axis
            self.image_positions[row['filename']] = (pixel_x, pixel_y)
        
        logger.info(f"Initial GPS positioning complete. Scale: {scale:.2f} pixels/meter")
        
    def find_overlapping_pairs(self, max_distance: int = 200) -> List[Tuple[str, str]]:
        """Find image pairs that should overlap based on current positions"""
        pairs = []
        filenames = list(self.image_positions.keys())
        
        for i, img1 in enumerate(filenames):
            for img2 in filenames[i+1:]:
                pos1 = self.image_positions[img1]
                pos2 = self.image_positions[img2]
                
                # Calculate distance between image centers
                distance = np.sqrt((pos1[0] - pos2[0])**2 + (pos1[1] - pos2[1])**2)
                
                if distance < max_distance:  # Should overlap
                    pairs.append((img1, img2))
        
        logger.info(f"Found {len(pairs)} potentially overlapping image pairs")
        return pairs
    
    def find_features_in_pair(self, img1_name: str, img2_name: str) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """Find matching features between two images with relaxed thresholds"""
        # Load images
        img1 = self._load_image(img1_name, target_width=800)
        img2 = self._load_image(img2_name, target_width=800)
        
        if img1 is None or img2 is None:
            return None
        
        # Convert to grayscale
        gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
        gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
        
        # SIFT feature detection with relaxed parameters
        sift = cv2.SIFT_create(nfeatures=1000, contrastThreshold=0.02, edgeThreshold=20)
        
        kp1, desc1 = sift.detectAndCompute(gray1, None)
        kp2, desc2 = sift.detectAndCompute(gray2, None)
        
        if desc1 is None or desc2 is None or len(desc1) < 10 or len(desc2) < 10:
            return None
        
        # FLANN matching with relaxed ratio
        FLANN_INDEX_KDTREE = 1
        index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
        search_params = dict(checks=50)
        flann = cv2.FlannBasedMatcher(index_params, search_params)
        
        matches = flann.knnMatch(desc1, desc2, k=2)
        
        # Filter matches with relaxed ratio test
        good_matches = []
        for match_pair in matches:
            if len(match_pair) == 2:
                m, n = match_pair
                if m.distance < 0.8 * n.distance:  # Relaxed from 0.7
                    good_matches.append(m)
        
        if len(good_matches) < 8:  # Need minimum for homography
            return None
        
        # Extract matched points
        pts1 = np.float32([kp1[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
        pts2 = np.float32([kp2[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)
        
        return pts1, pts2
    
    def calculate_position_correction(self, img1_name: str, img2_name: str, 
                                    pts1: np.ndarray, pts2: np.ndarray) -> Tuple[float, float]:
        """Calculate position correction based on feature matches"""
        # Get current positions
        pos1 = self.image_positions[img1_name]
        pos2 = self.image_positions[img2_name]
        
        # Calculate average feature displacement
        # Scale from 800px image to full resolution (assume 4000px)
        scale_factor = 4000 / 800
        
        # Average displacement in image coordinates
        displacement = np.mean(pts2 - pts1, axis=0).flatten() * scale_factor
        
        # Convert to mosaic pixel displacement (this is simplified)
        # In reality, you'd want to account for image scale in mosaic
        correction_x = displacement[0] * 0.1  # Damping factor
        correction_y = displacement[1] * 0.1
        
        return correction_x, correction_y
    
    def apply_corrections(self, corrections: Dict[str, Tuple[float, float]]):
        """Apply position corrections to image positions"""
        total_correction = 0
        
        for img_name, (dx, dy) in corrections.items():
            if img_name in self.image_positions:
                old_pos = self.image_positions[img_name]
                new_pos = (old_pos[0] + dx, old_pos[1] + dy)
                self.image_positions[img_name] = new_pos
                
                correction_magnitude = np.sqrt(dx**2 + dy**2)
                total_correction += correction_magnitude
        
        avg_correction = total_correction / len(corrections) if corrections else 0
        logger.info(f"Applied corrections. Average correction: {avg_correction:.2f} pixels")
        
        return avg_correction
    
    def run_alignment_iteration(self) -> float:
        """Run one iteration of alignment refinement"""
        self.iteration_count += 1
        logger.info(f"Running alignment iteration {self.iteration_count}")
        
        # Find overlapping pairs
        pairs = self.find_overlapping_pairs()
        
        # Calculate corrections for each image
        corrections = {}
        successful_matches = 0
        
        for img1, img2 in pairs:
            # Find features
            feature_result = self.find_features_in_pair(img1, img2)
            if feature_result is None:
                continue
                
            pts1, pts2 = feature_result
            successful_matches += 1
            
            # Calculate correction for img2 relative to img1
            dx, dy = self.calculate_position_correction(img1, img2, pts1, pts2)
            
            # Accumulate corrections (average if multiple corrections for same image)
            if img2 not in corrections:
                corrections[img2] = (dx, dy)
            else:
                old_dx, old_dy = corrections[img2]
                corrections[img2] = ((old_dx + dx) / 2, (old_dy + dy) / 2)
        
        logger.info(f"Found features in {successful_matches}/{len(pairs)} image pairs")
        
        # Apply corrections
        avg_correction = self.apply_corrections(corrections)
        
        return avg_correction
    
    def create_aligned_mosaic(self, output_path: str, max_images: int = 100) -> str:
        """Create mosaic with current aligned positions"""
        logger.info("Creating aligned mosaic...")
        
        # Create blank canvas
        mosaic = np.zeros((self.canvas_size[1], self.canvas_size[0], 3), dtype=np.uint8)
        
        # Place images
        placed_count = 0
        for filename, (x, y) in self.image_positions.items():
            if placed_count >= max_images:
                break
                
            # Load and resize image
            img = self._load_image(filename, target_width=400)
            if img is None:
                continue
            
            h, w = img.shape[:2]
            
            # Place image at position
            x1, y1 = max(0, x), max(0, y)
            x2, y2 = min(self.canvas_size[0], x + w), min(self.canvas_size[1], y + h)
            
            if x2 > x1 and y2 > y1:
                # Calculate source region
                src_x1 = max(0, -x)
                src_y1 = max(0, -y)
                src_x2 = src_x1 + (x2 - x1)
                src_y2 = src_y1 + (y2 - y1)
                
                # Ensure indices are integers
                y1, y2, x1, x2 = int(y1), int(y2), int(x1), int(x2)
                src_y1, src_y2, src_x1, src_x2 = int(src_y1), int(src_y2), int(src_x1), int(src_x2)
                
                # Ensure source region doesn't exceed image bounds
                src_y2 = min(src_y2, img.shape[0])
                src_x2 = min(src_x2, img.shape[1])
                
                # Adjust destination region if source was clipped
                actual_h = src_y2 - src_y1
                actual_w = src_x2 - src_x1
                y2 = y1 + actual_h
                x2 = x1 + actual_w
                
                # Simple overlay (last image wins)
                if actual_h > 0 and actual_w > 0:
                    mosaic[y1:y2, x1:x2] = img[src_y1:src_y2, src_x1:src_x2]
                placed_count += 1
        
        # Save mosaic
        cv2.imwrite(output_path, mosaic)
        logger.info(f"Aligned mosaic saved: {output_path} ({placed_count} images)")
        
        return output_path
    
    def run_iterative_alignment(self, output_dir: str = "iterative_alignment", 
                              convergence_threshold: float = 1.0) -> str:
        """Run complete iterative alignment process"""
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)
        
        logger.info("Starting iterative GPS-guided alignment...")
        
        # Load initial GPS positions
        self.load_data()
        
        # Create initial GPS mosaic
        initial_mosaic = str(output_path / "00_initial_gps_mosaic.png")
        self.create_aligned_mosaic(initial_mosaic)
        
        # Iterative refinement
        for iteration in range(self.max_iterations):
            avg_correction = self.run_alignment_iteration()
            
            # Create mosaic for this iteration
            iter_mosaic = str(output_path / f"{iteration+1:02d}_iteration_{iteration+1}_mosaic.png")
            self.create_aligned_mosaic(iter_mosaic)
            
            # Check convergence
            if avg_correction < convergence_threshold:
                logger.info(f"Converged after {iteration+1} iterations (correction: {avg_correction:.2f}px)")
                break
        
        # Create final mosaic
        final_mosaic = str(output_path / "final_aligned_mosaic.png")
        self.create_aligned_mosaic(final_mosaic, max_images=200)
        
        logger.info(f"Iterative alignment complete. Final mosaic: {final_mosaic}")
        return final_mosaic
    
    def _load_image(self, filename: str, target_width: int = 800) -> Optional[np.ndarray]:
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
        
        logger.warning(f"Could not load image: {filename}")
        return None


def main():
    """Test the iterative aligner"""
    aligner = IterativeGPSAligner(
        metadata_csv="image_metadata_with_xmp_corrected.csv",
        image_directory="assets"
    )
    
    final_mosaic = aligner.run_iterative_alignment()
    print(f"Final aligned mosaic: {final_mosaic}")


if __name__ == "__main__":
    main()
