#!/usr/bin/env python3
"""
GPS-Feature Mosaic Stitcher
Professional approach: GPS positioning + north orientation + feature refinement
"""

import cv2
import numpy as np
import pandas as pd
from pathlib import Path
import json
import logging
from typing import List, Tuple, Optional, Dict, Any
from PIL import Image
import matplotlib.pyplot as plt
from scipy.optimize import least_squares
from scipy.spatial.distance import cdist
import utm

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class GPSFeatureMosaicStitcher:
    """
    Professional mosaic stitcher that:
    1. Positions images using GPS coordinates
    2. Orients all images to geographic north using flight heading
    3. Uses feature matching for fine adjustments between overlapping images
    4. Processes left-to-right with least squares refinement
    """
    
    def __init__(self, metadata_csv: str, image_directory: str, feature_matches_json: str = None, max_images: int = None, gsd_correction_factor: float = 1.0):
        """Initialize GPS-Feature mosaic stitcher"""
        self.metadata_csv = metadata_csv
        self.image_directory = Path(image_directory)
        self.feature_matches_json = feature_matches_json
        self.max_images = max_images
        self.gsd_correction_factor = gsd_correction_factor
        self.df = None
        self.feature_matches = None
        self.gsd = None
        self.utm_zone = None
        self.image_positions = {}  # Store final image positions
        self.adjustment_results = []
        
    def load_metadata(self) -> pd.DataFrame:
        """Load and prepare metadata with nadir filtering"""
        logger.info("Loading metadata...")
        self.df = pd.read_csv(self.metadata_csv)
        
        # Filter for images with valid GPS coordinates
        gps_data = self.df.dropna(subset=['latitude', 'longitude']).copy()
        
        if gps_data.empty:
            raise ValueError("No valid GPS coordinates found!")
        
        # Filter for nadir images using gimbal pitch or nadir_image column
        if 'nadir_image' in gps_data.columns:
            nadir_count_before = len(gps_data)
            gps_data = gps_data[gps_data['nadir_image'] == True].copy()
            logger.info(f"Filtered to {len(gps_data)} nadir images (from {nadir_count_before} total)")
        elif 'gimbal_pitch_degree' in gps_data.columns:
            nadir_count_before = len(gps_data)
            nadir_mask = (gps_data['gimbal_pitch_degree'].notna() & 
                         (gps_data['gimbal_pitch_degree'] >= -95) & 
                         (gps_data['gimbal_pitch_degree'] <= -85))
            gps_data = gps_data[nadir_mask].copy()
            logger.info(f"Filtered to {len(gps_data)} nadir images using gimbal pitch (from {nadir_count_before} total)")
        
        if gps_data.empty:
            raise ValueError("No nadir images found after filtering!")
        
        # Sort by timestamp for sequential processing
        if 'timestamp' in gps_data.columns:
            gps_data = gps_data.sort_values('timestamp').reset_index(drop=True)
        elif 'filename' in gps_data.columns:
            gps_data = gps_data.sort_values('filename').reset_index(drop=True)
        
        # Limit images if specified
        if self.max_images and len(gps_data) > self.max_images:
            gps_data = gps_data.head(self.max_images).copy()
            logger.info(f"Limited to first {self.max_images} images")
        
        self.df = gps_data.reset_index(drop=True)
        self._calculate_gsd()
        self._convert_to_utm()
        return self.df
    
    def _calculate_gsd(self):
        """Calculate ground sample distance from altitude and camera parameters"""
        if 'relative_altitude' in self.df.columns:
            # Use actual AGL altitude from drone metadata
            avg_altitude = self.df['relative_altitude'].mean()
            logger.info(f"Using relative altitude from metadata: {avg_altitude:.1f}m AGL")
        elif 'altitude_agl' in self.df.columns:
            # Alternative AGL column name
            avg_altitude = self.df['altitude_agl'].mean()
            logger.info(f"Using AGL altitude from metadata: {avg_altitude:.1f}m AGL")
        elif 'altitude' in self.df.columns:
            # Estimate AGL from MSL data if relative altitude not available
            ground_elevation = self.df['altitude'].min()
            avg_msl_altitude = self.df['altitude'].mean()
            avg_altitude = avg_msl_altitude - ground_elevation
            logger.warning(f"Estimating AGL from MSL: {avg_altitude:.1f}m (Ground: {ground_elevation:.1f}m MSL)")
        else:
            avg_altitude = 80.0  # Default AGL altitude
            logger.warning(f"No altitude data found, using default: {avg_altitude:.1f}m AGL")
        
        # DJI Mini 4 Pro camera parameters
        focal_length_mm = 6.72  # Actual focal length (not 24mm equivalent)
        sensor_width_mm = 9.6   # Actual sensor width
        image_width_px = 4000    # Standard output resolution
        
        self.gsd = (avg_altitude * sensor_width_mm) / (focal_length_mm * image_width_px)
        
        # Apply GSD correction factor from bucket calibration if available
        if self.gsd_correction_factor != 1.0:
            self.gsd *= self.gsd_correction_factor
            logger.info(f"Applied GSD correction factor: {self.gsd_correction_factor:.3f}")
        
        logger.info(f"Final ground sample distance: {self.gsd:.4f} m/pixel (altitude AGL: {avg_altitude:.1f}m)")
        print(f"DEBUG: Code updated - using new GSD calculation method")
        print(f"DEBUG: GSD correction factor: {self.gsd_correction_factor}")
        logger.info(f"DEBUG: Code updated - using new GSD calculation method")
    
    def _convert_to_utm(self):
        """Convert GPS coordinates to UTM for metric calculations"""
        logger.info("Converting GPS coordinates to UTM...")
        
        # Use first coordinate to determine UTM zone
        lat0, lon0 = self.df.iloc[0]['latitude'], self.df.iloc[0]['longitude']
        utm_coords = utm.from_latlon(lat0, lon0)
        self.utm_zone = (utm_coords[2], utm_coords[3])
        
        # Convert all coordinates to UTM
        utm_x_list = []
        utm_y_list = []
        
        for _, row in self.df.iterrows():
            utm_coords = utm.from_latlon(row['latitude'], row['longitude'], 
                                       force_zone_number=self.utm_zone[0], 
                                       force_zone_letter=self.utm_zone[1])
            utm_x_list.append(utm_coords[0])
            utm_y_list.append(utm_coords[1])
        
        self.df['utm_x'] = utm_x_list
        self.df['utm_y'] = utm_y_list
        
        logger.info(f"UTM Zone: {self.utm_zone[0]}{self.utm_zone[1]}")
        logger.info(f"UTM extent: X={min(utm_x_list):.1f} to {max(utm_x_list):.1f}, "
                   f"Y={min(utm_y_list):.1f} to {max(utm_y_list):.1f}")
    
    def load_feature_matches(self) -> Dict:
        """Load feature matches if available"""
        if self.feature_matches_json and Path(self.feature_matches_json).exists():
            logger.info("Loading feature matches...")
            with open(self.feature_matches_json, 'r') as f:
                self.feature_matches = json.load(f)
            logger.info(f"Loaded {len(self.feature_matches)} feature match pairs")
            return self.feature_matches
        else:
            logger.warning("No feature matches available - using GPS positioning only")
            return {}
    
    def load_image(self, filename: str, target_width: int = 1500) -> Optional[np.ndarray]:
        """Load and resize image for processing"""
        image_path = self.image_directory / filename
        
        if not image_path.exists():
            logger.warning(f"Image file not found: {image_path}")
            return None
        
        try:
            with Image.open(image_path) as img:
                if img.mode != 'RGB':
                    img = img.convert('RGB')
                
                width, height = img.size
                if width > target_width:
                    new_height = int(height * target_width / width)
                    img = img.resize((target_width, new_height), Image.Resampling.LANCZOS)
                
                return np.array(img)
                
        except Exception as e:
            logger.warning(f"Failed to load image {image_path}: {e}")
            return None
    
    def rotate_image_to_north(self, img: np.ndarray, flight_heading: float) -> np.ndarray:
        """Rotate image so it's oriented to geographic north"""
        if pd.isna(flight_heading):
            logger.debug("No flight heading available - skipping rotation")
            return img  # No rotation if heading not available
        
        # Calculate rotation angle to align with north
        # Flight heading is the direction the drone was facing
        # We want to rotate the image so north is up
        rotation_angle = -flight_heading  # Negative because we're rotating coordinate system
        
        # Normalize rotation angle to [-180, 180] range
        while rotation_angle > 180:
            rotation_angle -= 360
        while rotation_angle < -180:
            rotation_angle += 360
        
        logger.debug(f"Rotating image by {rotation_angle:.1f}° (flight heading: {flight_heading:.1f}°)")
        
        # Get image center
        h, w = img.shape[:2]
        center = (w // 2, h // 2)
        
        # Create rotation matrix
        rotation_matrix = cv2.getRotationMatrix2D(center, rotation_angle, 1.0)
        
        # Calculate new bounding box to avoid cropping
        cos_angle = abs(rotation_matrix[0, 0])
        sin_angle = abs(rotation_matrix[0, 1])
        new_w = int((h * sin_angle) + (w * cos_angle))
        new_h = int((h * cos_angle) + (w * sin_angle))
        
        # Adjust rotation matrix for new center
        rotation_matrix[0, 2] += (new_w / 2) - center[0]
        rotation_matrix[1, 2] += (new_h / 2) - center[1]
        
        # Apply rotation with high-quality interpolation
        rotated = cv2.warpAffine(img, rotation_matrix, (new_w, new_h), 
                                flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, 
                                borderValue=(0, 0, 0))
        
        logger.debug(f"Image rotated from {w}x{h} to {new_w}x{new_h}")
        
        return rotated
    
    def calculate_initial_positions(self) -> Dict[int, Dict]:
        """Calculate initial image positions based on GPS coordinates"""
        logger.info("Calculating initial GPS-based positions...")
        
        positions = {}
        
        # Use UTM coordinates for metric positioning
        utm_x_coords = self.df['utm_x'].values
        utm_y_coords = self.df['utm_y'].values
        
        # Calculate mosaic bounds
        min_x, max_x = utm_x_coords.min(), utm_x_coords.max()
        min_y, max_y = utm_y_coords.min(), utm_y_coords.max()
        
        logger.info(f"Survey area: {max_x - min_x:.1f}m x {max_y - min_y:.1f}m")
        logger.info(f"UTM bounds: X=[{min_x:.1f}, {max_x:.1f}], Y=[{min_y:.1f}, {max_y:.1f}]")
        
        # Analyze GPS precision and potential systematic errors
        self._analyze_gps_accuracy(utm_x_coords, utm_y_coords)
        
        # Calculate image footprint size for debugging
        img_width_m = 4000 * self.gsd
        img_height_m = 3000 * self.gsd
        logger.info(f"Image footprint: {img_width_m:.1f}m x {img_height_m:.1f}m (GSD: {self.gsd:.4f} m/px)")
        
        # Calculate reasonable mosaic canvas size based on image footprint and expected overlap
        # Instead of using raw UTM coordinates, use a more reasonable scaling
        survey_width_m = max_x - min_x
        survey_height_m = max_y - min_y
        
        # Estimate number of images across each dimension based on overlap
        overlap_factor = 0.7  # 70% overlap
        images_across = int(survey_width_m / (img_width_m * (1 - overlap_factor))) + 1
        images_down = int(survey_height_m / (img_height_m * (1 - overlap_factor))) + 1
        
        # Calculate reasonable pixel canvas size
        canvas_width_px = images_across * 4000 * (1 - overlap_factor) + 4000 * overlap_factor
        canvas_height_px = images_down * 3000 * (1 - overlap_factor) + 3000 * overlap_factor
        
        logger.info(f"Estimated grid: {images_across} x {images_down} images")
        logger.info(f"Canvas size: {canvas_width_px:.0f} x {canvas_height_px:.0f} pixels")
        
        # Scale factor to convert from UTM meters to reasonable pixel coordinates
        scale_x = canvas_width_px / survey_width_m if survey_width_m > 0 else 1.0
        scale_y = canvas_height_px / survey_height_m if survey_height_m > 0 else 1.0
        
        for i, row in self.df.iterrows():
            # Convert UTM coordinates to reasonable pixel coordinates
            # Note: UTM Y increases northward, but image Y increases downward
            pixel_x = (row['utm_x'] - min_x) * scale_x
            pixel_y = (max_y - row['utm_y']) * scale_y  # Flip Y axis
            
            positions[i] = {
                'utm_x': row['utm_x'],
                'utm_y': row['utm_y'],
                'pixel_x': pixel_x,
                'pixel_y': pixel_y,
                'filename': row['filename'],
                'flight_heading': row.get('flight_heading', np.nan)
            }
            
            # Debug output for first few images
            if i < 5:
                logger.info(f"Image {i} ({row['filename']}): UTM=({row['utm_x']:.1f}, {row['utm_y']:.1f}) -> Pixel=({pixel_x:.1f}, {pixel_y:.1f})")
        
        self.image_positions = positions
        return positions
    
    def _analyze_gps_accuracy(self, utm_x_coords: np.ndarray, utm_y_coords: np.ndarray):
        """Analyze GPS coordinate precision and identify potential systematic errors"""
        logger.info("=== GPS Accuracy Analysis ===")
        
        # Calculate coordinate differences between consecutive images
        x_diffs = np.diff(utm_x_coords)
        y_diffs = np.diff(utm_y_coords)
        distances = np.sqrt(x_diffs**2 + y_diffs**2)
        
        # Statistics on inter-image distances
        logger.info(f"Inter-image distances: min={distances.min():.1f}m, max={distances.max():.1f}m, mean={distances.mean():.1f}m, std={distances.std():.1f}m")
        
        # Check for very small distances (potential GPS clustering)
        small_distances = distances[distances < 5.0]  # Less than 5m
        if len(small_distances) > 0:
            logger.warning(f"Found {len(small_distances)} image pairs with <5m separation - potential GPS clustering")
        
        # Check for very large distances (potential GPS jumps)
        large_distances = distances[distances > 100.0]  # More than 100m
        if len(large_distances) > 0:
            logger.warning(f"Found {len(large_distances)} image pairs with >100m separation - potential GPS jumps")
        
        # Analyze coordinate precision (decimal places)
        x_precision = self._estimate_coordinate_precision(utm_x_coords)
        y_precision = self._estimate_coordinate_precision(utm_y_coords)
        logger.info(f"Estimated GPS precision: X={x_precision:.3f}m, Y={y_precision:.3f}m")
        
        # Check for systematic patterns
        self._check_systematic_errors(utm_x_coords, utm_y_coords)
        
        logger.info("=== End GPS Analysis ===")
    
    def _estimate_coordinate_precision(self, coords: np.ndarray) -> float:
        """Estimate coordinate precision based on decimal places"""
        # Find the smallest non-zero difference
        sorted_coords = np.sort(coords)
        diffs = np.diff(sorted_coords)
        non_zero_diffs = diffs[diffs > 0]
        
        if len(non_zero_diffs) == 0:
            return 1.0  # Default 1m precision
        
        min_diff = non_zero_diffs.min()
        return min_diff
    
    def _check_systematic_errors(self, utm_x_coords: np.ndarray, utm_y_coords: np.ndarray):
        """Check for systematic GPS errors or biases"""
        # Check for grid-like patterns (common in low-precision GPS)
        x_unique = len(np.unique(utm_x_coords))
        y_unique = len(np.unique(utm_y_coords))
        total_points = len(utm_x_coords)
        
        x_ratio = x_unique / total_points
        y_ratio = y_unique / total_points
        
        logger.info(f"Coordinate uniqueness: X={x_ratio:.2f} ({x_unique}/{total_points}), Y={y_ratio:.2f} ({y_unique}/{total_points})")
        
        if x_ratio < 0.8 or y_ratio < 0.8:
            logger.warning("Low coordinate uniqueness detected - GPS may have limited precision")
        
        # Check for coordinate clustering
        x_std = utm_x_coords.std()
        y_std = utm_y_coords.std()
        logger.info(f"Coordinate spread: X_std={x_std:.1f}m, Y_std={y_std:.1f}m")
        
        # Expected image footprint for comparison
        expected_footprint = 4000 * self.gsd  # Image width in meters
        if x_std < expected_footprint or y_std < expected_footprint:
            logger.warning(f"GPS spread ({x_std:.1f}m, {y_std:.1f}m) is smaller than expected image footprint ({expected_footprint:.1f}m)")
    
    def find_overlapping_images(self, image_idx: int, overlap_threshold: float = 0.3) -> List[int]:
        """Find images that overlap with the given image based on GPS positions"""
        if image_idx not in self.image_positions:
            return []
        
        current_pos = self.image_positions[image_idx]
        overlapping = []
        
        # Estimate image footprint size in meters
        img_width_m = 4000 * self.gsd  # Assuming 4000px original width
        img_height_m = 3000 * self.gsd  # Assuming 3000px original height
        
        # Debug output for overlap analysis
        if image_idx < 3:  # Only for first few images to avoid spam
            logger.info(f"Analyzing overlaps for image {image_idx} ({current_pos['filename']})")
            logger.info(f"  Position: UTM=({current_pos['utm_x']:.1f}, {current_pos['utm_y']:.1f})")
            logger.info(f"  Footprint: {img_width_m:.1f}m x {img_height_m:.1f}m")
        
        overlap_count = 0
        for other_idx, other_pos in self.image_positions.items():
            if other_idx == image_idx:
                continue
            
            # Calculate distance between image centers
            dx = abs(current_pos['utm_x'] - other_pos['utm_x'])
            dy = abs(current_pos['utm_y'] - other_pos['utm_y'])
            distance = np.sqrt(dx**2 + dy**2)
            
            # Calculate overlap percentages
            overlap_x = max(0, 1 - dx / img_width_m)
            overlap_y = max(0, 1 - dy / img_height_m)
            overlap_area = overlap_x * overlap_y
            
            if overlap_area >= overlap_threshold:
                overlapping.append(other_idx)
                overlap_count += 1
                
                # Debug output for significant overlaps
                if image_idx < 3 and overlap_area > 0.5:
                    logger.info(f"    High overlap with image {other_idx}: distance={distance:.1f}m, overlap={overlap_area:.2f}")
        
        if image_idx < 3:
            logger.info(f"  Found {overlap_count} overlapping images (threshold={overlap_threshold})")
        
        return overlapping
    
    def get_feature_matches_for_pair(self, img1_idx: int, img2_idx: int) -> Optional[List[Dict]]:
        """Get feature matches between two images if available"""
        if not self.feature_matches:
            return None
        
        img1_name = Path(self.df.iloc[img1_idx]['filename']).stem
        img2_name = Path(self.df.iloc[img2_idx]['filename']).stem
        
        # Try both directions
        for key, match_data in self.feature_matches.items():
            if ((match_data['image1'] == img1_name and match_data['image2'] == img2_name) or
                (match_data['image1'] == img2_name and match_data['image2'] == img1_name)):
                
                if match_data['num_matches_inliers'] >= 20:  # Minimum matches
                    return match_data['matches']
        
        return None
    
    def refine_position_with_features(self, img1_idx: int, img2_idx: int) -> Optional[Tuple[float, float]]:
        """Refine relative position between two images using feature matches"""
        matches = self.get_feature_matches_for_pair(img1_idx, img2_idx)
        
        if not matches or len(matches) < 10:
            return None
        
        # Extract feature points
        pts1 = np.array([match['pt1'] for match in matches], dtype=np.float32)
        pts2 = np.array([match['pt2'] for match in matches], dtype=np.float32)
        
        # Calculate median offset (robust to outliers)
        offsets = pts2 - pts1
        median_offset_x = np.median(offsets[:, 0])
        median_offset_y = np.median(offsets[:, 1])
        
        # Convert pixel offset to metric offset
        # Note: This assumes feature detection was done at similar resolution
        scale_factor = 1500 / 4000  # Assuming feature detection at 1500px vs 4000px original
        metric_offset_x = median_offset_x * self.gsd / scale_factor
        metric_offset_y = median_offset_y * self.gsd / scale_factor
        
        return (metric_offset_x, metric_offset_y)
    
    def optimize_positions_least_squares(self) -> Dict[int, Dict]:
        """Optimize image positions using least squares with GPS and feature constraints"""
        logger.info("Optimizing positions with least squares...")
        
        if not self.feature_matches:
            logger.warning("No feature matches available for optimization")
            return self.image_positions
        
        # Prepare optimization data
        n_images = len(self.image_positions)
        initial_positions = np.zeros(n_images * 2)  # x, y for each image
        
        # Set initial positions from GPS
        for i, pos in self.image_positions.items():
            initial_positions[i*2] = pos['utm_x']
            initial_positions[i*2 + 1] = pos['utm_y']
        
        # Collect constraints
        gps_constraints = []  # GPS position constraints
        feature_constraints = []  # Feature match constraints
        
        # GPS constraints (soft constraints with weight)
        gps_weight = 1.0
        for i, pos in self.image_positions.items():
            gps_constraints.append({
                'image_idx': i,
                'utm_x': pos['utm_x'],
                'utm_y': pos['utm_y'],
                'weight': gps_weight
            })
        
        # Feature match constraints
        feature_weight = 2.0  # Higher weight for feature matches
        for i in range(n_images):
            overlapping = self.find_overlapping_images(i, overlap_threshold=0.2)
            for j in overlapping:
                if j > i:  # Avoid duplicate pairs
                    offset = self.refine_position_with_features(i, j)
                    if offset:
                        feature_constraints.append({
                            'img1_idx': i,
                            'img2_idx': j,
                            'offset_x': offset[0],
                            'offset_y': offset[1],
                            'weight': feature_weight
                        })
        
        logger.info(f"Optimization constraints: {len(gps_constraints)} GPS, {len(feature_constraints)} feature")
        
        if not feature_constraints:
            logger.warning("No feature constraints available - keeping GPS positions")
            return self.image_positions
        
        def residual_function(positions):
            """Calculate residuals for least squares optimization"""
            residuals = []
            
            # GPS constraints
            for constraint in gps_constraints:
                i = constraint['image_idx']
                target_x = constraint['utm_x']
                target_y = constraint['utm_y']
                weight = constraint['weight']
                
                residuals.append(weight * (positions[i*2] - target_x))
                residuals.append(weight * (positions[i*2 + 1] - target_y))
            
            # Feature match constraints
            for constraint in feature_constraints:
                i = constraint['img1_idx']
                j = constraint['img2_idx']
                target_offset_x = constraint['offset_x']
                target_offset_y = constraint['offset_y']
                weight = constraint['weight']
                
                actual_offset_x = positions[j*2] - positions[i*2]
                actual_offset_y = positions[j*2 + 1] - positions[i*2 + 1]
                
                residuals.append(weight * (actual_offset_x - target_offset_x))
                residuals.append(weight * (actual_offset_y - target_offset_y))
            
            return np.array(residuals)
        
        # Run optimization
        try:
            result = least_squares(residual_function, initial_positions, 
                                 method='lm', max_nfev=1000)
            
            if result.success:
                logger.info(f"Optimization converged: cost reduced from {np.sum(residual_function(initial_positions)**2):.2f} "
                           f"to {result.cost:.2f}")
                
                # Update positions with optimized values
                optimized_positions = {}
                for i in range(n_images):
                    original_pos = self.image_positions[i]
                    optimized_positions[i] = {
                        **original_pos,
                        'utm_x': result.x[i*2],
                        'utm_y': result.x[i*2 + 1],
                        'pixel_x': (result.x[i*2] - min(self.df['utm_x'])) / self.gsd,
                        'pixel_y': (max(self.df['utm_y']) - result.x[i*2 + 1]) / self.gsd
                    }
                
                self.image_positions = optimized_positions
                return optimized_positions
            else:
                logger.warning("Optimization failed - keeping GPS positions")
                return self.image_positions
                
        except Exception as e:
            logger.warning(f"Optimization error: {e} - keeping GPS positions")
            return self.image_positions
    
    def create_north_oriented_mosaic(self, output_size: Tuple[int, int] = (8000, 6000)) -> np.ndarray:
        """Create mosaic with north-oriented images and optimized positions"""
        logger.info("Creating north-oriented mosaic...")
        
        # Load metadata and feature matches
        if self.df is None:
            self.load_metadata()
        
        self.load_feature_matches()
        
        # Calculate initial GPS positions
        self.calculate_initial_positions()
        
        # Optimize positions using feature matches
        self.optimize_positions_least_squares()
        
        # Create mosaic canvas
        mosaic_width, mosaic_height = output_size
        mosaic = np.zeros((mosaic_height, mosaic_width, 3), dtype=np.float32)
        weight_map = np.zeros((mosaic_height, mosaic_width), dtype=np.float32)
        
        # Calculate scale factor to fit survey area in output size
        utm_x_coords = [pos['utm_x'] for pos in self.image_positions.values()]
        utm_y_coords = [pos['utm_y'] for pos in self.image_positions.values()]
        
        survey_width = max(utm_x_coords) - min(utm_x_coords)
        survey_height = max(utm_y_coords) - min(utm_y_coords)
        
        # Add margin
        margin_factor = 1.2
        scale_x = mosaic_width / (survey_width * margin_factor)
        scale_y = mosaic_height / (survey_height * margin_factor)
        scale = min(scale_x, scale_y)
        
        # Calculate offset to center the survey
        offset_x = (mosaic_width - survey_width * scale) / 2
        offset_y = (mosaic_height - survey_height * scale) / 2
        
        logger.info(f"Mosaic scale: {scale:.2f} pixels/meter")
        
        successful_placements = 0
        
        # Process images in order (left to right, top to bottom)
        sorted_indices = sorted(self.image_positions.keys(), 
                              key=lambda i: (self.image_positions[i]['utm_y'], 
                                           self.image_positions[i]['utm_x']))
        
        for i in sorted_indices:
            pos = self.image_positions[i]
            filename = pos['filename']
            
            # Load image
            img = self.load_image(filename, target_width=1500)
            if img is None:
                logger.warning(f"Skipping {filename} - could not load")
                continue
            
            # Rotate image to north orientation
            flight_heading = pos.get('flight_heading', np.nan)
            if not pd.isna(flight_heading):
                img = self.rotate_image_to_north(img, flight_heading)
            
            # Calculate position in mosaic coordinates
            mosaic_x = (pos['utm_x'] - min(utm_x_coords)) * scale + offset_x
            mosaic_y = (max(utm_y_coords) - pos['utm_y']) * scale + offset_y
            
            # Place image in mosaic
            self._place_image_in_mosaic_at_position(img, mosaic_x, mosaic_y, mosaic, weight_map)
            successful_placements += 1
            
            logger.info(f"Placed image {successful_placements}/{len(self.image_positions)}: {filename}")
        
        # Normalize mosaic by weights
        valid_mask = weight_map > 0
        mosaic[valid_mask] = mosaic[valid_mask] / weight_map[valid_mask, np.newaxis]
        
        # Convert to uint8
        mosaic = np.clip(mosaic, 0, 255).astype(np.uint8)
        
        logger.info(f"North-oriented mosaic completed: {successful_placements}/{len(self.image_positions)} images placed")
        
        return mosaic
    
    def _place_image_in_mosaic_at_position(self, img: np.ndarray, center_x: float, center_y: float,
                                          mosaic: np.ndarray, weight_map: np.ndarray):
        """Place image in mosaic at specified center position with weighted blending"""
        img_h, img_w = img.shape[:2]
        mosaic_h, mosaic_w = mosaic.shape[:2]
        
        # Calculate placement bounds
        start_x = int(center_x - img_w // 2)
        start_y = int(center_y - img_h // 2)
        end_x = start_x + img_w
        end_y = start_y + img_h
        
        # Calculate valid regions (clipped to mosaic bounds)
        mosaic_start_x = max(0, start_x)
        mosaic_start_y = max(0, start_y)
        mosaic_end_x = min(mosaic_w, end_x)
        mosaic_end_y = min(mosaic_h, end_y)
        
        img_start_x = mosaic_start_x - start_x
        img_start_y = mosaic_start_y - start_y
        img_end_x = img_start_x + (mosaic_end_x - mosaic_start_x)
        img_end_y = img_start_y + (mosaic_end_y - mosaic_start_y)
        
        # Check if there's valid overlap
        if (mosaic_start_x >= mosaic_end_x or mosaic_start_y >= mosaic_end_y or
            img_start_x >= img_w or img_start_y >= img_h):
            return
        
        # Extract valid regions
        img_region = img[img_start_y:img_end_y, img_start_x:img_end_x]
        
        if img_region.size == 0:
            return
        
        # Create distance-based weight for smooth blending
        region_h, region_w = img_region.shape[:2]
        y_coords, x_coords = np.ogrid[:region_h, :region_w]
        
        # Distance from center, normalized
        center_y_local = region_h / 2
        center_x_local = region_w / 2
        
        dist_y = np.abs(y_coords - center_y_local) / max(1, center_y_local)
        dist_x = np.abs(x_coords - center_x_local) / max(1, center_x_local)
        distance = np.sqrt(dist_x**2 + dist_y**2)
        
        # Create weight (higher at center, lower at edges)
        weight = np.exp(-distance * 0.8)
        
        # Apply weighted blending
        mosaic_region = mosaic[mosaic_start_y:mosaic_end_y, mosaic_start_x:mosaic_end_x]
        weight_region = weight_map[mosaic_start_y:mosaic_end_y, mosaic_start_x:mosaic_end_x]
        
        # Update mosaic and weights
        img_region_float = img_region.astype(np.float32)
        mosaic[mosaic_start_y:mosaic_end_y, mosaic_start_x:mosaic_end_x] += img_region_float * weight[:, :, np.newaxis]
        weight_map[mosaic_start_y:mosaic_end_y, mosaic_start_x:mosaic_end_x] += weight
    
    def save_mosaic(self, output_path: str, mosaic_size: Tuple[int, int] = (8000, 6000)) -> str:
        """Generate and save north-oriented mosaic"""
        logger.info("Generating GPS-Feature mosaic with north orientation...")
        
        # Create mosaic
        mosaic = self.create_north_oriented_mosaic(mosaic_size)
        
        # Save as high-quality image
        output_path = Path(output_path)
        
        # Save as TIFF for lossless quality
        tiff_path = output_path.with_suffix('.tiff')
        mosaic_pil = Image.fromarray(mosaic)
        mosaic_pil.save(tiff_path, format='TIFF', compression='lzw')
        
        # Also save preview as PNG
        png_path = output_path.with_suffix('.png')
        mosaic_pil.save(png_path, format='PNG', optimize=True)
        
        logger.info(f"GPS-Feature mosaic saved: {tiff_path} (lossless) and {png_path} (preview)")
        return str(tiff_path)


def main():
    """Test the GPS-Feature mosaic stitcher"""
    
    # Paths
    metadata_csv = "image_metadata_with_xmp_corrected_gps_coordinates.csv"
    image_directory = "/Users/aaroncelestian/Library/CloudStorage/Dropbox/Data/Drone/DJI_002"
    feature_matches_json = "feature_matching/feature_matches.json"
    
    try:
        logger.info("Initializing GPS-Feature mosaic stitcher...")
        
        stitcher = GPSFeatureMosaicStitcher(
            metadata_csv=metadata_csv,
            image_directory=image_directory,
            feature_matches_json=feature_matches_json,
            max_images=50  # Test with subset first
        )
        
        # Create north-oriented mosaic
        output_path = "gps_feature_north_oriented_mosaic.tiff"
        result_path = stitcher.save_mosaic(output_path, (8000, 6000))
        
        logger.info(f"Success! GPS-Feature mosaic saved to: {result_path}")
        
    except Exception as e:
        logger.error(f"Error in GPS-Feature stitching: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
