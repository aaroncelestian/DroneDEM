#!/usr/bin/env python3
"""
Spatial Mosaic Stitcher for Drone Survey Patterns
Uses spatial indexing to find overlapping images regardless of capture sequence
"""

import cv2
import numpy as np
import pandas as pd
from pathlib import Path
import logging
from typing import List, Tuple, Optional, Dict, Any
from PIL import Image
import json
from scipy.optimize import least_squares
from scipy.spatial import KDTree
from sklearn.neighbors import NearestNeighbors
import matplotlib.pyplot as plt

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class SpatialMosaicStitcher:
    """
    Advanced mosaic stitcher that uses spatial indexing to find overlapping images
    regardless of capture sequence, specifically designed for drone survey patterns
    """
    
    def __init__(self, metadata_csv: str, image_directory: str, max_images: int = None):
        """Initialize spatial mosaic stitcher"""
        self.metadata_csv = metadata_csv
        self.image_directory = Path(image_directory)
        self.max_images = max_images
        self.df = None
        self.gsd = None
        self.registration_results = []
        self.overlap_threshold = 0.2  # Minimum overlap for registration
        self.spatial_index = None
        self.image_footprints = {}
        
    def load_metadata(self) -> pd.DataFrame:
        """Load and filter metadata for nadir images"""
        logger.info("Loading metadata...")
        self.df = pd.read_csv(self.metadata_csv)
        
        # Filter for images with valid GPS coordinates
        gps_data = self.df.dropna(subset=['latitude', 'longitude']).copy()
        
        if gps_data.empty:
            raise ValueError("No valid GPS coordinates found in metadata!")
        
        # Filter for nadir images if column exists
        if 'nadir_image' in gps_data.columns:
            nadir_count_before = len(gps_data)
            gps_data = gps_data[gps_data['nadir_image'] == True].copy()
            logger.info(f"Filtered to {len(gps_data)} nadir images (from {nadir_count_before} total)")
        elif 'gimbal_pitch_degree' in gps_data.columns:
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
        
        # Sort by timestamp but don't rely on sequential processing
        if 'timestamp' in gps_data.columns:
            gps_data = gps_data.sort_values('timestamp').reset_index(drop=True)
        elif 'filename' in gps_data.columns:
            gps_data = gps_data.sort_values('filename').reset_index(drop=True)
        
        if self.max_images and len(gps_data) > self.max_images:
            gps_data = gps_data.head(self.max_images).copy()
            logger.info(f"Limited to first {self.max_images} images for spatial stitching")
        
        self.df = gps_data.reset_index(drop=True)
        self._calculate_gsd()
        self._build_spatial_index()
        return self.df
    
    def _calculate_gsd(self):
        """Calculate ground sample distance from altitude and camera parameters"""
        if 'altitude_msl' in self.df.columns:
            avg_altitude = self.df['altitude_msl'].mean()
        else:
            avg_altitude = 50
        
        # DJI Mini 4 Pro camera parameters
        focal_length_mm = 6.72  # Actual focal length (not 24mm equivalent)
        sensor_width_mm = 9.6   # Actual sensor width
        image_width_px = 4000    # Standard output resolution
        
        self.gsd = (avg_altitude * sensor_width_mm) / (focal_length_mm * image_width_px)
        logger.info(f"Calculated ground sample distance: {self.gsd:.3f} m/pixel")
    
    def _build_spatial_index(self):
        """Build spatial index for efficient overlap detection"""
        logger.info("Building spatial index for efficient overlap detection...")
        
        # Calculate image footprints
        for idx, row in self.df.iterrows():
            lat, lon = row['latitude'], row['longitude']
            
            # Calculate image footprint size in meters
            image_width_meters = 4000 * self.gsd  # Full resolution width
            image_height_meters = 3000 * self.gsd  # Full resolution height
            
            # Convert to degrees (approximate)
            meters_per_deg_lat = 111000
            meters_per_deg_lon = 111000 * np.cos(np.radians(lat))
            
            lat_extent = image_height_meters / meters_per_deg_lat
            lon_extent = image_width_meters / meters_per_deg_lon
            
            # Store footprint bounds
            self.image_footprints[idx] = {
                'center_lat': lat,
                'center_lon': lon,
                'lat_min': lat - lat_extent/2,
                'lat_max': lat + lat_extent/2,
                'lon_min': lon - lon_extent/2,
                'lon_max': lon + lon_extent/2,
                'width_meters': image_width_meters,
                'height_meters': image_height_meters
            }
        
        # Build KD-tree for fast spatial queries
        coordinates = np.array([[row['latitude'], row['longitude']] for _, row in self.df.iterrows()])
        self.spatial_index = KDTree(coordinates)
        
        logger.info(f"Built spatial index for {len(self.df)} images")
    
    def find_overlapping_images(self, reference_idx: int, max_neighbors: int = 10) -> List[Tuple[int, float]]:
        """Find images that overlap with the reference image using spatial indexing"""
        ref_footprint = self.image_footprints[reference_idx]
        
        # Query spatial index for nearby images
        ref_coords = np.array([[ref_footprint['center_lat'], ref_footprint['center_lon']]])
        
        # Search radius based on image footprint size
        search_radius_deg = max(
            (ref_footprint['lat_max'] - ref_footprint['lat_min']),
            (ref_footprint['lon_max'] - ref_footprint['lon_min'])
        ) * 1.5  # 1.5x footprint for overlap detection
        
        # Find nearby images
        neighbor_indices = self.spatial_index.query_ball_point(ref_coords[0], search_radius_deg)
        
        overlapping_images = []
        
        for neighbor_idx in neighbor_indices:
            if neighbor_idx == reference_idx:
                continue
            
            # Calculate actual overlap
            overlap_area = self._calculate_footprint_overlap(reference_idx, neighbor_idx)
            
            if overlap_area > self.overlap_threshold:
                overlapping_images.append((neighbor_idx, overlap_area))
        
        # Sort by overlap area (descending)
        overlapping_images.sort(key=lambda x: x[1], reverse=True)
        
        return overlapping_images[:max_neighbors]
    
    def _calculate_footprint_overlap(self, idx1: int, idx2: int) -> float:
        """Calculate overlap area between two image footprints"""
        fp1 = self.image_footprints[idx1]
        fp2 = self.image_footprints[idx2]
        
        # Calculate intersection bounds
        lat_min = max(fp1['lat_min'], fp2['lat_min'])
        lat_max = min(fp1['lat_max'], fp2['lat_max'])
        lon_min = max(fp1['lon_min'], fp2['lon_min'])
        lon_max = min(fp1['lon_max'], fp2['lon_max'])
        
        # Check if there's any overlap
        if lat_min >= lat_max or lon_min >= lon_max:
            return 0.0
        
        # Calculate overlap area
        overlap_lat = lat_max - lat_min
        overlap_lon = lon_max - lon_min
        
        # Convert to area ratio
        fp1_area = (fp1['lat_max'] - fp1['lat_min']) * (fp1['lon_max'] - fp1['lon_min'])
        fp2_area = (fp2['lat_max'] - fp2['lat_min']) * (fp2['lon_max'] - fp2['lon_min'])
        overlap_area = overlap_lat * overlap_lon
        
        # Return overlap as fraction of smaller image
        min_area = min(fp1_area, fp2_area)
        return overlap_area / min_area if min_area > 0 else 0.0
    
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
    
    def register_image_pair_spatial(self, img1: np.ndarray, img2: np.ndarray, 
                                   idx1: int, idx2: int) -> Optional[Dict]:
        """Register two spatially overlapping images using robust feature matching"""
        
        # Enhanced feature detection
        gray1 = cv2.cvtColor(img1, cv2.COLOR_RGB2GRAY) if len(img1.shape) == 3 else img1
        gray2 = cv2.cvtColor(img2, cv2.COLOR_RGB2GRAY) if len(img2.shape) == 3 else img2
        
        # Apply CLAHE for better feature detection
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        enhanced1 = clahe.apply(gray1)
        enhanced2 = clahe.apply(gray2)
        
        # Try multiple feature detectors
        detectors = {
            'sift': cv2.SIFT_create(nfeatures=1500),
            'orb': cv2.ORB_create(nfeatures=1500),
            'akaze': cv2.AKAZE_create()
        }
        
        best_matches = []
        best_detector = None
        
        for detector_name, detector in detectors.items():
            try:
                kp1, desc1 = detector.detectAndCompute(enhanced1, None)
                kp2, desc2 = detector.detectAndCompute(enhanced2, None)
                
                if desc1 is None or desc2 is None or len(desc1) < 10 or len(desc2) < 10:
                    continue
                
                # Feature matching
                if detector_name == 'orb':
                    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
                else:
                    FLANN_INDEX_KDTREE = 1
                    index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
                    search_params = dict(checks=50)
                    matcher = cv2.FlannBasedMatcher(index_params, search_params)
                
                knn_matches = matcher.knnMatch(desc1, desc2, k=2)
                
                # Apply Lowe's ratio test
                good_matches = []
                for match_pair in knn_matches:
                    if len(match_pair) == 2:
                        m, n = match_pair
                        if m.distance < 0.7 * n.distance:
                            good_matches.append(m)
                
                if len(good_matches) > len(best_matches):
                    best_matches = good_matches
                    best_detector = detector_name
                    best_kp1, best_kp2 = kp1, kp2
                    
            except Exception as e:
                logger.warning(f"Feature detection failed for {detector_name}: {e}")
                continue
        
        if len(best_matches) < 6:
            logger.warning(f"Insufficient matches: {len(best_matches)}")
            return None
        
        logger.info(f"Found {len(best_matches)} matches using {best_detector}")
        
        # RANSAC for geometric verification
        src_pts = np.float32([best_kp1[m.queryIdx].pt for m in best_matches]).reshape(-1, 1, 2)
        dst_pts = np.float32([best_kp2[m.trainIdx].pt for m in best_matches]).reshape(-1, 1, 2)
        
        # Estimate transformation
        transform, mask = cv2.estimateAffinePartial2D(
            src_pts, dst_pts,
            method=cv2.RANSAC,
            ransacReprojThreshold=5.0,
            maxIters=2000,
            confidence=0.99
        )
        
        if transform is None or mask is None:
            logger.warning("Failed to estimate transformation")
            return None
        
        # Count inliers
        inliers = np.sum(mask)
        inlier_ratio = inliers / len(best_matches)
        
        if inliers < 6:
            logger.warning(f"Too few inliers: {inliers}")
            return None
        
        # Convert to 3x3 homogeneous matrix
        transform_3x3 = np.vstack([transform, [0, 0, 1]])
        
        # Non-linear optimization
        optimized_transform = self._optimize_transform(best_matches, best_kp1, best_kp2, transform_3x3, mask)
        
        confidence = min(1.0, inlier_ratio * 2.0)
        
        return {
            'method': f'spatial_{best_detector}',
            'transform': optimized_transform if optimized_transform is not None else transform_3x3,
            'confidence': confidence,
            'num_matches': len(best_matches),
            'num_inliers': int(inliers),
            'inlier_ratio': inlier_ratio,
            'detector': best_detector
        }
    
    def _optimize_transform(self, matches: List, kp1: List, kp2: List, 
                           initial_transform: np.ndarray, mask: np.ndarray) -> Optional[np.ndarray]:
        """Non-linear least squares optimization of transformation"""
        
        # Extract inlier matches only
        inlier_matches = [matches[i] for i in range(len(matches)) if mask[i]]
        
        if len(inlier_matches) < 6:
            return None
        
        # Extract matched point coordinates
        src_pts = np.array([kp1[m.queryIdx].pt for m in inlier_matches])
        dst_pts = np.array([kp2[m.trainIdx].pt for m in inlier_matches])
        
        # Initial parameters: [tx, ty, rotation, scale]
        initial_params = np.array([
            initial_transform[0, 2],  # tx
            initial_transform[1, 2],  # ty
            0.0,                      # rotation
            1.0                       # scale
        ])
        
        def transform_residuals(params):
            """Calculate residuals for least squares optimization"""
            tx, ty, rotation, scale = params
            
            cos_r = np.cos(rotation)
            sin_r = np.sin(rotation)
            
            transform_matrix = np.array([
                [scale * cos_r, -scale * sin_r, tx],
                [scale * sin_r, scale * cos_r, ty],
                [0, 0, 1]
            ])
            
            # Transform source points
            src_homogeneous = np.column_stack([src_pts, np.ones(len(src_pts))])
            transformed_pts = (transform_matrix @ src_homogeneous.T).T[:, :2]
            
            # Calculate residuals
            residuals = (transformed_pts - dst_pts).flatten()
            return residuals
        
        try:
            result = least_squares(
                transform_residuals, 
                initial_params,
                method='lm',
                max_nfev=500,
                ftol=1e-6,
                xtol=1e-6
            )
            
            if result.success:
                tx, ty, rotation, scale = result.x
                
                cos_r = np.cos(rotation)
                sin_r = np.sin(rotation)
                
                optimized_transform = np.array([
                    [scale * cos_r, -scale * sin_r, tx],
                    [scale * sin_r, scale * cos_r, ty],
                    [0, 0, 1]
                ])
                
                # Calculate final RMS error
                final_residuals = transform_residuals(result.x)
                rms_error = np.sqrt(np.mean(final_residuals**2))
                
                logger.info(f"Optimization: RMS error = {rms_error:.2f} pixels")
                
                if rms_error < 15.0:  # Accept if error is reasonable
                    return optimized_transform
                    
        except Exception as e:
            logger.warning(f"Optimization failed: {e}")
        
        return None
    
    def create_spatial_mosaic(self, output_size: Tuple[int, int] = (10000, 8000)) -> np.ndarray:
        """Create mosaic using spatial overlap detection"""
        logger.info("Creating spatial mosaic with overlap-based registration...")
        
        if self.df is None:
            self.load_metadata()
        
        if len(self.df) < 2:
            raise ValueError("Need at least 2 images for stitching")
        
        # Initialize mosaic canvas
        mosaic_width, mosaic_height = output_size
        mosaic = np.zeros((mosaic_height, mosaic_width, 3), dtype=np.float32)
        weight_map = np.zeros((mosaic_height, mosaic_width), dtype=np.float32)
        
        # Track registered images
        registered_images = set()
        image_transforms = {}
        
        # Start with first image as reference
        reference_idx = 0
        first_filename = self.df.iloc[reference_idx]['filename']
        reference_img = self.load_image(first_filename)
        
        if reference_img is None:
            raise ValueError(f"Could not load reference image: {first_filename}")
        
        # Place reference image in center
        img_h, img_w = reference_img.shape[:2]
        start_x = (mosaic_width - img_w) // 2
        start_y = (mosaic_height - img_h) // 2
        
        reference_transform = np.array([
            [1, 0, start_x],
            [0, 1, start_y],
            [0, 0, 1]
        ], dtype=np.float32)
        
        # Place reference image
        self._place_image_in_mosaic(reference_img, reference_transform, mosaic, weight_map)
        registered_images.add(reference_idx)
        image_transforms[reference_idx] = reference_transform
        
        logger.info(f"Placed reference image: {first_filename}")
        
        # Process images using spatial overlap
        processing_queue = [reference_idx]
        
        while processing_queue and len(registered_images) < len(self.df):
            current_idx = processing_queue.pop(0)
            
            # Find overlapping images
            overlapping_images = self.find_overlapping_images(current_idx, max_neighbors=5)
            
            logger.info(f"Found {len(overlapping_images)} overlapping images for image {current_idx}")
            
            for neighbor_idx, overlap_area in overlapping_images:
                if neighbor_idx in registered_images:
                    continue
                
                # Load neighbor image
                neighbor_filename = self.df.iloc[neighbor_idx]['filename']
                neighbor_img = self.load_image(neighbor_filename)
                
                if neighbor_img is None:
                    continue
                
                # Load current image for registration
                current_filename = self.df.iloc[current_idx]['filename']
                current_img = self.load_image(current_filename)
                
                if current_img is None:
                    continue
                
                logger.info(f"Registering {neighbor_filename} with {current_filename} (overlap: {overlap_area:.3f})")
                
                # Register images
                registration_result = self.register_image_pair_spatial(
                    current_img, neighbor_img, current_idx, neighbor_idx
                )
                
                if registration_result is not None:
                    # Calculate absolute transform
                    relative_transform = registration_result['transform']
                    current_transform = image_transforms[current_idx]
                    absolute_transform = current_transform @ relative_transform
                    
                    # Place image in mosaic
                    self._place_image_in_mosaic(neighbor_img, absolute_transform, mosaic, weight_map)
                    
                    # Update tracking
                    registered_images.add(neighbor_idx)
                    image_transforms[neighbor_idx] = absolute_transform
                    processing_queue.append(neighbor_idx)
                    
                    # Store registration result
                    self.registration_results.append({
                        'image_index': neighbor_idx,
                        'filename': neighbor_filename,
                        'reference_index': current_idx,
                        'overlap_area': overlap_area,
                        'registration': registration_result
                    })
                    
                    logger.info(f"Successfully registered {neighbor_filename} "
                              f"({registration_result['num_inliers']} inliers, "
                              f"confidence: {registration_result['confidence']:.3f})")
                else:
                    logger.warning(f"Failed to register {neighbor_filename}")
        
        # Normalize mosaic by weights
        valid_mask = weight_map > 0
        mosaic[valid_mask] = mosaic[valid_mask] / weight_map[valid_mask, np.newaxis]
        
        # Convert to uint8
        mosaic = np.clip(mosaic, 0, 255).astype(np.uint8)
        
        logger.info(f"Spatial stitching completed: {len(registered_images)}/{len(self.df)} images successfully registered")
        
        return mosaic
    
    def _place_image_in_mosaic(self, img: np.ndarray, transform: np.ndarray, 
                              mosaic: np.ndarray, weight_map: np.ndarray):
        """Place image in mosaic using given transformation with weighted blending"""
        
        mosaic_h, mosaic_w = mosaic.shape[:2]
        
        # Warp image to mosaic coordinate system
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
            return
        
        valid_y, valid_x = np.where(valid_pixels)
        min_y, max_y = valid_y.min(), valid_y.max()
        min_x, max_x = valid_x.min(), valid_x.max()
        
        # Create distance weights within valid region
        center_y = (min_y + max_y) / 2
        center_x = (min_x + max_x) / 2
        
        y_coords, x_coords = np.ogrid[:mosaic_h, :mosaic_w]
        
        # Distance from center, normalized
        dist_y = np.abs(y_coords - center_y) / max(1, (max_y - min_y) / 2)
        dist_x = np.abs(x_coords - center_x) / max(1, (max_x - min_x) / 2)
        distance = np.sqrt(dist_x**2 + dist_y**2)
        
        # Create weight (higher at center, lower at edges)
        weight = np.exp(-distance * 1.0) * warped_mask
        
        # Apply weighted blending
        valid_mask = weight > 0.01
        mosaic[valid_mask] += warped[valid_mask] * weight[valid_mask, np.newaxis]
        weight_map[valid_mask] += weight[valid_mask]
    
    def save_mosaic(self, output_path: str, mosaic_size: Tuple[int, int] = (10000, 8000)) -> str:
        """Generate and save spatial mosaic"""
        logger.info("Generating spatial mosaic with overlap-based registration...")
        
        # Create mosaic
        mosaic = self.create_spatial_mosaic(mosaic_size)
        
        # Save as high-quality PNG
        output_path = Path(output_path)
        mosaic_pil = Image.fromarray(mosaic)
        mosaic_pil.save(output_path, format='PNG', optimize=True)
        
        logger.info(f"Spatial mosaic saved: {output_path}")
        return str(output_path)
    
    def generate_registration_report(self, output_dir: str) -> str:
        """Generate detailed report about the spatial registration process"""
        report_path = Path(output_dir) / "spatial_registration_report.txt"
        
        with open(report_path, 'w') as f:
            f.write("SPATIAL MOSAIC REGISTRATION REPORT\n")
            f.write("=" * 50 + "\n\n")
            
            f.write("DATASET INFORMATION\n")
            f.write("-" * 20 + "\n")
            f.write(f"Total images processed: {len(self.df) if self.df is not None else 0}\n")
            f.write(f"Ground sample distance: {self.gsd:.4f} m/pixel\n")
            f.write(f"Successful registrations: {len(self.registration_results)}\n")
            f.write(f"Success rate: {len(self.registration_results)/len(self.df)*100:.1f}%\n")
            f.write(f"Overlap threshold: {self.overlap_threshold:.2f}\n")
            
            f.write(f"\nSPATIAL INDEXING\n")
            f.write("-" * 20 + "\n")
            f.write("- KD-tree spatial index for efficient neighbor queries\n")
            f.write("- Image footprint overlap calculation\n")
            f.write("- Non-sequential processing based on spatial overlap\n")
            f.write("- Multi-detector feature matching (SIFT, ORB, AKAZE)\n")
            
            f.write(f"\nREGISTRATION RESULTS\n")
            f.write("-" * 20 + "\n")
            
            method_counts = {}
            detector_counts = {}
            for result in self.registration_results:
                method = result['registration']['method']
                method_counts[method] = method_counts.get(method, 0) + 1
                
                if 'detector' in result['registration']:
                    detector = result['registration']['detector']
                    detector_counts[detector] = detector_counts.get(detector, 0) + 1
                
                f.write(f"Image {result['image_index']}: {result['filename']}\n")
                f.write(f"  Reference: Image {result['reference_index']}\n")
                f.write(f"  Method: {method}\n")
                f.write(f"  Detector: {result['registration'].get('detector', 'unknown')}\n")
                f.write(f"  Matches: {result['registration'].get('num_matches', 0)}\n")
                f.write(f"  Inliers: {result['registration'].get('num_inliers', 0)}\n")
                f.write(f"  Confidence: {result['registration'].get('confidence', 0):.3f}\n")
                f.write(f"  Overlap area: {result.get('overlap_area', 0):.3f}\n")
                f.write("\n")
            
            f.write(f"METHOD SUMMARY\n")
            f.write("-" * 20 + "\n")
            for method, count in method_counts.items():
                f.write(f"{method}: {count} images\n")
            
            f.write(f"\nDETECTOR SUMMARY\n")
            f.write("-" * 20 + "\n")
            for detector, count in detector_counts.items():
                f.write(f"{detector}: {count} images\n")
        
        logger.info(f"Registration report saved to: {report_path}")
        return str(report_path)


def main():
    """Example usage of the Spatial Mosaic Stitcher"""
    stitcher = SpatialMosaicStitcher(
        metadata_csv="image_metadata_with_xmp_corrected_gps_coordinates.csv",
        image_directory="/path/to/images",
        max_images=50
    )
    
    try:
        # Load metadata
        stitcher.load_metadata()
        
        # Create and save mosaic
        print("Creating spatial mosaic...")
        output_path = stitcher.save_mosaic("spatial_mosaic.png", (10000, 8000))
        print(f"Mosaic saved: {output_path}")
        
    except Exception as e:
        print(f"Error creating spatial mosaic: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
