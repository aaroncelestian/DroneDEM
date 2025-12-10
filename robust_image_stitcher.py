#!/usr/bin/env python3
"""
Robust Multi-Scale Image Stitcher with Non-Linear Optimization
Advanced feature detection, RANSAC outlier rejection, and least squares refinement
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
from scipy.spatial.distance import cdist
from skimage import feature, filters, transform, exposure
import matplotlib.pyplot as plt

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class RobustImageStitcher:
    """
    Advanced image stitcher with multi-scale feature detection, RANSAC outlier rejection,
    and non-linear least squares optimization for precise image positioning
    """
    
    def __init__(self, metadata_csv: str, image_directory: str, max_images: int = None):
        """Initialize robust image stitcher"""
        self.metadata_csv = metadata_csv
        self.image_directory = Path(image_directory)
        self.max_images = max_images
        self.df = None
        self.gsd = None
        self.registration_results = []
        self.feature_detectors = self._initialize_detectors()
        
    def _initialize_detectors(self) -> Dict[str, Any]:
        """Initialize multiple feature detectors for robust matching"""
        detectors = {}
        
        # SIFT - Scale-invariant, excellent for aerial imagery
        detectors['sift'] = cv2.SIFT_create(
            nfeatures=2000,
            nOctaveLayers=3,
            contrastThreshold=0.04,
            edgeThreshold=10,
            sigma=1.6
        )
        
        # ORB - Fast binary descriptor, rotation invariant
        detectors['orb'] = cv2.ORB_create(
            nfeatures=2000,
            scaleFactor=1.2,
            nlevels=8,
            edgeThreshold=31,
            firstLevel=0,
            WTA_K=2,
            scoreType=cv2.ORB_HARRIS_SCORE,
            patchSize=31,
            fastThreshold=20
        )
        
        # AKAZE - Good for textured regions
        detectors['akaze'] = cv2.AKAZE_create(
            descriptor_type=cv2.AKAZE_DESCRIPTOR_MLDB,
            descriptor_size=0,
            descriptor_channels=3,
            threshold=0.001,
            nOctaves=4,
            nOctaveLayers=4,
            diffusivity=cv2.KAZE_DIFF_PM_G2
        )
        
        return detectors
    
    def load_metadata(self) -> pd.DataFrame:
        """Load and filter metadata for sequential nadir images"""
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
        
        # Sort by timestamp and limit if specified
        if 'timestamp' in gps_data.columns:
            gps_data = gps_data.sort_values('timestamp').reset_index(drop=True)
        elif 'filename' in gps_data.columns:
            gps_data = gps_data.sort_values('filename').reset_index(drop=True)
        
        if self.max_images and len(gps_data) > self.max_images:
            gps_data = gps_data.head(self.max_images).copy()
            logger.info(f"Limited to first {self.max_images} images for robust stitching")
        
        self.df = gps_data.reset_index(drop=True)
        self._calculate_gsd()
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
    
    def load_image(self, filename: str, target_width: int = 2000) -> Optional[np.ndarray]:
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
    
    def enhance_image_for_features(self, image: np.ndarray) -> np.ndarray:
        """Advanced image enhancement for robust feature detection"""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image
        
        # Multi-scale enhancement
        enhanced_images = []
        
        # CLAHE for contrast enhancement
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        clahe_enhanced = clahe.apply(gray)
        enhanced_images.append(clahe_enhanced)
        
        # Unsharp masking for edge enhancement
        gaussian = cv2.GaussianBlur(gray, (0, 0), 2.0)
        unsharp = cv2.addWeighted(gray, 1.5, gaussian, -0.5, 0)
        enhanced_images.append(unsharp)
        
        # Bilateral filter for noise reduction while preserving edges
        bilateral = cv2.bilateralFilter(gray, 9, 75, 75)
        enhanced_images.append(bilateral)
        
        # Combine enhancements
        combined = np.mean(enhanced_images, axis=0).astype(np.uint8)
        
        return combined
    
    def detect_features_multiscale(self, image: np.ndarray) -> Tuple[List, List, str]:
        """Detect features using multiple detectors and scales"""
        enhanced = self.enhance_image_for_features(image)
        
        best_keypoints = []
        best_descriptors = None
        best_detector = 'none'
        max_features = 0
        
        # Try each detector
        for detector_name, detector in self.feature_detectors.items():
            try:
                # Multi-scale detection
                scales = [1.0, 0.8, 1.2]
                all_kp = []
                all_desc = []
                
                for scale in scales:
                    if scale != 1.0:
                        h, w = enhanced.shape
                        new_h, new_w = int(h * scale), int(w * scale)
                        scaled_img = cv2.resize(enhanced, (new_w, new_h))
                    else:
                        scaled_img = enhanced
                    
                    kp, desc = detector.detectAndCompute(scaled_img, None)
                    
                    if desc is not None and len(kp) > 0:
                        # Scale keypoints back to original size
                        if scale != 1.0:
                            for k in kp:
                                k.pt = (k.pt[0] / scale, k.pt[1] / scale)
                        
                        all_kp.extend(kp)
                        if len(all_desc) == 0:
                            all_desc = desc
                        else:
                            all_desc = np.vstack([all_desc, desc])
                
                # Check if this detector found more features
                if len(all_kp) > max_features:
                    max_features = len(all_kp)
                    best_keypoints = all_kp
                    best_descriptors = all_desc
                    best_detector = detector_name
                    
            except Exception as e:
                logger.warning(f"Feature detection failed for {detector_name}: {e}")
                continue
        
        logger.info(f"Best detector: {best_detector} with {max_features} features")
        return best_keypoints, best_descriptors, best_detector
    
    def match_features_robust(self, desc1: np.ndarray, desc2: np.ndarray, 
                             kp1: List, kp2: List, detector_type: str) -> List:
        """Robust feature matching with multiple strategies"""
        if desc1 is None or desc2 is None or len(desc1) < 10 or len(desc2) < 10:
            return []
        
        matches = []
        
        # Choose matcher based on descriptor type
        if detector_type == 'orb':
            matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        else:
            FLANN_INDEX_KDTREE = 1
            index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
            search_params = dict(checks=50)
            matcher = cv2.FlannBasedMatcher(index_params, search_params)
        
        try:
            # K-nearest neighbor matching
            knn_matches = matcher.knnMatch(desc1, desc2, k=2)
            
            # Apply Lowe's ratio test
            good_matches = []
            for match_pair in knn_matches:
                if len(match_pair) == 2:
                    m, n = match_pair
                    if m.distance < 0.75 * n.distance:
                        good_matches.append(m)
            
            # Additional geometric filtering with RANSAC
            if len(good_matches) >= 4:
                src_pts = np.float32([kp1[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
                dst_pts = np.float32([kp2[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)
                
                # RANSAC for geometric verification
                homography, mask = cv2.findHomography(
                    src_pts, dst_pts, 
                    cv2.RANSAC, 
                    ransacReprojThreshold=5.0,
                    maxIters=2000,
                    confidence=0.99
                )
                
                if homography is not None and mask is not None:
                    inlier_matches = [good_matches[i] for i in range(len(good_matches)) if mask[i]]
                    matches = inlier_matches
                    logger.info(f"RANSAC filtering: {len(good_matches)} → {len(matches)} inliers")
                else:
                    logger.warning("RANSAC failed to find valid homography")
            
        except Exception as e:
            logger.warning(f"Feature matching failed: {e}")
        
        return matches
    
    def optimize_transform_nonlinear(self, matches: List, kp1: List, kp2: List, 
                                   initial_transform: np.ndarray) -> Optional[np.ndarray]:
        """Non-linear least squares optimization of transformation parameters"""
        if len(matches) < 6:
            return None
        
        # Extract matched point coordinates
        src_pts = np.array([kp1[m.queryIdx].pt for m in matches])
        dst_pts = np.array([kp2[m.trainIdx].pt for m in matches])
        
        # Initial parameters: [tx, ty, rotation, scale_x, scale_y, shear]
        initial_params = np.array([
            initial_transform[0, 2],  # tx
            initial_transform[1, 2],  # ty
            0.0,                      # rotation
            1.0,                      # scale_x
            1.0,                      # scale_y
            0.0                       # shear
        ])
        
        def transform_residuals(params):
            """Calculate residuals for least squares optimization"""
            tx, ty, rotation, scale_x, scale_y, shear = params
            
            # Build transformation matrix
            cos_r = np.cos(rotation)
            sin_r = np.sin(rotation)
            
            transform_matrix = np.array([
                [scale_x * cos_r - shear * sin_r, -scale_x * sin_r - shear * cos_r, tx],
                [scale_y * sin_r, scale_y * cos_r, ty],
                [0, 0, 1]
            ])
            
            # Transform source points
            src_homogeneous = np.column_stack([src_pts, np.ones(len(src_pts))])
            transformed_pts = (transform_matrix @ src_homogeneous.T).T[:, :2]
            
            # Calculate residuals
            residuals = (transformed_pts - dst_pts).flatten()
            return residuals
        
        try:
            # Perform optimization
            result = least_squares(
                transform_residuals, 
                initial_params,
                method='lm',  # Levenberg-Marquardt
                max_nfev=1000,
                ftol=1e-8,
                xtol=1e-8
            )
            
            if result.success:
                # Build optimized transformation matrix
                tx, ty, rotation, scale_x, scale_y, shear = result.x
                
                cos_r = np.cos(rotation)
                sin_r = np.sin(rotation)
                
                optimized_transform = np.array([
                    [scale_x * cos_r - shear * sin_r, -scale_x * sin_r - shear * cos_r, tx],
                    [scale_y * sin_r, scale_y * cos_r, ty],
                    [0, 0, 1]
                ])
                
                # Calculate final RMS error
                final_residuals = transform_residuals(result.x)
                rms_error = np.sqrt(np.mean(final_residuals**2))
                
                logger.info(f"Non-linear optimization: RMS error = {rms_error:.2f} pixels")
                
                if rms_error < 10.0:
                    return optimized_transform
                else:
                    logger.warning(f"High RMS error ({rms_error:.2f}), using initial transform")
                    return initial_transform
            else:
                logger.warning("Non-linear optimization failed to converge")
                return initial_transform
                
        except Exception as e:
            logger.warning(f"Non-linear optimization error: {e}")
            return initial_transform
    
    def register_image_pair_robust(self, img1: np.ndarray, img2: np.ndarray, 
                                  idx1: int, idx2: int) -> Optional[Dict]:
        """Robust image registration using advanced feature matching and optimization"""
        
        # Multi-scale feature detection
        kp1, desc1, detector1 = self.detect_features_multiscale(img1)
        kp2, desc2, detector2 = self.detect_features_multiscale(img2)
        
        if len(kp1) < 10 or len(kp2) < 10:
            logger.warning(f"Insufficient features: {len(kp1)}, {len(kp2)}")
            return None
        
        logger.info(f"Detected features: {len(kp1)} (img1), {len(kp2)} (img2)")
        
        # Robust feature matching
        matches = self.match_features_robust(desc1, desc2, kp1, kp2, detector1)
        
        if len(matches) < 6:
            logger.warning(f"Insufficient matches: {len(matches)}")
            return None
        
        logger.info(f"Robust matches found: {len(matches)}")
        
        # Calculate initial transformation using matched points
        src_pts = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
        dst_pts = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
        
        # Estimate initial transformation
        initial_transform, mask = cv2.estimateAffinePartial2D(
            src_pts, dst_pts,
            method=cv2.RANSAC,
            ransacReprojThreshold=5.0,
            maxIters=2000,
            confidence=0.99
        )
        
        if initial_transform is None:
            logger.warning("Failed to estimate initial transformation")
            return None
        
        # Convert to 3x3 homogeneous matrix
        initial_transform_3x3 = np.vstack([initial_transform, [0, 0, 1]])
        
        # Non-linear least squares optimization
        optimized_transform = self.optimize_transform_nonlinear(
            matches, kp1, kp2, initial_transform_3x3
        )
        
        if optimized_transform is not None:
            # Calculate confidence based on number of inliers and RMS error
            inlier_ratio = len(matches) / min(len(kp1), len(kp2))
            confidence = min(1.0, inlier_ratio * 2.0)
            
            return {
                'method': 'robust_multiscale',
                'transform': optimized_transform,
                'confidence': confidence,
                'num_matches': len(matches),
                'detector': detector1,
                'inlier_ratio': inlier_ratio
            }
        
        return None
    
    def create_robust_mosaic(self, output_size: Tuple[int, int] = (8000, 6000)) -> np.ndarray:
        """Create mosaic using robust registration with non-linear optimization"""
        logger.info("Creating robust mosaic with advanced feature matching...")
        
        if self.df is None:
            self.load_metadata()
        
        if len(self.df) < 2:
            raise ValueError("Need at least 2 images for stitching")
        
        # Initialize mosaic canvas
        mosaic_width, mosaic_height = output_size
        mosaic = np.zeros((mosaic_height, mosaic_width, 3), dtype=np.float32)
        weight_map = np.zeros((mosaic_height, mosaic_width), dtype=np.float32)
        
        # Load first image as reference
        first_filename = self.df.iloc[0]['filename']
        prev_img = self.load_image(first_filename)
        
        if prev_img is None:
            raise ValueError(f"Could not load first image: {first_filename}")
        
        # Place first image in center of mosaic
        img_h, img_w = prev_img.shape[:2]
        start_x = (mosaic_width - img_w) // 2
        start_y = (mosaic_height - img_h) // 2
        
        # Initialize cumulative transform
        cumulative_transform = np.array([
            [1, 0, start_x],
            [0, 1, start_y],
            [0, 0, 1]
        ], dtype=np.float32)
        
        # Place first image
        self._place_image_in_mosaic(prev_img, cumulative_transform, mosaic, weight_map)
        successful_registrations = 1
        
        logger.info(f"Placed reference image: {first_filename}")
        
        # Process remaining images sequentially
        for i in range(1, len(self.df)):
            filename = self.df.iloc[i]['filename']
            curr_img = self.load_image(filename)
            
            if curr_img is None:
                logger.warning(f"Skipping image {filename} - could not load")
                continue
            
            logger.info(f"Processing image {i+1}/{len(self.df)}: {filename}")
            
            # Robust registration with current image
            registration_result = self.register_image_pair_robust(prev_img, curr_img, i-1, i)
            
            if registration_result is not None:
                # Apply registration result
                transform = registration_result['transform']
                
                # Update cumulative transform
                cumulative_transform = cumulative_transform @ transform
                
                # Place image in mosaic
                self._place_image_in_mosaic(curr_img, cumulative_transform, mosaic, weight_map)
                successful_registrations += 1
                
                # Store registration result
                self.registration_results.append({
                    'image_index': i,
                    'filename': filename,
                    'registration': registration_result
                })
                
                logger.info(f"Successfully registered using {registration_result['method']} "
                          f"({registration_result['num_matches']} matches, "
                          f"confidence: {registration_result['confidence']:.3f})")
            else:
                logger.warning(f"Failed to register {filename}")
            
            # Update previous image for next iteration
            prev_img = curr_img
        
        # Normalize mosaic by weights
        valid_mask = weight_map > 0
        mosaic[valid_mask] = mosaic[valid_mask] / weight_map[valid_mask, np.newaxis]
        
        # Convert to uint8
        mosaic = np.clip(mosaic, 0, 255).astype(np.uint8)
        
        logger.info(f"Robust stitching completed: {successful_registrations}/{len(self.df)} images successfully registered")
        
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
    
    def save_mosaic(self, output_path: str, mosaic_size: Tuple[int, int] = (8000, 6000)) -> str:
        """Generate and save robust mosaic"""
        logger.info("Generating robust mosaic with advanced feature matching...")
        
        # Create mosaic
        mosaic = self.create_robust_mosaic(mosaic_size)
        
        # Save as high-quality PNG
        output_path = Path(output_path)
        mosaic_pil = Image.fromarray(mosaic)
        mosaic_pil.save(output_path, format='PNG', optimize=True)
        
        logger.info(f"Robust mosaic saved: {output_path}")
        return str(output_path)
    
    def generate_registration_report(self, output_dir: str) -> str:
        """Generate detailed report about the robust registration process"""
        report_path = Path(output_dir) / "robust_registration_report.txt"
        
        with open(report_path, 'w') as f:
            f.write("ROBUST IMAGE REGISTRATION REPORT\n")
            f.write("=" * 50 + "\n\n")
            
            f.write("DATASET INFORMATION\n")
            f.write("-" * 20 + "\n")
            f.write(f"Total images processed: {len(self.df) if self.df is not None else 0}\n")
            f.write(f"Ground sample distance: {self.gsd:.4f} m/pixel\n")
            f.write(f"Successful registrations: {len(self.registration_results)}\n")
            f.write(f"Success rate: {len(self.registration_results)/len(self.df)*100:.1f}%\n")
            
            f.write(f"\nFEATURE DETECTION METHODS\n")
            f.write("-" * 20 + "\n")
            f.write("1. SIFT - Scale-invariant feature transform\n")
            f.write("2. ORB - Oriented FAST and Rotated BRIEF\n")
            f.write("3. AKAZE - Accelerated-KAZE\n")
            f.write("4. Multi-scale detection at 0.8x, 1.0x, 1.2x scales\n")
            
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
                f.write(f"  Method: {method}\n")
                f.write(f"  Detector: {result['registration'].get('detector', 'unknown')}\n")
                f.write(f"  Matches: {result['registration'].get('num_matches', 0)}\n")
                f.write(f"  Confidence: {result['registration'].get('confidence', 0):.3f}\n")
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
    """Example usage of the Robust Image Stitcher"""
    stitcher = RobustImageStitcher(
        metadata_csv="image_metadata_with_xmp_corrected_gps_coordinates.csv",
        image_directory="/path/to/images",
        max_images=50
    )
    
    try:
        # Load metadata
        stitcher.load_metadata()
        
        # Create and save mosaic
        print("Creating robust mosaic...")
        output_path = stitcher.save_mosaic("robust_mosaic.png", (8000, 6000))
        print(f"Mosaic saved: {output_path}")
        
    except Exception as e:
        print(f"Error creating robust mosaic: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
