#!/usr/bin/env python3
"""
Feature Detection and Matching Pipeline for Photogrammetric Reconstruction
Detects keypoints and matches features between overlapping drone images
"""

import os
import numpy as np
import pandas as pd
import cv2
from pathlib import Path
import json
import pickle
from datetime import datetime
import warnings
from collections import defaultdict
import multiprocessing as mp
from functools import partial
import gc

def detect_features_worker(args):
    """
    Optimized worker function for multiprocessing feature detection
    
    Parameters:
    -----------
    args : tuple
        (image_path, feature_params, processing_params)
        
    Returns:
    --------
    tuple : (keypoints, descriptors, image_id)
    """
    image_path, feature_params, processing_params = args
    
    try:
        # Create detector locally in worker process
        algorithm = feature_params['algorithm']
        
        if algorithm == 'SIFT':
            detector = cv2.SIFT_create(
                nfeatures=feature_params['max_features'],
                contrastThreshold=feature_params['contrast_threshold'],
                edgeThreshold=feature_params['edge_threshold'],
                sigma=feature_params['sigma']
            )
        elif algorithm == 'ORB':
            detector = cv2.ORB_create(nfeatures=feature_params['max_features'])
        elif algorithm == 'AKAZE':
            detector = cv2.AKAZE_create()
        else:
            raise ValueError(f"Unsupported algorithm: {algorithm}")
        
        # Optimized preprocessing
        try:
            # Read DNG file with balanced settings
            with rawpy.imread(str(image_path)) as raw:
                rgb_image = raw.postprocess(
                    use_camera_wb=True,
                    half_size=False,  # Full size for better matching
                    no_auto_bright=True,
                    output_bps=8,
                    bright=1.0
                )
            
            # Convert to grayscale
            gray_image = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2GRAY)
            
            # Apply aggressive scaling for speed
            scale = processing_params['image_scale']
            if scale != 1.0:
                new_width = int(gray_image.shape[1] * scale)
                new_height = int(gray_image.shape[0] * scale)
                gray_image = cv2.resize(gray_image, (new_width, new_height), 
                                      interpolation=cv2.INTER_LINEAR)
            
            # Skip histogram equalization for speed (optional)
            # gray_image = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8)).apply(gray_image)
            
        except Exception as e:
            return None, None, image_path.stem
        
        # Detect keypoints and compute descriptors
        keypoints, descriptors = detector.detectAndCompute(gray_image, None)
        
        if descriptors is None or len(keypoints) == 0:
            return None, None, image_path.stem
        
        # Convert keypoints to serializable format (consistent with other method)
        kp_data = []
        for kp in keypoints:
            kp_data.append({
                'x': float(kp.pt[0]),
                'y': float(kp.pt[1]),
                'size': float(kp.size),
                'angle': float(kp.angle),
                'response': float(kp.response),
                'octave': int(kp.octave),
                'class_id': int(kp.class_id)
            })
        
        return kp_data, descriptors, image_path.stem
        
    except Exception as e:
        return None, None, image_path.stem

try:
    import rawpy
except ImportError:
    print("rawpy not found. Install with: pip install rawpy")

try:
    from sklearn.neighbors import NearestNeighbors
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False
    print("scikit-learn not found. Install with: pip install scikit-learn")

class FeatureMatchingPipeline:
    """
    Comprehensive feature detection and matching pipeline for drone imagery
    """
    
    def __init__(self, image_directory, metadata_csv, output_dir="feature_matching"):
        """
        Initialize feature matching pipeline
        
        Parameters:
        -----------
        image_directory : str
            Path to directory containing DNG files
        metadata_csv : str
            Path to CSV file with image metadata and GPS coordinates
        output_dir : str
            Directory to save matching results
        """
        self.image_dir = Path(image_directory)
        self.metadata_csv = metadata_csv
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        # Load metadata
        self.metadata = pd.read_csv(metadata_csv)
        self.metadata_dict = {}
        
        # Feature detection parameters (balanced for speed and quality)
        self.feature_params = {
            'algorithm': 'SIFT',  # SIFT for better matching quality
            'max_features': 1500,  # More features for better matches
            'contrast_threshold': 0.04,  # SIFT parameter
            'edge_threshold': 10,        # SIFT parameter
            'sigma': 1.6                 # SIFT parameter
        }
        
        # Matching parameters
        self.matching_params = {
            'matcher_type': 'FLANN',     # or 'BF' (Brute Force)
            'ratio_threshold': 0.7,      # Lowe's ratio test
            'min_matches': 50,           # Minimum matches to consider valid
            'ransac_threshold': 5.0,     # RANSAC reprojection threshold
            'ransac_confidence': 0.99    # RANSAC confidence
        }
        
        # Processing parameters (balanced for speed and quality)
        self.processing_params = {
            'image_scale': 0.4,          # Larger scale for better matching
            'overlap_threshold': 0.6,    # Lower threshold for more matches
            'max_distance_km': 0.15,     # Reasonable distance for matching
            'use_multiprocessing': True,
            'num_processes': min(mp.cpu_count() - 1, 8),  # Cap at 8 processes
            'batch_size': 50,            # Process in smaller batches
            'skip_matching': False       # Ensure matching runs
        }
        
        # Initialize feature detector
        self._initialize_detector()
        
        # Initialize matcher
        self._initialize_matcher()
        
        # Storage for results
        self.keypoints_db = {}
        self.descriptors_db = {}
        self.matches_db = defaultdict(list)
        
    def _initialize_detector(self):
        """Initialize feature detector based on algorithm choice"""
        self.detector = self._create_detector()
        print(f"Initialized {self.feature_params['algorithm']} feature detector")
    
    def _initialize_matcher(self):
        """Initialize feature matcher based on algorithm and matcher type"""
        if self.matching_params['matcher_type'] == 'FLANN':
            # FLANN parameters for SIFT/SURF
            if self.feature_params['algorithm'] in ['SIFT', 'SURF']:
                FLANN_INDEX_KDTREE = 1
                index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
            else:  # ORB, AKAZE
                FLANN_INDEX_LSH = 6
                index_params = dict(algorithm=FLANN_INDEX_LSH,
                                  table_number=6,
                                  key_size=12,
                                  multi_probe_level=1)
            
            search_params = dict(checks=50)
            self.matcher = cv2.FlannBasedMatcher(index_params, search_params)
        else:  # Brute Force matcher
            if self.feature_params['algorithm'] in ['SIFT', 'SURF']:
                self.matcher = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)
            else:  # ORB, AKAZE
                self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    
    def _create_detector(self):
        """Create a feature detector (used for multiprocessing compatibility)"""
        algorithm = self.feature_params['algorithm']
        
        if algorithm == 'SIFT':
            return cv2.SIFT_create(
                nfeatures=self.feature_params['max_features'],
                contrastThreshold=self.feature_params['contrast_threshold'],
                edgeThreshold=self.feature_params['edge_threshold'],
                sigma=self.feature_params['sigma']
            )
        elif algorithm == 'ORB':
            return cv2.ORB_create(nfeatures=self.feature_params['max_features'])
        elif algorithm == 'AKAZE':
            return cv2.AKAZE_create()
        else:
            raise ValueError(f"Unsupported algorithm: {algorithm}")
    
    def _initialize_matcher(self):
        """Initialize feature matcher"""
        if self.matching_params['matcher_type'] == 'FLANN':
            # FLANN parameters for SIFT/SURF
            if self.feature_params['algorithm'] in ['SIFT', 'SURF']:
                FLANN_INDEX_KDTREE = 1
                index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
            else:  # For ORB, AKAZE
                FLANN_INDEX_LSH = 6
                index_params = dict(algorithm=FLANN_INDEX_LSH,
                                  table_number=6,
                                  key_size=12,
                                  multi_probe_level=1)
            
            search_params = dict(checks=50)
            self.matcher = cv2.FlannBasedMatcher(index_params, search_params)
        else:
            # Brute Force matcher
            if self.feature_params['algorithm'] in ['SIFT', 'SURF']:
                self.matcher = cv2.BFMatcher(cv2.NORM_L2)
            else:
                self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        
        print(f"Initialized {self.matching_params['matcher_type']} matcher")
    
    def preprocess_image(self, image_path):
        """
        Preprocess raw DNG image for feature detection
        
        Parameters:
        -----------
        image_path : Path
            Path to DNG file
            
        Returns:
        --------
        np.ndarray : Preprocessed grayscale image
        """
        try:
            # Read DNG file
            with rawpy.imread(str(image_path)) as raw:
                # Basic postprocessing to RGB
                rgb_image = raw.postprocess(
                    use_camera_wb=True,
                    half_size=False,
                    no_auto_bright=True,
                    output_bps=8
                )
            
            # Convert to grayscale
            gray_image = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2GRAY)
            
            # Scale image if specified
            if self.processing_params['image_scale'] != 1.0:
                scale = self.processing_params['image_scale']
                new_width = int(gray_image.shape[1] * scale)
                new_height = int(gray_image.shape[0] * scale)
                gray_image = cv2.resize(gray_image, (new_width, new_height))
            
            # Apply histogram equalization for better feature detection
            gray_image = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8)).apply(gray_image)
            
            return gray_image
            
        except Exception as e:
            print(f"Error preprocessing {image_path}: {e}")
            return None
    
    def detect_features_single_image(self, image_path):
        """
        Detect features in a single image
        
        Parameters:
        -----------
        image_path : Path
            Path to image file
            
        Returns:
        --------
        tuple : (keypoints, descriptors, image_id)
        """
        try:
            # Create detector locally to avoid pickle issues in multiprocessing
            detector = self._create_detector()
            
            # Preprocess image
            image = self.preprocess_image(image_path)
            if image is None:
                return None, None, image_path.stem
            
            # Detect keypoints and compute descriptors
            keypoints, descriptors = detector.detectAndCompute(image, None)
            
            # Convert keypoints to serializable format
            kp_data = []
            for kp in keypoints:
                kp_data.append({
                    'x': float(kp.pt[0]),
                    'y': float(kp.pt[1]),
                    'size': float(kp.size),
                    'angle': float(kp.angle),
                    'response': float(kp.response),
                    'octave': int(kp.octave),
                    'class_id': int(kp.class_id)
                })
            
            print(f"✓ {image_path.stem}: {len(keypoints)} features detected")
            return kp_data, descriptors, image_path.stem
            
        except Exception as e:
            print(f"✗ Error detecting features in {image_path}: {e}")
            return None, None, image_path.stem
    
    def detect_features_batch(self, image_list=None):
        """
        Detect features in all images using batch processing
        
        Parameters:
        -----------
        image_list : list, optional
            List of specific images to process. If None, processes all DNG files
        """
        print("Starting batch feature detection...")
        
        # Get image list
        if image_list is None:
            image_files = list(self.image_dir.glob("*.dng")) + list(self.image_dir.glob("*.DNG"))
        else:
            image_files = [self.image_dir / img for img in image_list]
        
        if not image_files:
            raise ValueError("No DNG files found!")
        
        print(f"Processing {len(image_files)} images...")
        
        # Process images in batches for better memory management
        batch_size = self.processing_params.get('batch_size', 50)
        results = []
        
        if self.processing_params['use_multiprocessing'] and len(image_files) > 1:
            print(f"Using multiprocessing with {self.processing_params['num_processes']} processes")
            print(f"Processing {len(image_files)} images in batches of {batch_size}")
            
            # Process in batches to manage memory
            for i in range(0, len(image_files), batch_size):
                batch_files = image_files[i:i+batch_size]
                batch_num = i // batch_size + 1
                total_batches = (len(image_files) + batch_size - 1) // batch_size
                
                print(f"Processing batch {batch_num}/{total_batches} ({len(batch_files)} images)")
                
                # Prepare arguments for worker function
                worker_args = [(img, self.feature_params, self.processing_params) for img in batch_files]
                
                with mp.Pool(self.processing_params['num_processes']) as pool:
                    batch_results = pool.map(detect_features_worker, worker_args)
                    results.extend(batch_results)
                
                # Force garbage collection between batches
                gc.collect()
        else:
            print("Using sequential processing")
            results = [self.detect_features_single_image(img) for img in image_files]
        
        # Store results
        successful_detections = 0
        for kp_data, descriptors, image_id in results:
            if kp_data is not None and descriptors is not None:
                self.keypoints_db[image_id] = kp_data
                self.descriptors_db[image_id] = descriptors
                successful_detections += 1
        
        print(f"\nFeature detection complete:")
        print(f"✓ Successfully processed: {successful_detections}/{len(image_files)} images")
        
        # Save feature database
        self._save_features()
    
    def _save_features(self):
        """Save detected features to disk"""
        # Save keypoints as JSON
        keypoints_file = self.output_dir / "keypoints.json"
        with open(keypoints_file, 'w') as f:
            json.dump(self.keypoints_db, f, indent=2)
        
        # Save descriptors as pickle (binary format for numpy arrays)
        descriptors_file = self.output_dir / "descriptors.pkl"
        with open(descriptors_file, 'wb') as f:
            pickle.dump(self.descriptors_db, f)
        
        print(f"Features saved to {keypoints_file} and {descriptors_file}")
    
    def _load_features(self):
        """Load previously detected features from disk"""
        keypoints_file = self.output_dir / "keypoints.json"
        descriptors_file = self.output_dir / "descriptors.pkl"
        
        if keypoints_file.exists() and descriptors_file.exists():
            with open(keypoints_file, 'r') as f:
                self.keypoints_db = json.load(f)
            
            with open(descriptors_file, 'rb') as f:
                self.descriptors_db = pickle.load(f)
            
            print(f"Loaded features for {len(self.keypoints_db)} images")
            return True
        
        return False
    
    def calculate_image_overlap(self, img1_metadata, img2_metadata):
        """
        Estimate potential overlap between two images based on GPS, heading, and camera parameters
        
        Parameters:
        -----------
        img1_metadata : dict
            Metadata for first image
        img2_metadata : dict
            Metadata for second image
            
        Returns:
        --------
        float : Estimated overlap ratio (0-1)
        """
        try:
            # Get GPS coordinates
            lat1, lon1 = img1_metadata['latitude'], img1_metadata['longitude']
            lat2, lon2 = img2_metadata['latitude'], img2_metadata['longitude']
            
            # Calculate distance using Haversine formula
            from math import radians, cos, sin, asin, sqrt, atan2, degrees
            
            # Convert to radians
            lat1, lon1, lat2, lon2 = map(radians, [lat1, lon1, lat2, lon2])
            
            # Haversine formula for distance
            dlat = lat2 - lat1
            dlon = lon2 - lon1
            a = sin(dlat/2)**2 + cos(lat1) * cos(lat2) * sin(dlon/2)**2
            distance_m = 2 * asin(sqrt(a)) * 6371000  # Earth radius in meters
            
            # Calculate bearing between images
            y = sin(dlon) * cos(lat2)
            x = cos(lat1) * sin(lat2) - sin(lat1) * cos(lat2) * cos(dlon)
            bearing_deg = degrees(atan2(y, x))
            bearing_deg = (bearing_deg + 360) % 360  # Normalize to 0-360
            
            # Calculate effective image orientation by combining flight yaw and gimbal yaw
            # Effective image orientation = FlightYaw + GimbalYaw
            flight_yaw1 = img1_metadata.get('flight_yaw_degree', img1_metadata.get('flight_heading', 0))
            gimbal_yaw1 = img1_metadata.get('gimbal_yaw_degree', 0)
            heading1 = (flight_yaw1 + gimbal_yaw1) % 360
            
            flight_yaw2 = img2_metadata.get('flight_yaw_degree', img2_metadata.get('flight_heading', 0))
            gimbal_yaw2 = img2_metadata.get('gimbal_yaw_degree', 0)
            heading2 = (flight_yaw2 + gimbal_yaw2) % 360
            
            # Estimate ground coverage based on altitude and camera parameters
            altitude = img1_metadata.get('altitude', img1_metadata.get('relative_altitude', 80))  # Default 80m
            focal_length = img1_metadata.get('focal_length_mm', 6.72)  # DJI Mini 4 Pro default
            sensor_width = img1_metadata.get('sensor_width_mm', 9.7)
            sensor_height = img1_metadata.get('sensor_height_mm', 7.3)
            
            # Calculate field of view
            fov_horizontal = 2 * degrees(atan2(sensor_width / 2, focal_length))
            fov_vertical = 2 * degrees(atan2(sensor_height / 2, focal_length))
            
            # Ground coverage dimensions
            ground_width = 2 * altitude * sin(radians(fov_horizontal / 2))
            ground_height = 2 * altitude * sin(radians(fov_vertical / 2))
            
            # Calculate heading-aware overlap
            # Check if images are pointing in similar directions
            heading_diff = abs(heading1 - heading2)
            heading_diff = min(heading_diff, 360 - heading_diff)  # Shortest angular distance
            
            # Reduce overlap probability if headings are very different
            heading_factor = 1.0
            if heading_diff > 90:  # Images pointing in opposite directions
                heading_factor = 0.3
            elif heading_diff > 45:  # Significant heading difference
                heading_factor = 0.7
            
            # Calculate directional overlap based on relative position and heading
            # Check if second image is in the field of view of the first
            relative_bearing = abs(bearing_deg - heading1)
            relative_bearing = min(relative_bearing, 360 - relative_bearing)
            
            # Images are more likely to overlap if they're in each other's FOV
            fov_factor = 1.0
            if relative_bearing > fov_horizontal / 2:
                fov_factor = max(0.1, 1.0 - (relative_bearing - fov_horizontal / 2) / 90)
            
            # Calculate base overlap using the larger ground dimension
            max_coverage = max(ground_width, ground_height)
            if distance_m >= max_coverage:
                base_overlap = 0.0
            else:
                base_overlap = 1.0 - (distance_m / max_coverage)
            
            # Apply heading and FOV factors
            final_overlap = base_overlap * heading_factor * fov_factor
            
            return max(0.0, min(1.0, final_overlap))
            
        except Exception as e:
            print(f"Error calculating overlap: {e}")
            return 0.0
    
    def find_image_pairs(self):
        """
        Find potentially overlapping image pairs based on GPS proximity
        
        Returns:
        --------
        list : List of (image1_id, image2_id) tuples for matching
        """
        print("Finding overlapping image pairs...")
        
        # Create metadata lookup dictionary
        for _, row in self.metadata.iterrows():
            if pd.notna(row['latitude']) and pd.notna(row['longitude']):
                filename_base = Path(row['filename']).stem
                self.metadata_dict[filename_base] = row.to_dict()
        
        image_pairs = []
        image_ids = list(self.keypoints_db.keys())
        
        print(f"Analyzing {len(image_ids)} images for potential pairs...")
        
        for i, img1_id in enumerate(image_ids):
            if img1_id not in self.metadata_dict:
                continue
            
            img1_meta = self.metadata_dict[img1_id]
            
            for j, img2_id in enumerate(image_ids[i+1:], i+1):
                if img2_id not in self.metadata_dict:
                    continue
                
                img2_meta = self.metadata_dict[img2_id]
                
                # Calculate potential overlap
                overlap = self.calculate_image_overlap(img1_meta, img2_meta)
                
                # Check if pair is worth matching
                if overlap >= self.processing_params['overlap_threshold']:
                    image_pairs.append((img1_id, img2_id, overlap))
        
        # Sort pairs by overlap (highest first)
        image_pairs.sort(key=lambda x: x[2], reverse=True)
        
        print(f"Found {len(image_pairs)} potentially overlapping pairs")
        return image_pairs
    
    def match_features_pair(self, img1_id, img2_id):
        """
        Match features between two images
        
        Parameters:
        -----------
        img1_id : str
            First image identifier
        img2_id : str
            Second image identifier
            
        Returns:
        --------
        dict : Match results including keypoints and descriptors
        """
        try:
            # Get descriptors
            desc1 = self.descriptors_db[img1_id]
            desc2 = self.descriptors_db[img2_id]
            
            if desc1 is None or desc2 is None:
                return None
            
            # Ensure descriptors are float32 for FLANN
            if desc1.dtype != np.float32:
                desc1 = desc1.astype(np.float32)
            if desc2.dtype != np.float32:
                desc2 = desc2.astype(np.float32)
            
            # Find matches using k-nearest neighbors
            if len(desc1) < 2 or len(desc2) < 2:
                return None
            
            matches = self.matcher.knnMatch(desc1, desc2, k=2)
            
            # Apply Lowe's ratio test
            good_matches = []
            for match_pair in matches:
                if len(match_pair) == 2:
                    m, n = match_pair
                    if m.distance < self.matching_params['ratio_threshold'] * n.distance:
                        good_matches.append(m)
            
            # Check minimum match requirement
            if len(good_matches) < self.matching_params['min_matches']:
                return None
            
            # Extract matched keypoints
            kp1 = self.keypoints_db[img1_id]
            kp2 = self.keypoints_db[img2_id]
            
            # Get coordinates of matched keypoints
            # Handle both list and dict formats for keypoints
            if isinstance(kp1[0], dict):
                pts1 = np.float32([[kp1[m.queryIdx]['x'], kp1[m.queryIdx]['y']] for m in good_matches]).reshape(-1, 1, 2)
                pts2 = np.float32([[kp2[m.trainIdx]['x'], kp2[m.trainIdx]['y']] for m in good_matches]).reshape(-1, 1, 2)
            else:  # List format: [x, y, size, angle, response]
                pts1 = np.float32([[kp1[m.queryIdx][0], kp1[m.queryIdx][1]] for m in good_matches]).reshape(-1, 1, 2)
                pts2 = np.float32([[kp2[m.trainIdx][0], kp2[m.trainIdx][1]] for m in good_matches]).reshape(-1, 1, 2)
            
            # Find fundamental matrix using RANSAC
            if len(pts1) >= 8:  # Minimum points for fundamental matrix
                F, mask = cv2.findFundamentalMat(
                    pts1, pts2, 
                    cv2.FM_RANSAC,
                    self.matching_params['ransac_threshold'],
                    self.matching_params['ransac_confidence']
                )
                
                # Filter matches using RANSAC mask
                if mask is not None:
                    inlier_matches = [good_matches[i] for i in range(len(mask)) if mask[i]]
                    inlier_pts1 = pts1[mask.ravel() == 1]
                    inlier_pts2 = pts2[mask.ravel() == 1]
                else:
                    inlier_matches = good_matches
                    inlier_pts1 = pts1
                    inlier_pts2 = pts2
                    F = None
            else:
                inlier_matches = good_matches
                inlier_pts1 = pts1
                inlier_pts2 = pts2
                F = None
            
            # Create match result
            match_result = {
                'image1': img1_id,
                'image2': img2_id,
                'num_matches_raw': len(good_matches),
                'num_matches_inliers': len(inlier_matches),
                'fundamental_matrix': F.tolist() if F is not None else None,
                'matches': [
                    {
                        'queryIdx': m.queryIdx,
                        'trainIdx': m.trainIdx,
                        'distance': float(m.distance),
                        'pt1': [float(inlier_pts1[i][0][0]), float(inlier_pts1[i][0][1])],
                        'pt2': [float(inlier_pts2[i][0][0]), float(inlier_pts2[i][0][1])]
                    }
                    for i, m in enumerate(inlier_matches)
                ]
            }
            
            return match_result
            
        except Exception as e:
            print(f"Error matching {img1_id} - {img2_id}: {e}")
            return None
    
    def match_features_batch(self, image_pairs=None):
        """
        Match features for all image pairs
        
        Parameters:
        -----------
        image_pairs : list, optional
            Specific pairs to match. If None, finds pairs automatically
        """
        print("Starting feature matching...")
        
        # Initialize matcher
        self._initialize_matcher()
        
        # Get image pairs if not provided
        if image_pairs is None:
            pairs_with_overlap = self.find_image_pairs()
            image_pairs = [(p[0], p[1]) for p in pairs_with_overlap]
        
        print(f"Matching {len(image_pairs)} image pairs...")
        
        # Match pairs
        successful_matches = 0
        total_inlier_matches = 0
        
        for i, (img1_id, img2_id) in enumerate(image_pairs):
            print(f"[{i+1}/{len(image_pairs)}] Matching {img1_id} - {img2_id}")
            
            match_result = self.match_features_pair(img1_id, img2_id)
            
            if match_result is not None:
                pair_key = f"{img1_id}_{img2_id}"
                self.matches_db[pair_key] = match_result
                successful_matches += 1
                total_inlier_matches += match_result['num_matches_inliers']
                
                print(f"  ✓ {match_result['num_matches_inliers']} inlier matches")
            else:
                print(f"  ✗ No valid matches found")
            
            # Periodic cleanup
            if i % 100 == 0:
                gc.collect()
        
        print(f"\nFeature matching complete:")
        print(f"✓ Successfully matched: {successful_matches}/{len(image_pairs)} pairs")
        print(f"✓ Total inlier matches: {total_inlier_matches}")
        print(f"✓ Average matches per successful pair: {total_inlier_matches/max(successful_matches,1):.1f}")
        
        # Save matches
        self._save_matches()
    
    def _save_matches(self):
        """Save feature matches to disk"""
        matches_file = self.output_dir / "feature_matches.json"
        
        # Convert to regular dict for JSON serialization
        matches_dict = dict(self.matches_db)
        
        with open(matches_file, 'w') as f:
            json.dump(matches_dict, f, indent=2)
        
        print(f"Matches saved to {matches_file}")
        
        # Save summary statistics
        self._save_matching_statistics()
    
    def _save_matching_statistics(self):
        """Save matching statistics and quality metrics"""
        stats_file = self.output_dir / "matching_statistics.json"
        
        if not self.matches_db:
            return
        
        # Calculate statistics
        match_counts = [m['num_matches_inliers'] for m in self.matches_db.values()]
        
        statistics = {
            'processing_timestamp': datetime.now().isoformat(),
            'total_image_pairs_attempted': len(self.matches_db),
            'successful_matches': len([m for m in match_counts if m > 0]),
            'total_feature_matches': sum(match_counts),
            'average_matches_per_pair': np.mean(match_counts),
            'median_matches_per_pair': np.median(match_counts),
            'std_matches_per_pair': np.std(match_counts),
            'min_matches_per_pair': min(match_counts),
            'max_matches_per_pair': max(match_counts),
            'feature_detection_params': self.feature_params,
            'matching_params': self.matching_params,
            'processing_params': self.processing_params
        }
        
        with open(stats_file, 'w') as f:
            json.dump(statistics, f, indent=2)
        
        print(f"Statistics saved to {stats_file}")
    
    def run_complete_pipeline(self, force_recompute=False, fast_mode=True):
        """
        Run the complete feature detection and matching pipeline
        
        Parameters:
        -----------
        force_recompute : bool
            If True, recompute features even if they exist
        fast_mode : bool
            Use optimized settings for speed
        """
        print("="*60)
        print("FEATURE DETECTION AND MATCHING PIPELINE")
        print("="*60)
        
        if fast_mode:
            print("Fast mode enabled - using balanced settings for quality matches")
            # Balance speed and quality for successful bundle adjustment
            self.feature_params['max_features'] = 1200  # Sufficient features
            self.processing_params['image_scale'] = 0.35  # Reasonable image size
            self.processing_params['max_distance_km'] = 0.12  # Good matching range
            self.matching_params['min_matches'] = 30  # Sufficient matches for triangulation
        
        # Load existing features if available
        if not force_recompute and self._load_features():
            print("Using existing feature detections")
        else:
            print("Starting feature detection...")
            self.detect_features_batch()
        
        # Check if we have features to work with
        if not self.keypoints_db:
            raise ValueError("No features detected! Check your images and parameters.")
        
        print(f"\nFeature detection summary:")
        print(f"- Images with features: {len(self.keypoints_db)}")
        
        feature_counts = []
        for img_id, kp_data in self.keypoints_db.items():
            feature_counts.append(len(kp_data))
        
        print(f"- Average features per image: {np.mean(feature_counts):.0f}")
        print(f"- Feature range: {min(feature_counts)} - {max(feature_counts)}")
        
        # Start feature matching
        print(f"\nStarting feature matching...")
        self.match_features_batch()
        
        print(f"\n" + "="*60)
        print("PIPELINE COMPLETE")
        print("="*60)


def main():
    """
    Command-line interface for the FeatureMatchingPipeline
    """
    import argparse
    
    parser = argparse.ArgumentParser(description='Feature matching pipeline for drone images')
    parser.add_argument('--image_dir', type=str, 
                       default="/Users/aaroncelestian/Library/CloudStorage/Dropbox/Data/Drone/DJI_002",
                       help='Directory containing DNG image files')
    parser.add_argument('--metadata_csv', type=str, required=True,
                       help='CSV file with image metadata and GPS coordinates')
    parser.add_argument('--output_dir', type=str, default='feature_matching_results',
                       help='Directory to save matching results')
    parser.add_argument('--algorithm', type=str, default='SIFT', choices=['SIFT', 'ORB', 'AKAZE'],
                       help='Feature detection algorithm')
    parser.add_argument('--max_features', type=int, default=2000,
                       help='Maximum number of features to detect per image')
    parser.add_argument('--overlap_threshold', type=float, default=0.3,
                       help='Minimum overlap threshold for image pairs')
    parser.add_argument('--max_workers', type=int, default=4,
                       help='Maximum number of worker processes')
    parser.add_argument('--max_images', type=int, default=None,
                       help='Maximum number of images to process (for testing)')
    
    args = parser.parse_args()
    
    # Initialize pipeline
    pipeline = FeatureMatchingPipeline(
        image_directory=args.image_dir,
        metadata_csv=args.metadata_csv,
        output_dir=args.output_dir
    )
    
    # Customize parameters based on arguments
    pipeline.feature_params.update({
        'algorithm': args.algorithm,
        'max_features': args.max_features,
        'contrast_threshold': 0.04
    })
    
    pipeline.matching_params.update({
        'ratio_threshold': 0.7,
        'min_matches': 50,
        'ransac_threshold': 5.0
    })
    
    pipeline.processing_params.update({
        'image_scale': 0.5,
        'overlap_threshold': args.overlap_threshold,
        'use_multiprocessing': True,
        'max_workers': args.max_workers
    })
    
    try:
        # Run complete pipeline with optional image limit
        if args.max_images:
            # Get consecutive images from metadata for better overlap
            metadata = pd.read_csv(args.metadata_csv)
            
            # Filter for nadir images only if nadir_image column exists
            if 'nadir_image' in metadata.columns:
                nadir_metadata = metadata[metadata['nadir_image'] == True].copy()
                total_images = len(metadata)
                nadir_images = len(nadir_metadata)
                print(f"Filtered to {nadir_images} nadir images out of {total_images} total images")
                
                if nadir_images == 0:
                    print("Warning: No nadir images found! Check gimbal pitch filtering.")
                    return
                    
                metadata = nadir_metadata
            else:
                print("Warning: No nadir_image column found. Processing all images.")
            
            metadata = metadata.sort_values('filename')  # Sort by filename for temporal order
            
            if len(metadata) > args.max_images:
                # Take consecutive images from the first flight for guaranteed overlap
                metadata_subset = metadata.head(args.max_images)
                image_names = metadata_subset['filename'].tolist()
                print(f"Limiting processing to {args.max_images} consecutive nadir images for testing")
                print(f"Using images: {image_names[0]} to {image_names[-1]}")
            else:
                image_names = metadata['filename'].tolist()
            
            # Run pipeline with limited images
            pipeline.detect_features_batch(image_names)
            pipeline.match_features_batch()
        else:
            # Run complete pipeline
            pipeline.run_complete_pipeline(force_recompute=False)
        
        print(f"\nResults saved to: {args.output_dir}/")
        print("Files generated:")
        print("- keypoints.json: Detected keypoints for all images")
        print("- descriptors.pkl: Feature descriptors (binary)")
        print("- feature_matches.json: All pairwise matches")
        print("- matching_statistics.json: Quality metrics and parameters")
        
    except Exception as e:
        print(f"Pipeline error: {e}")
        print("Check your image directory path and metadata CSV file.")


if __name__ == "__main__":
    main()
