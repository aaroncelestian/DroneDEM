#!/usr/bin/env python3
"""
Bundle Adjustment Pipeline for Photogrammetric Reconstruction
Simultaneously optimizes camera poses and 3D point positions using non-linear least squares
"""

import numpy as np
import pandas as pd
import json
import pickle
from pathlib import Path
from datetime import datetime
import warnings
from collections import defaultdict
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

try:
    from scipy.optimize import least_squares
    from scipy.sparse import lil_matrix
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False
    print("SciPy not found. Install with: pip install scipy")

try:
    import cv2
except ImportError:
    print("OpenCV not found. Install with: pip install opencv-python")

class BundleAdjustmentPipeline:
    """
    Complete bundle adjustment implementation for drone photogrammetry
    """
    
    def __init__(self, feature_matching_dir, metadata_csv, output_dir="bundle_adjustment", debug_mode=False, max_debug_images=20):
        """
        Initialize bundle adjustment pipeline
        
        Parameters:
        -----------
        feature_matching_dir : str
            Directory containing feature matching results
        metadata_csv : str
            Path to image metadata CSV
        output_dir : str
            Output directory for bundle adjustment results
        debug_mode : bool
            If True, use only a small subset of images for debugging
        max_debug_images : int
            Maximum number of images to use in debug mode
        """
        self.feature_dir = Path(feature_matching_dir)
        self.metadata_csv = metadata_csv
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        # Debug mode settings
        self.debug_mode = debug_mode
        self.max_debug_images = max_debug_images
        
        # Load input data with robust CSV reading
        self.metadata = pd.read_csv(metadata_csv, encoding='utf-8', on_bad_lines='skip')
        self.keypoints = {}
        self.matches = {}
        self.image_list = []
        
        # Bundle adjustment data structures
        self.cameras = {}           # Camera parameters and poses
        self.points_3d = {}         # 3D points
        self.observations = []      # 2D observations of 3D points
        self.point_indices = {}     # Map from point ID to index
        self.camera_indices = {}    # Map from camera ID to index
        
        # Optimization parameters
        self.ba_params = {
            'max_iterations': 100,
            'convergence_threshold': 1e-6,
            'robust_kernel': 'huber',    # 'huber', 'cauchy', or None
            'robust_threshold': 2.0,     # Threshold for robust kernel
            'regularization_weight': 1e-6,
            'fix_first_camera': True,    # Fix first camera as origin
            'optimize_intrinsics': False, # Optimize focal length, principal point
            'verbose': True
        }
        
        # Quality thresholds (relaxed for initial optimization)
        self.quality_params = {
            'min_track_length': 2,       # Minimum observations per 3D point (relaxed)
            'max_reprojection_error': 50.0,  # Maximum pixel error (relaxed)
            'min_triangulation_angle': 0.5 if debug_mode else 1.0,  # More relaxed in debug mode
            'max_depth_ratio': 100.0     # Maximum depth variation ratio
        }
        
        # Statistics tracking
        self.stats = {
            'initial_cameras': 0,
            'initial_points': 0,
            'initial_observations': 0,
            'final_cameras': 0,
            'final_points': 0,
            'final_observations': 0,
            'initial_reprojection_error': 0.0,
            'final_reprojection_error': 0.0,
            'optimization_iterations': 0,
            'convergence_achieved': False
        }
        
    def load_input_data(self):
        """Load feature matching results and prepare for bundle adjustment"""
        if self.debug_mode:
            print(f"Loading input data in DEBUG MODE (max {self.max_debug_images} images)...")
        else:
            print("Loading input data...")
        
        # Load keypoints
        keypoints_file = self.feature_dir / "keypoints.json"
        if not keypoints_file.exists():
            raise FileNotFoundError(f"Keypoints file not found: {keypoints_file}")
        
        with open(keypoints_file, 'r') as f:
            self.keypoints = json.load(f)
        
        # Load feature matches
        matches_file = self.feature_dir / "feature_matches.json"
        if not matches_file.exists():
            raise FileNotFoundError(f"Matches file not found: {matches_file}")
        
        with open(matches_file, 'r') as f:
            self.matches = json.load(f)
        
        # Get image list
        all_images = sorted(list(self.keypoints.keys()))
        
        # Apply debug mode filtering if enabled
        if self.debug_mode:
            # Select images with most feature matches for debugging
            image_match_counts = {}
            for img in all_images:
                count = 0
                for match_data in self.matches.values():
                    if match_data['image1'] == img or match_data['image2'] == img:
                        count += match_data['num_matches_inliers']
                image_match_counts[img] = count
            
            # Sort by match count and take top N
            sorted_images = sorted(image_match_counts.items(), key=lambda x: x[1], reverse=True)
            self.image_list = [img for img, _ in sorted_images[:self.max_debug_images]]
            
            # Filter matches to only include selected images
            filtered_matches = {}
            for pair_key, match_data in self.matches.items():
                if (match_data['image1'] in self.image_list and 
                    match_data['image2'] in self.image_list):
                    filtered_matches[pair_key] = match_data
            self.matches = filtered_matches
            
            print(f"DEBUG MODE: Selected {len(self.image_list)} images with most matches")
            print(f"DEBUG MODE: Filtered to {len(self.matches)} image pairs")
        else:
            self.image_list = all_images
        
        print(f"Loaded data for {len(self.image_list)} images")
        print(f"Found {len(self.matches)} image pairs with matches")
        
        # Create camera and image indices
        for i, img_id in enumerate(self.image_list):
            self.camera_indices[img_id] = i
        
        # Initialize camera parameters using feature-based SfM
        try:
            self._initialize_cameras_from_features()
        except Exception as e:
            print(f"Feature-based initialization failed: {e}")
            if self.debug_mode:
                print("Falling back to GPS-based camera initialization...")
                self._initialize_cameras_from_gps()
            else:
                raise
    
    def _initialize_cameras_from_features(self):
        """Initialize cameras using Structure-from-Motion from feature matches"""
        print("Initializing cameras from feature matches (ignoring GPS)...")
        
        # Create metadata lookup for intrinsics only
        metadata_dict = {}
        for _, row in self.metadata.iterrows():
            filename_base = Path(row['filename']).stem
            metadata_dict[filename_base] = row.to_dict()
        
        # Find the image pair with most matches for initialization
        best_pair = None
        max_matches = 0
        
        for pair_key, match_data in self.matches.items():
            num_matches = match_data['num_matches_inliers']
            if num_matches > max_matches:
                max_matches = num_matches
                best_pair = (match_data['image1'], match_data['image2'])
        
        min_matches = 50 if self.debug_mode else 100
        if not best_pair or max_matches < min_matches:
            raise ValueError(f"No suitable image pair found for SfM initialization (need >{min_matches} matches, found {max_matches})")
        
        img1_id, img2_id = best_pair
        print(f"Starting SfM with best pair: {img1_id} - {img2_id} ({max_matches} matches)")
        
        # Initialize all cameras with intrinsics and identity poses
        for img_id in self.image_list:
            if img_id in metadata_dict:
                meta = metadata_dict[img_id]
                
                # Camera intrinsics
                focal_length = meta['focal_length_mm'] / meta['sensor_width_mm'] * meta['image_width']
                principal_point = np.array([meta['principal_point_x'], meta['principal_point_y']])
                
                # Set first camera as origin, others will be estimated
                if img_id == img1_id:
                    # First camera at origin
                    position = np.array([0.0, 0.0, 0.0])
                    rotation = np.array([0.0, 0.0, 0.0])
                elif img_id == img2_id:
                    # Second camera offset (will be refined)
                    position = np.array([1.0, 0.0, 0.0])  # 1 meter baseline
                    rotation = np.array([0.0, 0.0, 0.0])
                else:
                    # Other cameras initialized near origin
                    position = np.array([0.0, 0.0, 0.0])
                    rotation = np.array([0.0, 0.0, 0.0])
                
                self.cameras[img_id] = {
                    'focal_length': focal_length,
                    'principal_point': principal_point,
                    'position': position,
                    'rotation': rotation,
                    'image_width': meta['image_width'],
                    'image_height': meta['image_height']
                }
        
        print(f"Initialized {len(self.cameras)} cameras with feature-based SfM approach")
        
        # Validate camera initialization
        if self.debug_mode:
            self._validate_camera_initialization()
    
    def triangulate_initial_points(self):
        """Create initial 3D point cloud by triangulating feature matches"""
        print("Triangulating initial 3D points...")
        
        # Build feature tracks (correspondences across multiple images)
        tracks = self._build_feature_tracks()
        
        print(f"Built {len(tracks)} feature tracks")
        
        # Debug: analyze track lengths
        track_lengths = [len(track) for track in tracks.values()]
        if track_lengths:
            print(f"Track length stats: min={min(track_lengths)}, max={max(track_lengths)}, mean={np.mean(track_lengths):.1f}")
        
        # Triangulate each track
        triangulated_count = 0
        failed_count = 0
        point_id = 0
        
        for track_id, track in tracks.items():
            if len(track) < self.quality_params['min_track_length']:
                continue
            
            # Get camera pairs for triangulation
            point_3d = self._triangulate_track(track)
            
            if point_3d is not None:
                self.points_3d[point_id] = {
                    'position': point_3d,
                    'observations': track,
                    'reprojection_errors': []
                }
                
                # Store observations for bundle adjustment
                for img_id, keypoint_idx in track.items():
                    kp_data = self.keypoints[img_id][keypoint_idx]
                    # Handle both list and dict formats for keypoints
                    if isinstance(kp_data, dict):
                        image_point = np.array([kp_data['x'], kp_data['y']])
                    else:  # List format: [x, y, size, angle, response]
                        image_point = np.array([kp_data[0], kp_data[1]])
                    
                    observation = {
                        'point_id': point_id,
                        'camera_id': img_id,
                        'image_point': image_point,
                        'camera_index': self.camera_indices[img_id],
                        'point_index': point_id
                    }
                    self.observations.append(observation)
                
                self.point_indices[point_id] = len(self.point_indices)
                triangulated_count += 1
                point_id += 1
            else:
                failed_count += 1
        
        print(f"Successfully triangulated {triangulated_count} 3D points")
        print(f"Failed triangulation: {failed_count} tracks")
        print(f"Total observations: {len(self.observations)}")
        
        if self.debug_mode and triangulated_count == 0:
            print("\nDEBUG: Triangulation failed completely. Analyzing issues...")
            self._debug_triangulation_failure(tracks)
            
            # Try with more relaxed parameters
            print("\nTrying with relaxed triangulation parameters...")
            original_min_angle = self.quality_params['min_triangulation_angle']
            self.quality_params['min_triangulation_angle'] = 0.1  # Very relaxed
            
            # Try triangulating a few tracks with relaxed parameters
            relaxed_count = 0
            for track_id, track in list(tracks.items())[:100]:  # Try first 100 tracks
                if len(track) >= 2:
                    point_3d = self._triangulate_track(track)
                    if point_3d is not None:
                        relaxed_count += 1
            
            print(f"With relaxed parameters: {relaxed_count}/100 tracks triangulated successfully")
            
            # Restore original parameters
            self.quality_params['min_triangulation_angle'] = original_min_angle
            
            if relaxed_count > 0:
                print("RECOMMENDATION: Use more relaxed triangulation parameters")
            else:
                print("ISSUE: Even with relaxed parameters, triangulation fails")
                print("This indicates fundamental problems with camera initialization or feature matches")
        
        self.stats['initial_points'] = triangulated_count
        self.stats['initial_observations'] = len(self.observations)
        self.stats['initial_cameras'] = len(self.cameras)
    
    def _build_feature_tracks(self):
        """Build feature tracks from pairwise matches"""
        tracks = defaultdict(dict)  # track_id -> {image_id: keypoint_index}
        next_track_id = 0
        keypoint_to_track = {}  # (image_id, keypoint_idx) -> track_id
        
        for pair_key, match_data in self.matches.items():
            img1_id = match_data['image1']
            img2_id = match_data['image2']
            
            for match in match_data['matches']:
                kp1_idx = match['queryIdx']
                kp2_idx = match['trainIdx']
                
                key1 = (img1_id, kp1_idx)
                key2 = (img2_id, kp2_idx)
                
                track1_id = keypoint_to_track.get(key1)
                track2_id = keypoint_to_track.get(key2)
                
                if track1_id is None and track2_id is None:
                    # Create new track
                    track_id = next_track_id
                    next_track_id += 1
                    tracks[track_id][img1_id] = kp1_idx
                    tracks[track_id][img2_id] = kp2_idx
                    keypoint_to_track[key1] = track_id
                    keypoint_to_track[key2] = track_id
                    
                elif track1_id is not None and track2_id is None:
                    # Add to existing track
                    tracks[track1_id][img2_id] = kp2_idx
                    keypoint_to_track[key2] = track1_id
                    
                elif track1_id is None and track2_id is not None:
                    # Add to existing track
                    tracks[track2_id][img1_id] = kp1_idx
                    keypoint_to_track[key1] = track2_id
                    
                elif track1_id != track2_id:
                    # Merge tracks
                    # Move all keypoints from track2 to track1
                    for img_id, kp_idx in tracks[track2_id].items():
                        tracks[track1_id][img_id] = kp_idx
                        keypoint_to_track[(img_id, kp_idx)] = track1_id
                    
                    # Remove track2
                    del tracks[track2_id]
        
        return dict(tracks)
    
    def _debug_triangulation_failure(self, tracks):
        """Debug why triangulation is failing completely"""
        print("\n--- TRIANGULATION DEBUG ANALYSIS ---")
        
        # Sample a few tracks for detailed analysis
        sample_tracks = list(tracks.items())[:5]
        
        for track_id, track in sample_tracks:
            if len(track) < 2:
                continue
                
            print(f"\nAnalyzing track {track_id} with {len(track)} observations:")
            
            # Try all camera pairs in this track
            img_ids = list(track.keys())
            triangulation_attempts = 0
            successful_triangulations = 0
            
            for i in range(len(img_ids)):
                for j in range(i + 1, len(img_ids)):
                    img1_id = img_ids[i]
                    img2_id = img_ids[j]
                    
                    triangulation_attempts += 1
                    
                    # Get camera parameters
                    cam1 = self.cameras[img1_id]
                    cam2 = self.cameras[img2_id]
                    
                    # Get observation points
                    kp1_idx = track[img1_id]
                    kp2_idx = track[img2_id]
                    
                    kp1_data = self.keypoints[img1_id][kp1_idx]
                    kp2_data = self.keypoints[img2_id][kp2_idx]
                    
                    # Handle both list and dict formats for keypoints
                    if isinstance(kp1_data, dict):
                        point1 = np.array([kp1_data['x'], kp1_data['y']])
                        point2 = np.array([kp2_data['x'], kp2_data['y']])
                    else:  # List format: [x, y, size, angle, response]
                        point1 = np.array([kp1_data[0], kp1_data[1]])
                        point2 = np.array([kp2_data[0], kp2_data[1]])
                    
                    # Debug the triangulation step by step
                    print(f"  Pair {img1_id} - {img2_id}:")
                    print(f"    Points: {point1} - {point2}")
                    print(f"    Cam1 pos: {cam1['position']}")
                    print(f"    Cam2 pos: {cam2['position']}")
                    
                    # Check camera baseline
                    baseline = np.linalg.norm(cam1['position'] - cam2['position'])
                    print(f"    Baseline: {baseline:.3f}m")
                    
                    if baseline < 0.1:  # Very small baseline
                        print(f"    -> ISSUE: Baseline too small ({baseline:.3f}m)")
                        continue
                    
                    # Try triangulation
                    point_3d = self._triangulate_two_views(point1, point2, cam1, cam2)
                    
                    if point_3d is not None:
                        successful_triangulations += 1
                        print(f"    -> SUCCESS: 3D point at {point_3d}")
                        
                        # Calculate triangulation angle
                        ray1 = point_3d - cam1['position']
                        ray2 = point_3d - cam2['position']
                        
                        if np.linalg.norm(ray1) > 0 and np.linalg.norm(ray2) > 0:
                            cos_angle = np.dot(ray1, ray2) / (np.linalg.norm(ray1) * np.linalg.norm(ray2))
                            cos_angle = np.clip(cos_angle, -1, 1)
                            angle = np.degrees(np.arccos(cos_angle))
                            print(f"    -> Triangulation angle: {angle:.1f}°")
                            
                            if angle < self.quality_params['min_triangulation_angle']:
                                print(f"    -> REJECTED: Angle too small ({angle:.1f}° < {self.quality_params['min_triangulation_angle']}°)")
                    else:
                        print(f"    -> FAILED: Triangulation returned None")
            
            print(f"  Track summary: {successful_triangulations}/{triangulation_attempts} successful triangulations")
        
        # Check camera initialization issues
        print("\n--- CAMERA INITIALIZATION ANALYSIS ---")
        print(f"Number of cameras: {len(self.cameras)}")
        
        positions = np.array([cam['position'] for cam in self.cameras.values()])
        print(f"Camera position range:")
        print(f"  X: {np.min(positions[:, 0]):.3f} to {np.max(positions[:, 0]):.3f}")
        print(f"  Y: {np.min(positions[:, 1]):.3f} to {np.max(positions[:, 1]):.3f}")
        print(f"  Z: {np.min(positions[:, 2]):.3f} to {np.max(positions[:, 2]):.3f}")
        
        # Check if all cameras are at origin (bad initialization)
        if np.allclose(positions, 0, atol=1e-3):
            print("  -> ISSUE: All cameras at origin - bad initialization")
        
        # Check camera parameters
        focal_lengths = [cam['focal_length'] for cam in self.cameras.values()]
        print(f"Focal lengths: {np.min(focal_lengths):.1f} to {np.max(focal_lengths):.1f} pixels")
        
        print("\n--- RECOMMENDATIONS ---")
        if np.allclose(positions, 0, atol=1e-3):
            print("1. Camera initialization failed - all cameras at origin")
            print("   - Check that feature matches have good geometric distribution")
            print("   - Verify camera intrinsic parameters are reasonable")
        
        baseline_distances = []
        for i, cam1 in enumerate(self.cameras.values()):
            for j, cam2 in enumerate(list(self.cameras.values())[i+1:], i+1):
                baseline_distances.append(np.linalg.norm(cam1['position'] - cam2['position']))
        
        if baseline_distances and np.mean(baseline_distances) < 0.5:
            print("2. Camera baselines are very small")
            print("   - This makes triangulation numerically unstable")
            print("   - Consider using GPS positions for initial camera placement")
        
        print("3. Try relaxing quality parameters:")
        print(f"   - min_triangulation_angle: {self.quality_params['min_triangulation_angle']}° -> 0.5°")
        print(f"   - min_track_length: {self.quality_params['min_track_length']} -> 2")
    
    def _initialize_cameras_from_gps(self):
        """Initialize cameras using GPS positions as fallback"""
        print("Initializing cameras from GPS positions...")
        
        # Create metadata lookup
        metadata_dict = {}
        for _, row in self.metadata.iterrows():
            filename_base = Path(row['filename']).stem
            metadata_dict[filename_base] = row.to_dict()
        
        # Initialize cameras with GPS positions
        for img_id in self.image_list:
            if img_id in metadata_dict:
                meta = metadata_dict[img_id]
                
                # Camera intrinsics
                focal_length = meta['focal_length_mm'] / meta['sensor_width_mm'] * meta['image_width']
                principal_point = np.array([meta['principal_point_x'], meta['principal_point_y']])
                
                # Use GPS position (convert to local coordinate system)
                # For simplicity, use UTM coordinates if available, otherwise use lat/lon
                if 'utm_x' in meta and 'utm_y' in meta:
                    # Use UTM coordinates
                    position = np.array([meta['utm_x'], meta['utm_y'], meta['altitude']])
                else:
                    # Convert lat/lon to approximate local coordinates
                    # This is a simple approximation - for production use proper coordinate transformation
                    lat_ref = self.metadata['latitude'].iloc[0]
                    lon_ref = self.metadata['longitude'].iloc[0]
                    
                    # Approximate conversion (111km per degree)
                    x = (meta['longitude'] - lon_ref) * 111000 * np.cos(np.radians(lat_ref))
                    y = (meta['latitude'] - lat_ref) * 111000
                    z = meta['altitude']
                    position = np.array([x, y, z])
                
                # Camera orientation - assume nadir (looking down)
                # For drone imagery, this is typically close to correct
                rotation = np.array([np.pi, 0.0, 0.0])  # 180° rotation around X (nadir)
                
                self.cameras[img_id] = {
                    'focal_length': focal_length,
                    'principal_point': principal_point,
                    'position': position,
                    'rotation': rotation,
                    'image_width': meta['image_width'],
                    'image_height': meta['image_height']
                }
        
        print(f"Initialized {len(self.cameras)} cameras with GPS-based positioning")
    
    def _validate_camera_initialization(self):
        """Validate camera initialization and report issues"""
        print("\n--- CAMERA INITIALIZATION VALIDATION ---")
        
        positions = np.array([cam['position'] for cam in self.cameras.values()])
        rotations = np.array([cam['rotation'] for cam in self.cameras.values()])
        focal_lengths = np.array([cam['focal_length'] for cam in self.cameras.values()])
        
        print(f"Camera positions:")
        print(f"  X range: {np.min(positions[:, 0]):.3f} to {np.max(positions[:, 0]):.3f}")
        print(f"  Y range: {np.min(positions[:, 1]):.3f} to {np.max(positions[:, 1]):.3f}")
        print(f"  Z range: {np.min(positions[:, 2]):.3f} to {np.max(positions[:, 2]):.3f}")
        
        # Check for degenerate cases
        position_std = np.std(positions, axis=0)
        print(f"Position standard deviation: X={position_std[0]:.3f}, Y={position_std[1]:.3f}, Z={position_std[2]:.3f}")
        
        if np.all(position_std < 0.1):
            print("  -> WARNING: All cameras very close together (std < 0.1m)")
            print("     This will cause triangulation issues")
            print("     Consider using GPS-based initialization")
        
        if np.allclose(positions, 0, atol=1e-3):
            print("  -> ERROR: All cameras at origin - initialization failed")
            print("     Switching to GPS-based initialization...")
            return False  # Signal that reinitialization is needed
        
        print(f"Focal lengths: {np.min(focal_lengths):.1f} to {np.max(focal_lengths):.1f} pixels")
        
        if np.any(focal_lengths < 100) or np.any(focal_lengths > 10000):
            print("  -> WARNING: Unusual focal lengths detected")
        
        # Test a sample projection
        print("\nTesting sample projections...")
        # Use a point at average camera position for testing
        avg_pos = np.mean(positions, axis=0)
        test_point = avg_pos + np.array([0, 0, -50])  # Point 50m below average camera
        projection_failures = 0
        
        for i, (img_id, camera) in enumerate(list(self.cameras.items())[:5]):
            projected = self._project_point(test_point, camera)
            if projected is None:
                projection_failures += 1
                print(f"  Camera {i}: PROJECTION FAILED")
            else:
                print(f"  Camera {i}: projects to [{projected[0]:.1f}, {projected[1]:.1f}]")
        
        if projection_failures > 0:
            print(f"  -> WARNING: {projection_failures}/5 test projections failed")
            print("     This indicates issues with camera parameters or projection logic")
        
        return True  # Initialization is valid
    
    def _debug_projection_failures(self):
        """Debug why all projections are failing"""
        print("\n--- PROJECTION FAILURE ANALYSIS ---")
        
        if not self.points_3d or not self.observations:
            print("No 3D points or observations to analyze")
            return
        
        # Test projections for first few observations
        print("Testing projections for first 5 observations:")
        
        for i, obs in enumerate(list(self.observations)[:5]):
            point_3d = self.points_3d[obs['point_id']]['position']
            camera = self.cameras[obs['camera_id']]
            
            print(f"\nObservation {i}:")
            print(f"  3D point: {point_3d}")
            print(f"  Camera pos: {camera['position']}")
            print(f"  Camera rot: {camera['rotation']}")
            print(f"  Expected 2D: {obs['image_point']}")
            
            # Step through projection
            try:
                # Transform to camera coordinates
                R, _ = cv2.Rodrigues(camera['rotation'])
                point_cam = R @ (point_3d - camera['position'])
                print(f"  Camera coords: {point_cam}")
                
                if point_cam[2] <= 1e-6:
                    print(f"  -> ISSUE: Point behind camera (z={point_cam[2]:.6f})")
                    continue
                
                # Project to image plane
                x_proj = point_cam[0] / point_cam[2]
                y_proj = point_cam[1] / point_cam[2]
                print(f"  Normalized coords: [{x_proj:.3f}, {y_proj:.3f}]")
                
                if abs(x_proj) > 10 or abs(y_proj) > 10:
                    print(f"  -> ISSUE: Very large projection ({x_proj:.1f}, {y_proj:.1f})")
                    continue
                
                # Apply intrinsics
                u = camera['focal_length'] * x_proj + camera['principal_point'][0]
                v = camera['focal_length'] * y_proj + camera['principal_point'][1]
                projected = np.array([u, v])
                
                print(f"  Projected 2D: {projected}")
                
                # Check bounds
                if (u < -camera['image_width'] or u > 2*camera['image_width'] or
                    v < -camera['image_height'] or v > 2*camera['image_height']):
                    print(f"  -> ISSUE: Projection outside reasonable bounds")
                    print(f"    Image size: {camera['image_width']}x{camera['image_height']}")
                    continue
                
                error = np.linalg.norm(projected - obs['image_point'])
                print(f"  Reprojection error: {error:.3f} pixels")
                
                if error > 1000:
                    print(f"  -> ISSUE: Very large reprojection error")
                
            except Exception as e:
                print(f"  -> ERROR: {e}")
    
    def _triangulate_track(self, track):
        """Triangulate a 3D point from multiple observations"""
        if len(track) < 2:
            return None
        
        # Select best camera pair for triangulation (widest baseline)
        best_point = None
        best_angle = 0
        
        img_ids = list(track.keys())
        
        for i in range(len(img_ids)):
            for j in range(i + 1, len(img_ids)):
                img1_id = img_ids[i]
                img2_id = img_ids[j]
                
                # Get camera parameters
                cam1 = self.cameras[img1_id]
                cam2 = self.cameras[img2_id]
                
                # Get observation points
                kp1_idx = track[img1_id]
                kp2_idx = track[img2_id]
                
                kp1_data = self.keypoints[img1_id][kp1_idx]
                kp2_data = self.keypoints[img2_id][kp2_idx]
                
                # Handle both list and dict formats for keypoints
                if isinstance(kp1_data, dict):
                    point1 = np.array([kp1_data['x'], kp1_data['y']])
                    point2 = np.array([kp2_data['x'], kp2_data['y']])
                else:  # List format: [x, y, size, angle, response]
                    point1 = np.array([kp1_data[0], kp1_data[1]])
                    point2 = np.array([kp2_data[0], kp2_data[1]])
                
                # Triangulate using this pair
                point_3d = self._triangulate_two_views(
                    point1, point2, cam1, cam2
                )
                
                if point_3d is not None:
                    # Calculate triangulation angle
                    ray1 = point_3d - cam1['position']
                    ray2 = point_3d - cam2['position']
                    
                    if np.linalg.norm(ray1) > 0 and np.linalg.norm(ray2) > 0:
                        cos_angle = np.dot(ray1, ray2) / (np.linalg.norm(ray1) * np.linalg.norm(ray2))
                        cos_angle = np.clip(cos_angle, -1, 1)
                        angle = np.degrees(np.arccos(cos_angle))
                        
                        if angle > best_angle and angle > self.quality_params['min_triangulation_angle']:
                            best_angle = angle
                            best_point = point_3d
        
        return best_point
    
    def _triangulate_two_views(self, point1, point2, cam1, cam2):
        """Triangulate 3D point from two camera views using DLT"""
        try:
            # Validate input points
            if not (np.all(np.isfinite(point1)) and np.all(np.isfinite(point2))):
                return None
            
            # Build projection matrices
            P1 = self._build_projection_matrix(cam1)
            P2 = self._build_projection_matrix(cam2)
            
            # Validate projection matrices
            if not (np.all(np.isfinite(P1)) and np.all(np.isfinite(P2))):
                return None
            
            # Build system of equations Ax = 0
            A = np.zeros((4, 4))
            
            A[0] = point1[0] * P1[2] - P1[0]
            A[1] = point1[1] * P1[2] - P1[1]
            A[2] = point2[0] * P2[2] - P2[0]
            A[3] = point2[1] * P2[2] - P2[1]
            
            # Check for degenerate matrix
            if not np.all(np.isfinite(A)):
                return None
            
            # Solve using SVD
            try:
                _, s, Vt = np.linalg.svd(A)
                # Check for numerical rank deficiency - be more lenient in debug mode
                rank_threshold = 1e-4 if self.debug_mode else 1e-6
                if len(s) > 0 and s[-1] / s[0] > rank_threshold:  # Matrix is not well-conditioned
                    return None
                    
                X = Vt[-1]
            except np.linalg.LinAlgError:
                return None
            
            # Convert from homogeneous coordinates
            if abs(X[3]) < 1e-10:
                return None
            
            point_3d = X[:3] / X[3]
            
            # Enhanced validity checks
            if not np.all(np.isfinite(point_3d)):
                return None
            
            # Check reasonable distance bounds (for drone imagery) - more lenient in debug mode
            distance_from_origin = np.linalg.norm(point_3d)
            max_distance = 50000 if self.debug_mode else 10000  # 50km for debug, 10km normally
            if distance_from_origin > max_distance:
                return None
            
            # Check if point is in front of both cameras
            try:
                cam1_depth = np.dot(point_3d - cam1['position'], self._get_camera_direction(cam1))
                cam2_depth = np.dot(point_3d - cam2['position'], self._get_camera_direction(cam2))
                
                if cam1_depth > 0 and cam2_depth > 0:
                    return point_3d
            except Exception:
                return None
            
            return None
            
        except Exception as e:
            if self.debug_mode:
                print(f"Triangulation error: {e}")
            return None
    
    def _build_projection_matrix(self, camera):
        """Build 3x4 projection matrix from camera parameters"""
        # Intrinsic matrix
        K = np.array([
            [camera['focal_length'], 0, camera['principal_point'][0]],
            [0, camera['focal_length'], camera['principal_point'][1]],
            [0, 0, 1]
        ])
        
        # Rotation matrix from Rodrigues vector
        R, _ = cv2.Rodrigues(camera['rotation'])
        
        # Translation vector
        t = -R @ camera['position']
        
        # Extrinsic matrix [R|t]
        Rt = np.hstack([R, t.reshape(3, 1)])
        
        # Projection matrix P = K[R|t]
        P = K @ Rt
        
        return P
    
    def _get_camera_direction(self, camera):
        """Get camera viewing direction vector"""
        R, _ = cv2.Rodrigues(camera['rotation'])
        # Camera looks in negative Z direction
        direction = R @ np.array([0, 0, -1])
        return direction
    
    def calculate_reprojection_errors(self):
        """Calculate reprojection errors for all observations"""
        errors = []
        
        for obs in self.observations:
            point_3d = self.points_3d[obs['point_id']]['position']
            camera = self.cameras[obs['camera_id']]
            
            # Project 3D point to image
            projected_point = self._project_point(point_3d, camera)
            
            if projected_point is not None:
                error = np.linalg.norm(projected_point - obs['image_point'])
                errors.append(error)
                
                # Store error in point data
                self.points_3d[obs['point_id']]['reprojection_errors'].append(error)
            else:
                errors.append(float('inf'))
        
        return np.array(errors)
    
    def _project_point(self, point_3d, camera):
        """Project 3D point to image coordinates"""
        try:
            # Validate inputs
            if not np.all(np.isfinite(point_3d)):
                return None
            if not np.all(np.isfinite(camera['position'])):
                return None
            if not np.all(np.isfinite(camera['rotation'])):
                return None
            
            # Transform to camera coordinates
            R, _ = cv2.Rodrigues(camera['rotation'])
            if not np.all(np.isfinite(R)):
                return None
                
            point_cam = R @ (point_3d - camera['position'])
            
            # Check if point is in front of camera
            if point_cam[2] <= 1e-6:  # Small epsilon to avoid division by zero
                return None
            
            # Project to image plane
            x_proj = point_cam[0] / point_cam[2]
            y_proj = point_cam[1] / point_cam[2]
            
            # Check for reasonable projection bounds
            if abs(x_proj) > 10 or abs(y_proj) > 10:  # Very large projections indicate issues
                return None
            
            # Apply intrinsic parameters
            u = camera['focal_length'] * x_proj + camera['principal_point'][0]
            v = camera['focal_length'] * y_proj + camera['principal_point'][1]
            
            projected = np.array([u, v])
            
            # Final validation
            if not np.all(np.isfinite(projected)):
                return None
            
            # Check if projection is within reasonable image bounds
            if (u < -camera['image_width'] or u > 2*camera['image_width'] or
                v < -camera['image_height'] or v > 2*camera['image_height']):
                return None
            
            return projected
            
        except Exception as e:
            if self.debug_mode:
                print(f"Projection error: {e}")
            return None
    
    def filter_outliers(self):
        """Remove outlier observations and points based on reprojection errors"""
        print("Filtering outliers...")
        
        # Calculate initial reprojection errors
        errors = self.calculate_reprojection_errors()
        valid_errors = errors[np.isfinite(errors)]
        
        if len(valid_errors) > 0:
            self.stats['initial_reprojection_error'] = np.mean(valid_errors)
            print(f"Reprojection error stats: mean={np.mean(valid_errors):.2f}, "
                  f"median={np.median(valid_errors):.2f}, "
                  f"max={np.max(valid_errors):.2f}, "
                  f"95th percentile={np.percentile(valid_errors, 95):.2f}")
        else:
            print("Warning: No valid reprojection errors calculated")
            self.stats['initial_reprojection_error'] = float('inf')
        
        # Find outliers
        max_error = self.quality_params['max_reprojection_error']
        valid_observations = []
        
        for i, obs in enumerate(self.observations):
            if errors[i] < max_error:
                valid_observations.append(obs)
        
        outliers_removed = len(self.observations) - len(valid_observations)
        self.observations = valid_observations
        
        # Remove points with too few observations
        points_to_remove = []
        for point_id, point_data in self.points_3d.items():
            valid_obs_count = sum(1 for obs in self.observations if obs['point_id'] == point_id)
            if valid_obs_count < self.quality_params['min_track_length']:
                points_to_remove.append(point_id)
        
        for point_id in points_to_remove:
            del self.points_3d[point_id]
        
        # Remove observations for deleted points
        self.observations = [obs for obs in self.observations 
                           if obs['point_id'] not in points_to_remove]
        
        print(f"Removed {outliers_removed} outlier observations")
        print(f"Removed {len(points_to_remove)} points with insufficient observations")
        print(f"Remaining: {len(self.points_3d)} points, {len(self.observations)} observations")
    
    def optimize_bundle_adjustment(self):
        """Perform non-linear bundle adjustment optimization"""
        print("Starting bundle adjustment optimization...")
        
        if not SCIPY_AVAILABLE:
            raise ImportError("SciPy is required for bundle adjustment optimization")
        
        # Prepare parameter vector
        x0 = self._pack_parameters()
        
        # Validate initial parameters
        if not np.all(np.isfinite(x0)):
            print("ERROR: Initial parameters contain NaN/Inf values")
            nan_count = np.sum(np.isnan(x0))
            inf_count = np.sum(np.isinf(x0))
            print(f"Found {nan_count} NaN and {inf_count} Inf values in {len(x0)} parameters")
            raise ValueError("Invalid initial parameters for optimization")
        
        print(f"Optimizing {len(x0)} parameters...")
        
        # Test residual function with initial parameters
        try:
            initial_residuals = self._residual_function(x0)
            if not np.all(np.isfinite(initial_residuals)):
                print("ERROR: Initial residuals contain NaN/Inf values")
                nan_count = np.sum(np.isnan(initial_residuals))
                inf_count = np.sum(np.isinf(initial_residuals))
                print(f"Found {nan_count} NaN and {inf_count} Inf values in {len(initial_residuals)} residuals")
                raise ValueError("Invalid initial residuals")
            print(f"Initial residual norm: {np.linalg.norm(initial_residuals):.3f}")
        except Exception as e:
            print(f"ERROR: Failed to compute initial residuals: {e}")
            raise
        
        # Define optimization bounds
        bounds = self._get_parameter_bounds()
        
        # Use more conservative optimization settings for debugging
        max_iterations = self.ba_params['max_iterations']
        if self.debug_mode:
            max_iterations = min(50, max_iterations)  # Limit iterations in debug mode
        
        # Run optimization
        try:
            result = least_squares(
                fun=self._residual_function,
                x0=x0,
                bounds=bounds,
                method='trf',  # Trust Region Reflective
                max_nfev=max_iterations * len(x0),
                ftol=self.ba_params['convergence_threshold'],
                verbose=2 if self.ba_params['verbose'] else 0
            )
        except Exception as e:
            print(f"ERROR: Optimization failed with exception: {e}")
            raise
        
        # Validate optimization result
        if not np.all(np.isfinite(result.x)):
            print("ERROR: Optimization result contains NaN/Inf values")
            nan_count = np.sum(np.isnan(result.x))
            inf_count = np.sum(np.isinf(result.x))
            print(f"Found {nan_count} NaN and {inf_count} Inf values in optimized parameters")
            raise ValueError("Invalid optimization result")
        
        # Unpack optimized parameters
        self._unpack_parameters(result.x)
        
        # Update statistics
        self.stats['optimization_iterations'] = result.nfev
        self.stats['convergence_achieved'] = result.success
        
        # Calculate final reprojection errors
        final_errors = self.calculate_reprojection_errors()
        valid_final_errors = final_errors[np.isfinite(final_errors)]
        
        if len(valid_final_errors) > 0:
            self.stats['final_reprojection_error'] = np.mean(valid_final_errors)
        else:
            print("WARNING: No valid final reprojection errors")
            self.stats['final_reprojection_error'] = float('nan')
        
        print(f"Optimization {'converged' if result.success else 'failed'}")
        print(f"Optimization message: {result.message}")
        print(f"Final cost: {result.cost:.6f}")
        print(f"Final mean reprojection error: {self.stats['final_reprojection_error']:.3f} pixels")
        
        return result
    
    def _pack_parameters(self):
        """Pack camera and point parameters into optimization vector"""
        params = []
        
        # Camera parameters
        for img_id in self.image_list:
            if not (self.ba_params['fix_first_camera'] and img_id == self.image_list[0]):
                camera = self.cameras[img_id]
                
                # Rotation (3 parameters)
                params.extend(camera['rotation'])
                
                # Translation (3 parameters)
                params.extend(camera['position'])
                
                # Optionally optimize intrinsics
                if self.ba_params['optimize_intrinsics']:
                    params.append(camera['focal_length'])
                    params.extend(camera['principal_point'])
        
        # 3D point coordinates
        for point_id in sorted(self.points_3d.keys()):
            params.extend(self.points_3d[point_id]['position'])
        
        return np.array(params)
    
    def _unpack_parameters(self, params):
        """Unpack optimization vector back to camera and point parameters"""
        idx = 0
        
        # Camera parameters
        for img_id in self.image_list:
            if not (self.ba_params['fix_first_camera'] and img_id == self.image_list[0]):
                # Rotation
                self.cameras[img_id]['rotation'] = params[idx:idx+3].copy()
                idx += 3
                
                # Translation
                self.cameras[img_id]['position'] = params[idx:idx+3].copy()
                idx += 3
                
                # Intrinsics
                if self.ba_params['optimize_intrinsics']:
                    self.cameras[img_id]['focal_length'] = params[idx]
                    idx += 1
                    self.cameras[img_id]['principal_point'] = params[idx:idx+2].copy()
                    idx += 2
        
        # 3D points
        for point_id in sorted(self.points_3d.keys()):
            self.points_3d[point_id]['position'] = params[idx:idx+3].copy()
            idx += 3
    
    def _get_parameter_bounds(self):
        """Get optimization bounds for parameters"""
        lower_bounds = []
        upper_bounds = []
        
        # Camera parameter bounds
        for img_id in self.image_list:
            if not (self.ba_params['fix_first_camera'] and img_id == self.image_list[0]):
                # Rotation bounds (radians)
                lower_bounds.extend([-np.pi, -np.pi, -np.pi])
                upper_bounds.extend([np.pi, np.pi, np.pi])
                
                # Translation bounds (very loose)
                lower_bounds.extend([-1e6, -1e6, -1e3])
                upper_bounds.extend([1e6, 1e6, 1e6])
                
                # Intrinsic bounds
                if self.ba_params['optimize_intrinsics']:
                    # Focal length bounds
                    lower_bounds.append(100.0)
                    upper_bounds.append(10000.0)
                    
                    # Principal point bounds
                    lower_bounds.extend([0.0, 0.0])
                    upper_bounds.extend([4000.0, 3000.0])
        
        # 3D point bounds (very loose)
        num_points = len(self.points_3d)
        lower_bounds.extend([-1e6] * (num_points * 3))
        upper_bounds.extend([1e6] * (num_points * 3))
        
        return (np.array(lower_bounds), np.array(upper_bounds))
    
    def _residual_function(self, params):
        """Compute residuals for optimization"""
        # Unpack parameters temporarily
        cameras_backup = {}
        points_backup = {}
        
        # Backup current state
        for img_id in self.cameras:
            cameras_backup[img_id] = {
                'rotation': self.cameras[img_id]['rotation'].copy(),
                'position': self.cameras[img_id]['position'].copy(),
                'focal_length': self.cameras[img_id]['focal_length'],
                'principal_point': self.cameras[img_id]['principal_point'].copy()
            }
        
        for point_id in self.points_3d:
            points_backup[point_id] = self.points_3d[point_id]['position'].copy()
        
        # Update with current parameters
        self._unpack_parameters(params)
        
        # Calculate residuals
        residuals = []
        
        for obs in self.observations:
            point_3d = self.points_3d[obs['point_id']]['position']
            camera = self.cameras[obs['camera_id']]
            
            # Project point
            projected = self._project_point(point_3d, camera)
            
            if projected is not None:
                # Reprojection residual
                residual = projected - obs['image_point']
                
                # Apply robust kernel if specified
                if self.ba_params['robust_kernel'] == 'huber':
                    residual = self._apply_huber_kernel(residual, self.ba_params['robust_threshold'])
                elif self.ba_params['robust_kernel'] == 'cauchy':
                    residual = self._apply_cauchy_kernel(residual, self.ba_params['robust_threshold'])
                
                residuals.extend(residual)
            else:
                # Large residual for invalid projections
                residuals.extend([1000.0, 1000.0])
        
        # Restore state
        for img_id in cameras_backup:
            for key, value in cameras_backup[img_id].items():
                self.cameras[img_id][key] = value
        
        for point_id in points_backup:
            self.points_3d[point_id]['position'] = points_backup[point_id]
        
        return np.array(residuals)
    
    def _apply_huber_kernel(self, residual, threshold):
        """Apply Huber robust kernel to residual"""
        norm_residual = np.linalg.norm(residual)
        if norm_residual <= threshold:
            return residual
        else:
            return threshold * residual / norm_residual
    
    def _apply_cauchy_kernel(self, residual, threshold):
        """Apply Cauchy robust kernel to residual"""
        norm_residual = np.linalg.norm(residual)
        scale = threshold * np.sqrt(2 * np.log(1 + (norm_residual / threshold)**2))
        return scale * residual / norm_residual if norm_residual > 0 else residual
    
    def run_complete_pipeline(self):
        """Run the complete bundle adjustment pipeline"""
        print("="*60)
        if self.debug_mode:
            print(f"BUNDLE ADJUSTMENT PIPELINE (DEBUG MODE - {self.max_debug_images} images)")
        else:
            print("BUNDLE ADJUSTMENT PIPELINE")
        print("="*60)
        
        # Load input data
        self.load_input_data()
        
        # Triangulate initial 3D points
        self.triangulate_initial_points()
        
        if not self.points_3d:
            raise ValueError("No 3D points triangulated! Check feature matches.")
        
        # Calculate initial reprojection errors for validation
        initial_errors = self.calculate_reprojection_errors()
        valid_initial_errors = initial_errors[np.isfinite(initial_errors)]
        
        if len(valid_initial_errors) > 0:
            self.stats['initial_reprojection_error'] = np.mean(valid_initial_errors)
            print(f"Initial reprojection error: {self.stats['initial_reprojection_error']:.3f} pixels")
            
            # Check for numerical issues
            if np.any(np.isnan(initial_errors)) or np.any(np.isinf(initial_errors)):
                print("WARNING: Found NaN/Inf values in initial reprojection errors")
                print("This indicates numerical instability in triangulation or projection")
        else:
            print("ERROR: No valid initial reprojection errors - all projections failed")
            self.stats['initial_reprojection_error'] = float('inf')
            
            if self.debug_mode:
                print("\nDEBUG: Analyzing projection failures...")
                self._debug_projection_failures()
                
                # Try GPS-based initialization if feature-based failed
                if len(self.points_3d) > 0:
                    print("\nTrying GPS-based camera initialization...")
                    self._initialize_cameras_from_gps()
                    
                    # Recalculate reprojection errors
                    print("Recalculating reprojection errors with GPS cameras...")
                    gps_errors = self.calculate_reprojection_errors()
                    valid_gps_errors = gps_errors[np.isfinite(gps_errors)]
                    
                    if len(valid_gps_errors) > 0:
                        print(f"GPS-based reprojection error: {np.mean(valid_gps_errors):.3f} pixels")
                        self.stats['initial_reprojection_error'] = np.mean(valid_gps_errors)
                    else:
                        print("GPS-based initialization also failed")
            
        # Apply basic outlier filtering in debug mode
        if self.debug_mode:
            print("DEBUG MODE: Applying basic outlier filtering...")
            self.filter_outliers()
        else:
            print("Skipping outlier filtering to allow pose correction...")
        
        # Run optimization
        optimization_result = self.optimize_bundle_adjustment()
        
        # Update final statistics
        self.stats['final_cameras'] = len(self.cameras)
        self.stats['final_points'] = len(self.points_3d)
        self.stats['final_observations'] = len(self.observations)
        
        # Save results
        self._save_results(optimization_result)
        
        print(f"\n" + "="*60)
        print("BUNDLE ADJUSTMENT COMPLETE")
        print("="*60)
        
        return self.stats
    
    def _save_results(self, optimization_result):
        """Save bundle adjustment results"""
        print("Saving results...")
        
        # Save camera parameters
        cameras_file = self.output_dir / "optimized_cameras.json"
        cameras_data = {}
        
        for img_id, camera in self.cameras.items():
            cameras_data[img_id] = {
                'focal_length': float(camera['focal_length']),
                'principal_point': camera['principal_point'].tolist(),
                'position': camera['position'].tolist(),
                'rotation': camera['rotation'].tolist(),
                'image_width': int(camera['image_width']),
                'image_height': int(camera['image_height'])
            }
        
        with open(cameras_file, 'w') as f:
            json.dump(cameras_data, f, indent=2)
        
        # Save 3D points
        points_file = self.output_dir / "reconstructed_points.json"
        points_data = {}
        
        for point_id, point in self.points_3d.items():
            points_data[str(point_id)] = {
                'position': point['position'].tolist(),
                'observations': dict(point['observations']),
                'num_observations': len(point['observations']),
                'reprojection_errors': point['reprojection_errors']
            }
        
        with open(points_file, 'w') as f:
            json.dump(points_data, f, indent=2)
        
        # Save optimization statistics
        stats_file = self.output_dir / "bundle_adjustment_stats.json"
        stats_data = {
            **self.stats,
            'parameters': self.ba_params,
            'quality_thresholds': self.quality_params,
            'optimization_success': optimization_result.success,
            'optimization_message': optimization_result.message,
            'final_cost': float(optimization_result.cost),
            'processing_timestamp': datetime.now().isoformat()
        }
        
        with open(stats_file, 'w') as f:
            json.dump(stats_data, f, indent=2)
        
        # Save detailed observations
        observations_file = self.output_dir / "observations.json"
        observations_data = []
        
        for obs in self.observations:
            observations_data.append({
                'point_id': int(obs['point_id']),
                'camera_id': obs['camera_id'],
                'image_point': obs['image_point'].tolist(),
                'camera_index': int(obs['camera_index']),
                'point_index': int(obs['point_index'])
            })
        
        with open(observations_file, 'w') as f:
            json.dump(observations_data, f, indent=2)
        
        print(f"Results saved to {self.output_dir}")
        
        # Generate visualization plots
        self._create_visualization_plots()
    
    def _create_visualization_plots(self):
        """Create visualization plots of the reconstruction results"""
        try:
            # Plot 1: 3D point cloud and camera positions
            fig = plt.figure(figsize=(15, 10))
            
            # 3D point cloud
            ax1 = fig.add_subplot(221, projection='3d')
            
            if self.points_3d:
                points = np.array([point['position'] for point in self.points_3d.values()])
                ax1.scatter(points[:, 0], points[:, 1], points[:, 2], 
                           c=points[:, 2], cmap='viridis', s=1, alpha=0.6)
                ax1.set_xlabel('X (m)')
                ax1.set_ylabel('Y (m)')
                ax1.set_zlabel('Z (m)')
                ax1.set_title(f'3D Point Cloud ({len(points)} points)')
            
            # Camera positions
            camera_positions = np.array([cam['position'] for cam in self.cameras.values()])
            ax1.scatter(camera_positions[:, 0], camera_positions[:, 1], camera_positions[:, 2], 
                       c='red', s=50, marker='^', label='Cameras')
            ax1.legend()
            
            # Plot 2: Reprojection error histogram
            ax2 = fig.add_subplot(222)
            
            all_errors = []
            for point in self.points_3d.values():
                all_errors.extend(point['reprojection_errors'])
            
            if all_errors:
                ax2.hist(all_errors, bins=50, alpha=0.7, edgecolor='black')
                ax2.axvline(np.mean(all_errors), color='red', linestyle='--', 
                           label=f'Mean: {np.mean(all_errors):.2f} px')
                ax2.set_xlabel('Reprojection Error (pixels)')
                ax2.set_ylabel('Frequency')
                ax2.set_title('Reprojection Error Distribution')
                ax2.legend()
                ax2.grid(True, alpha=0.3)
            
            # Plot 3: Camera trajectory (top view)
            ax3 = fig.add_subplot(223)
            
            # Sort cameras by image name for trajectory
            sorted_cameras = sorted(self.cameras.items())
            trajectory = np.array([cam[1]['position'] for cam in sorted_cameras])
            
            ax3.plot(trajectory[:, 0], trajectory[:, 1], 'b-', alpha=0.7, linewidth=1)
            ax3.scatter(trajectory[:, 0], trajectory[:, 1], c='red', s=20, alpha=0.8)
            ax3.set_xlabel('X (m)')
            ax3.set_ylabel('Y (m)')
            ax3.set_title('Camera Trajectory (Top View)')
            ax3.axis('equal')
            ax3.grid(True, alpha=0.3)
            
            # Plot 4: Optimization convergence (if available)
            ax4 = fig.add_subplot(224)
            
            # Create summary statistics table
            ax4.axis('off')
            
            summary_data = [
                ['Cameras', f"{self.stats['final_cameras']}"],
                ['3D Points', f"{self.stats['final_points']}"],
                ['Observations', f"{self.stats['final_observations']}"],
                ['Initial RMSE', f"{self.stats['initial_reprojection_error']:.3f} px"],
                ['Final RMSE', f"{self.stats['final_reprojection_error']:.3f} px"],
                ['Iterations', f"{self.stats['optimization_iterations']}"],
                ['Converged', f"{'Yes' if self.stats['convergence_achieved'] else 'No'}"]
            ]
            
            table = ax4.table(cellText=summary_data, 
                             colLabels=['Metric', 'Value'],
                             cellLoc='left', loc='center',
                             bbox=[0, 0, 1, 1])
            table.auto_set_font_size(False)
            table.set_fontsize(12)
            table.scale(1, 2)
            ax4.set_title('Bundle Adjustment Summary', pad=20)
            
            plt.tight_layout()
            plt.savefig(self.output_dir / 'bundle_adjustment_results.png', 
                       dpi=300, bbox_inches='tight')
            plt.close()
            
            # Plot 5: Individual camera accuracy analysis
            self._plot_camera_accuracy()
            
            print("Visualization plots saved")
            
        except Exception as e:
            print(f"Error creating visualization plots: {e}")
    
    def _plot_camera_accuracy(self):
        """Plot per-camera accuracy statistics"""
        try:
            fig, axes = plt.subplots(2, 2, figsize=(15, 10))
            fig.suptitle('Per-Camera Accuracy Analysis', fontsize=14, fontweight='bold')
            
            # Calculate per-camera statistics
            camera_stats = defaultdict(list)
            
            for obs in self.observations:
                camera_id = obs['camera_id']
                point_id = obs['point_id']
                
                if point_id in self.points_3d and self.points_3d[point_id]['reprojection_errors']:
                    # Find the error for this specific observation
                    point_3d = self.points_3d[point_id]['position']
                    camera = self.cameras[camera_id]
                    projected = self._project_point(point_3d, camera)
                    
                    if projected is not None:
                        error = np.linalg.norm(projected - obs['image_point'])
                        camera_stats[camera_id].append(error)
            
            # Plot 1: Mean reprojection error per camera
            ax1 = axes[0, 0]
            camera_ids = sorted(camera_stats.keys())
            mean_errors = [np.mean(camera_stats[cid]) for cid in camera_ids]
            
            ax1.bar(range(len(camera_ids)), mean_errors, alpha=0.7)
            ax1.set_xlabel('Camera Index')
            ax1.set_ylabel('Mean Reprojection Error (px)')
            ax1.set_title('Mean Error per Camera')
            ax1.grid(True, alpha=0.3)
            
            # Plot 2: Number of observations per camera
            ax2 = axes[0, 1]
            obs_counts = [len(camera_stats[cid]) for cid in camera_ids]
            
            ax2.bar(range(len(camera_ids)), obs_counts, alpha=0.7, color='orange')
            ax2.set_xlabel('Camera Index')
            ax2.set_ylabel('Number of Observations')
            ax2.set_title('Observations per Camera')
            ax2.grid(True, alpha=0.3)
            
            # Plot 3: Camera altitude consistency
            ax3 = axes[1, 0]
            altitudes = [self.cameras[cid]['position'][2] for cid in camera_ids]
            
            ax3.plot(range(len(camera_ids)), altitudes, 'o-', alpha=0.7)
            ax3.set_xlabel('Camera Index')
            ax3.set_ylabel('Altitude (m)')
            ax3.set_title('Camera Altitude Profile')
            ax3.grid(True, alpha=0.3)
            
            # Plot 4: Error distribution comparison
            ax4 = axes[1, 1]
            
            # Select a few representative cameras for comparison
            sample_cameras = camera_ids[::max(1, len(camera_ids)//5)][:5]
            
            for i, cid in enumerate(sample_cameras):
                if len(camera_stats[cid]) > 10:  # Only plot if enough data
                    ax4.hist(camera_stats[cid], bins=20, alpha=0.5, 
                            label=f'Cam {i}', density=True)
            
            ax4.set_xlabel('Reprojection Error (px)')
            ax4.set_ylabel('Density')
            ax4.set_title('Error Distribution Comparison')
            ax4.legend()
            ax4.grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.savefig(self.output_dir / 'camera_accuracy_analysis.png', 
                       dpi=300, bbox_inches='tight')
            plt.close()
            
        except Exception as e:
            print(f"Error creating camera accuracy plots: {e}")
    
    def export_for_dense_reconstruction(self):
        """Export data in format suitable for dense reconstruction"""
        export_dir = self.output_dir / "dense_reconstruction_input"
        export_dir.mkdir(exist_ok=True)
        
        # Export cameras in standard format
        cameras_export = {}
        
        for img_id, camera in self.cameras.items():
            # Build intrinsic matrix
            K = np.array([
                [camera['focal_length'], 0, camera['principal_point'][0]],
                [0, camera['focal_length'], camera['principal_point'][1]],
                [0, 0, 1]
            ])
            
            # Build rotation and translation matrices
            R, _ = cv2.Rodrigues(camera['rotation'])
            t = camera['position']
            
            cameras_export[img_id] = {
                'K': K.tolist(),
                'R': R.tolist(),
                't': t.tolist(),
                'image_width': camera['image_width'],
                'image_height': camera['image_height']
            }
        
        with open(export_dir / "cameras.json", 'w') as f:
            json.dump(cameras_export, f, indent=2)
        
        # Export sparse point cloud
        points_export = []
        
        for point_id, point in self.points_3d.items():
            points_export.append({
                'id': point_id,
                'position': point['position'].tolist(),
                'observations': len(point['observations']),
                'error': np.mean(point['reprojection_errors']) if point['reprojection_errors'] else 0.0
            })
        
        with open(export_dir / "sparse_points.json", 'w') as f:
            json.dump(points_export, f, indent=2)
        
        print(f"Dense reconstruction input exported to {export_dir}")
        
        return export_dir


def main():
    """
    Example usage of the BundleAdjustmentPipeline
    """
    import argparse
    
    parser = argparse.ArgumentParser(description='Bundle Adjustment Pipeline')
    parser.add_argument('--feature_dir', default='feature_matching_results', 
                       help='Directory containing feature matching results')
    parser.add_argument('--metadata_csv', default='drone_image_metadata.csv',
                       help='Path to image metadata CSV file')
    parser.add_argument('--output_dir', default='bundle_adjustment_results',
                       help='Output directory for bundle adjustment results')
    parser.add_argument('--max_iterations', type=int, default=100,
                       help='Maximum optimization iterations')
    parser.add_argument('--robust_kernel', default='huber',
                       help='Robust kernel type (huber, cauchy, none)')
    parser.add_argument('--debug', action='store_true',
                       help='Enable debug mode with small image subset')
    parser.add_argument('--max_debug_images', type=int, default=20,
                       help='Maximum number of images to use in debug mode')
    
    args = parser.parse_args()
    
    # Configuration
    feature_matching_dir = args.feature_dir
    metadata_csv = args.metadata_csv
    output_directory = args.output_dir
    
    # Initialize pipeline
    pipeline = BundleAdjustmentPipeline(
        feature_matching_dir=feature_matching_dir,
        metadata_csv=metadata_csv,
        output_dir=output_directory,
        debug_mode=args.debug,
        max_debug_images=args.max_debug_images
    )
    
    # Customize optimization parameters
    pipeline.ba_params.update({
        'max_iterations': args.max_iterations,
        'robust_kernel': args.robust_kernel,      # Use robust kernel for outliers
        'robust_threshold': 2.0,
        'fix_first_camera': True,      # Fix first camera as coordinate origin
        'optimize_intrinsics': False,  # Set True if camera calibration uncertain
        'verbose': True
    })
    
    pipeline.quality_params.update({
        'min_track_length': 3,           # Require 3+ observations per point
        'max_reprojection_error': 10.0,  # Remove observations with >10px error
        'min_triangulation_angle': 2.0   # Require 2+ degree triangulation angle
    })
    
    try:
        # Run complete bundle adjustment
        stats = pipeline.run_complete_pipeline()
        
        # Print summary
        print(f"\nBundle Adjustment Summary:")
        print(f"- Optimized {stats['final_cameras']} cameras")
        print(f"- Reconstructed {stats['final_points']} 3D points")
        print(f"- Used {stats['final_observations']} observations")
        print(f"- Initial RMSE: {stats['initial_reprojection_error']:.3f} pixels")
        print(f"- Final RMSE: {stats['final_reprojection_error']:.3f} pixels")
        print(f"- Optimization {'converged' if stats['convergence_achieved'] else 'did not converge'}")
        
        # Export for next processing step
        dense_input_dir = pipeline.export_for_dense_reconstruction()
        print(f"\nReady for dense reconstruction! Input files at: {dense_input_dir}")
        
    except Exception as e:
        print(f"Bundle adjustment failed: {e}")
        print("Check that feature matching results are available and valid.")


if __name__ == "__main__":
    main()