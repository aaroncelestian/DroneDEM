#!/usr/bin/env python3
"""
Dense Point Cloud Generation Pipeline using Multi-View Stereo (MVS)
Creates detailed 3D point clouds from calibrated camera poses and images
"""

import numpy as np
import pandas as pd
import cv2
import json
import pickle
from pathlib import Path
from datetime import datetime
import multiprocessing as mp
from functools import partial
import warnings
from collections import defaultdict
import gc

try:
    import rawpy
except ImportError:
    print("rawpy not found. Install with: pip install rawpy")

try:
    from scipy.spatial import cKDTree
    from scipy.interpolate import griddata
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False
    print("SciPy not found. Install with: pip install scipy")

try:
    import open3d as o3d
    OPEN3D_AVAILABLE = True
except ImportError:
    OPEN3D_AVAILABLE = False
    print("Open3D not available. Install with: pip install open3d")

class DenseReconstructionPipeline:
    """
    Dense point cloud generation using patch-based multi-view stereo
    """
    
    def __init__(self, image_directory, bundle_adjustment_dir, output_dir="dense_reconstruction"):
        """
        Initialize dense reconstruction pipeline
        
        Parameters:
        -----------
        image_directory : str
            Path to directory containing DNG files
        bundle_adjustment_dir : str
            Directory containing bundle adjustment results
        output_dir : str
            Output directory for dense reconstruction results
        """
        self.image_dir = Path(image_directory)
        self.ba_dir = Path(bundle_adjustment_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        # Load bundle adjustment results
        self.cameras = {}
        self.sparse_points = {}
        self.image_cache = {}
        
        # Dense reconstruction parameters
        self.dense_params = {
            'patch_size': 7,              # Patch window size for matching
            'max_depth_layers': 256,      # Number of depth hypothesis layers
            'min_depth': 10.0,            # Minimum depth (meters)
            'max_depth': 200.0,           # Maximum depth (meters)
            'depth_step_ratio': 1.01,     # Geometric depth progression
            'ncc_threshold': 0.6,         # Normalized cross-correlation threshold
            'consistency_threshold': 2.0,  # Geometric consistency threshold (pixels)
            'min_views': 3,               # Minimum views for valid depth
            'image_scale': 0.5,           # Processing scale (0.5 = half resolution)
            'bilateral_filter': True,     # Apply bilateral depth filtering
            'subpixel_refinement': True   # Subpixel depth refinement
        }
        
        # Processing parameters
        self.processing_params = {
            'use_multiprocessing': True,
            'num_processes': max(1, mp.cpu_count() - 2),
            'batch_size': 50,             # Images processed per batch
            'memory_limit_gb': 8,         # Memory usage limit
            'cache_images': True,         # Cache preprocessed images
            'save_intermediate': True     # Save intermediate depth maps
        }
        
        # Quality filtering parameters
        self.filter_params = {
            'depth_map_filtering': True,
            'statistical_outlier_removal': True,
            'outlier_nb_neighbors': 20,
            'outlier_std_ratio': 2.0,
            'radius_outlier_removal': True,
            'radius_outlier_radius': 0.5,  # meters
            'radius_outlier_min_points': 10,
            'depth_discontinuity_threshold': 5.0,  # meters
            'normal_consistency_threshold': 30.0   # degrees
        }
        
        # Statistics
        self.stats = {
            'total_images': 0,
            'processed_images': 0,
            'total_pixels': 0,
            'dense_points_generated': 0,
            'points_after_filtering': 0,
            'processing_time': 0.0,
            'memory_peak_gb': 0.0
        }
    
    def load_bundle_adjustment_results(self):
        """Load optimized cameras and sparse points from bundle adjustment"""
        print("Loading bundle adjustment results...")
        
        # Load cameras
        cameras_file = self.ba_dir / "dense_reconstruction_input" / "cameras.json"
        if not cameras_file.exists():
            cameras_file = self.ba_dir / "optimized_cameras.json"
        
        if not cameras_file.exists():
            raise FileNotFoundError(f"Camera file not found: {cameras_file}")
        
        with open(cameras_file, 'r') as f:
            camera_data = json.load(f)
        
        # Convert to internal format
        for img_id, cam in camera_data.items():
            self.cameras[img_id] = {
                'K': np.array(cam['K']),
                'R': np.array(cam['R']),
                't': np.array(cam['t']),
                'P': None,  # Will compute projection matrix
                'image_width': cam['image_width'],
                'image_height': cam['image_height']
            }
            
            # Compute projection matrix P = K[R|t]
            Rt = np.hstack([self.cameras[img_id]['R'], 
                           self.cameras[img_id]['t'].reshape(3, 1)])
            self.cameras[img_id]['P'] = self.cameras[img_id]['K'] @ Rt
        
        # Load sparse points (if available)
        sparse_file = self.ba_dir / "dense_reconstruction_input" / "sparse_points.json"
        if not sparse_file.exists():
            sparse_file = self.ba_dir / "reconstructed_points.json"
        
        if sparse_file.exists():
            with open(sparse_file, 'r') as f:
                sparse_data = json.load(f)
            
            for point_id, point in sparse_data.items():
                self.sparse_points[int(point_id)] = {
                    'position': np.array(point['position']),
                    'observations': point.get('observations', {}),
                    'error': point.get('error', 0.0)
                }
        
        print(f"Loaded {len(self.cameras)} cameras and {len(self.sparse_points)} sparse points")
        self.stats['total_images'] = len(self.cameras)
    
    def preprocess_images(self):
        """Preprocess all images for dense reconstruction"""
        print("Preprocessing images...")
        
        image_files = []
        for img_id in self.cameras.keys():
            dng_path = self.image_dir / f"{img_id}.dng"
            if not dng_path.exists():
                dng_path = self.image_dir / f"{img_id}.DNG"
            
            if dng_path.exists():
                image_files.append((img_id, dng_path))
            else:
                print(f"Warning: Image file not found for {img_id}")
        
        # Process images
        if self.processing_params['use_multiprocessing']:
            print(f"Using multiprocessing with {self.processing_params['num_processes']} processes")
            
            with mp.Pool(self.processing_params['num_processes']) as pool:
                results = pool.map(self._preprocess_single_image, image_files)
        else:
            results = [self._preprocess_single_image(img_file) for img_file in image_files]
        
        # Store results
        successful_processing = 0
        for img_id, processed_image in results:
            if processed_image is not None:
                if self.processing_params['cache_images']:
                    self.image_cache[img_id] = processed_image
                successful_processing += 1
            else:
                print(f"Failed to preprocess {img_id}")
        
        print(f"Successfully preprocessed {successful_processing}/{len(image_files)} images")
        
        if successful_processing == 0:
            raise ValueError("No images were successfully preprocessed!")
    
    def _preprocess_single_image(self, img_file):
        """Preprocess a single image for dense reconstruction"""
        img_id, img_path = img_file
        
        try:
            # Read DNG file
            with rawpy.imread(str(img_path)) as raw:
                # Enhanced postprocessing for better feature visibility
                rgb_image = raw.postprocess(
                    use_camera_wb=True,
                    half_size=False,
                    no_auto_bright=False,
                    output_bps=8,
                    bright=1.0,
                    highlight_mode=rawpy.HighlightMode.Clip,
                    use_auto_wb=False
                )
            
            # Convert to grayscale
            gray_image = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2GRAY)
            
            # Scale image if specified
            if self.dense_params['image_scale'] != 1.0:
                scale = self.dense_params['image_scale']
                new_width = int(gray_image.shape[1] * scale)
                new_height = int(gray_image.shape[0] * scale)
                gray_image = cv2.resize(gray_image, (new_width, new_height))
                
                # Update camera parameters for scaled image
                if img_id in self.cameras:
                    self.cameras[img_id]['K'] *= scale
                    self.cameras[img_id]['K'][2, 2] = 1.0  # Homogeneous coordinate
                    self.cameras[img_id]['image_width'] = new_width
                    self.cameras[img_id]['image_height'] = new_height
                    
                    # Recompute projection matrix
                    Rt = np.hstack([self.cameras[img_id]['R'], 
                                   self.cameras[img_id]['t'].reshape(3, 1)])
                    self.cameras[img_id]['P'] = self.cameras[img_id]['K'] @ Rt
            
            # Apply histogram equalization
            gray_image = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8)).apply(gray_image)
            
            # Apply Gaussian blur for noise reduction
            gray_image = cv2.GaussianBlur(gray_image, (3, 3), 0.8)
            
            return img_id, gray_image.astype(np.float32) / 255.0
            
        except Exception as e:
            print(f"Error preprocessing {img_path}: {e}")
            return img_id, None
    
    def generate_depth_hypotheses(self, min_depth, max_depth, num_layers):
        """Generate depth hypothesis layers for plane sweeping"""
        # Use geometric progression for better depth sampling
        ratio = (max_depth / min_depth) ** (1.0 / (num_layers - 1))
        depths = [min_depth * (ratio ** i) for i in range(num_layers)]
        return np.array(depths)
    
    def compute_depth_map(self, reference_img_id, neighbor_img_ids):
        """
        Compute dense depth map for reference image using plane sweeping stereo
        
        Parameters:
        -----------
        reference_img_id : str
            Reference image identifier
        neighbor_img_ids : list
            List of neighboring image identifiers for stereo matching
            
        Returns:
        --------
        tuple : (depth_map, confidence_map)
        """
        if reference_img_id not in self.image_cache:
            return None, None
        
        ref_image = self.image_cache[reference_img_id]
        ref_camera = self.cameras[reference_img_id]
        
        height, width = ref_image.shape
        
        # Initialize output maps
        depth_map = np.zeros((height, width), dtype=np.float32)
        confidence_map = np.zeros((height, width), dtype=np.float32)
        
        # Generate depth hypotheses
        depths = self.generate_depth_hypotheses(
            self.dense_params['min_depth'],
            self.dense_params['max_depth'],
            self.dense_params['max_depth_layers']
        )
        
        print(f"Computing depth map for {reference_img_id} using {len(neighbor_img_ids)} neighbors")
        
        # Process image in blocks to manage memory
        block_size = 64
        
        for y_start in range(0, height, block_size):
            for x_start in range(0, width, block_size):
                y_end = min(y_start + block_size, height)
                x_end = min(x_start + block_size, width)
                
                # Compute depth for this block
                block_depth, block_conf = self._compute_depth_block(
                    ref_image, ref_camera, neighbor_img_ids, depths,
                    y_start, y_end, x_start, x_end
                )
                
                depth_map[y_start:y_end, x_start:x_end] = block_depth
                confidence_map[y_start:y_end, x_start:x_end] = block_conf
        
        # Apply bilateral filtering to smooth depth map
        if self.dense_params['bilateral_filter']:
            depth_map = cv2.bilateralFilter(
                depth_map.astype(np.float32), 9, 50, 50
            )
        
        return depth_map, confidence_map
    
    def _compute_depth_block(self, ref_image, ref_camera, neighbor_img_ids, 
                           depths, y_start, y_end, x_start, x_end):
        """Compute depth for a block of pixels using plane sweeping"""
        block_height = y_end - y_start
        block_width = x_end - x_start
        
        depth_map = np.zeros((block_height, block_width), dtype=np.float32)
        confidence_map = np.zeros((block_height, block_width), dtype=np.float32)
        
        patch_radius = self.dense_params['patch_size'] // 2
        
        # For each pixel in the block
        for y in range(patch_radius, block_height - patch_radius):
            for x in range(patch_radius, block_width - patch_radius):
                global_y = y_start + y
                global_x = x_start + x
                
                # Extract reference patch
                ref_patch = ref_image[
                    global_y - patch_radius:global_y + patch_radius + 1,
                    global_x - patch_radius:global_x + patch_radius + 1
                ]
                
                if ref_patch.size == 0:
                    continue
                
                best_depth = 0
                best_score = -1
                
                # Test each depth hypothesis
                for depth in depths:
                    # Project pixel to 3D point
                    point_3d = self._unproject_pixel(
                        global_x, global_y, depth, ref_camera
                    )
                    
                    if point_3d is None:
                        continue
                    
                    # Compute matching cost across neighbor views
                    match_score, valid_views = self._compute_matching_cost(
                        point_3d, ref_patch, neighbor_img_ids
                    )
                    
                    # Check minimum view requirement
                    if valid_views >= self.dense_params['min_views'] and match_score > best_score:
                        best_score = match_score
                        best_depth = depth
                
                # Store results if valid
                if best_score > self.dense_params['ncc_threshold']:
                    depth_map[y, x] = best_depth
                    confidence_map[y, x] = best_score
        
        return depth_map, confidence_map
    
    def _unproject_pixel(self, x, y, depth, camera):
        """Unproject pixel to 3D point at given depth"""
        try:
            # Convert to normalized image coordinates
            K_inv = np.linalg.inv(camera['K'])
            pixel_hom = np.array([x, y, 1.0])
            normalized = K_inv @ pixel_hom
            
            # Scale by depth
            point_cam = normalized * depth
            
            # Transform to world coordinates
            R_inv = camera['R'].T
            point_world = R_inv @ (point_cam - camera['t'])
            
            return point_world
            
        except Exception:
            return None
    
    def _compute_matching_cost(self, point_3d, ref_patch, neighbor_img_ids):
        """Compute matching cost for 3D point across multiple views"""
        scores = []
        valid_views = 0
        
        for neighbor_id in neighbor_img_ids:
            if neighbor_id not in self.image_cache:
                continue
            
            neighbor_image = self.image_cache[neighbor_id]
            neighbor_camera = self.cameras[neighbor_id]
            
            # Project 3D point to neighbor image
            projected_pixel = self._project_point_to_image(
                point_3d, neighbor_camera
            )
            
            if projected_pixel is None:
                continue
            
            px, py = projected_pixel
            patch_radius = self.dense_params['patch_size'] // 2
            
            # Check bounds
            if (px < patch_radius or px >= neighbor_image.shape[1] - patch_radius or
                py < patch_radius or py >= neighbor_image.shape[0] - patch_radius):
                continue
            
            # Extract neighbor patch
            neighbor_patch = neighbor_image[
                int(py) - patch_radius:int(py) + patch_radius + 1,
                int(px) - patch_radius:int(px) + patch_radius + 1
            ]
            
            if neighbor_patch.shape != ref_patch.shape:
                continue
            
            # Compute normalized cross-correlation
            ncc = self._compute_ncc(ref_patch, neighbor_patch)
            
            if ncc > self.dense_params['ncc_threshold']:
                scores.append(ncc)
                valid_views += 1
        
        # Return average score and number of valid views
        avg_score = np.mean(scores) if scores else 0.0
        return avg_score, valid_views
    
    def _project_point_to_image(self, point_3d, camera):
        """Project 3D world point to image coordinates"""
        try:
            # Transform to camera coordinates
            point_cam = camera['R'] @ point_3d + camera['t']
            
            # Check if point is in front of camera
            if point_cam[2] <= 0:
                return None
            
            # Project to image plane
            point_proj = camera['K'] @ point_cam
            
            # Convert from homogeneous coordinates
            px = point_proj[0] / point_proj[2]
            py = point_proj[1] / point_proj[2]
            
            return px, py
            
        except Exception:
            return None
    
    def _compute_ncc(self, patch1, patch2):
        """Compute normalized cross-correlation between two patches"""
        try:
            # Ensure patches are the same size
            if patch1.shape != patch2.shape:
                return 0.0
            
            # Flatten patches
            p1 = patch1.flatten()
            p2 = patch2.flatten()
            
            # Compute means
            mean1 = np.mean(p1)
            mean2 = np.mean(p2)
            
            # Center the patches
            p1_centered = p1 - mean1
            p2_centered = p2 - mean2
            
            # Compute standard deviations
            std1 = np.std(p1_centered)
            std2 = np.std(p2_centered)
            
            if std1 < 1e-8 or std2 < 1e-8:
                return 0.0
            
            # Compute normalized cross-correlation
            ncc = np.mean(p1_centered * p2_centered) / (std1 * std2)
            
            return ncc
            
        except Exception:
            return 0.0
    
    def find_neighboring_images(self, reference_img_id, max_neighbors=10):
        """Find neighboring images for stereo matching"""
        if reference_img_id not in self.cameras:
            return []
        
        ref_camera = self.cameras[reference_img_id]
        ref_position = -ref_camera['R'].T @ ref_camera['t']  # Camera center in world coords
        
        # Calculate distances to all other cameras
        distances = []
        
        for img_id, camera in self.cameras.items():
            if img_id == reference_img_id:
                continue
            
            camera_position = -camera['R'].T @ camera['t']
            distance = np.linalg.norm(camera_position - ref_position)
            
            # Calculate viewing angle similarity
            ref_direction = ref_camera['R'][2, :]  # Z-axis = viewing direction
            cam_direction = camera['R'][2, :]
            angle_similarity = np.dot(ref_direction, cam_direction)
            
            # Combined score (closer distance and similar viewing angle preferred)
            score = angle_similarity / (1.0 + distance)
            distances.append((img_id, distance, score))
        
        # Sort by combined score and return top neighbors
        distances.sort(key=lambda x: x[2], reverse=True)
        neighbor_ids = [item[0] for item in distances[:max_neighbors]]
        
        return neighbor_ids
    
    def generate_dense_point_cloud(self):
        """Generate dense point cloud from all depth maps"""
        print("Generating dense point cloud...")
        
        all_points = []
        all_colors = []
        processed_count = 0
        
        for img_id in self.cameras.keys():
            if img_id not in self.image_cache:
                continue
            
            print(f"Processing depth map for image {processed_count + 1}/{len(self.cameras)}: {img_id}")
            
            # Find neighboring images
            neighbors = self.find_neighboring_images(img_id)
            
            if len(neighbors) < 2:
                print(f"Insufficient neighbors for {img_id}, skipping")
                continue
            
            # Compute depth map
            depth_map, confidence_map = self.compute_depth_map(img_id, neighbors)
            
            if depth_map is None:
                continue
            
            # Convert depth map to 3D points
            points_3d, colors = self._depth_map_to_points(
                depth_map, confidence_map, img_id
            )
            
            if len(points_3d) > 0:
                all_points.extend(points_3d)
                all_colors.extend(colors)
                
                # Save intermediate depth map if requested
                if self.processing_params['save_intermediate']:
                    self._save_depth_map(depth_map, confidence_map, img_id)
            
            processed_count += 1
            
            # Memory management
            if processed_count % 10 == 0:
                gc.collect()
        
        if not all_points:
            raise ValueError("No dense points generated! Check parameters and input data.")
        
        print(f"Generated {len(all_points)} dense 3D points")
        
        # Convert to numpy arrays
        dense_points = np.array(all_points)
        dense_colors = np.array(all_colors)
        
        self.stats['dense_points_generated'] = len(dense_points)
        
        return dense_points, dense_colors
    
    def _depth_map_to_points(self, depth_map, confidence_map, img_id):
        """Convert depth map to 3D points"""
        camera = self.cameras[img_id]
        image = self.image_cache[img_id]
        
        points_3d = []
        colors = []
        
        height, width = depth_map.shape
        
        # Vectorized computation for efficiency
        y_coords, x_coords = np.mgrid[0:height, 0:width]
        
        # Find valid depth pixels
        valid_mask = (depth_map > 0) & (confidence_map > self.dense_params['ncc_threshold'])
        
        if not np.any(valid_mask):
            return points_3d, colors
        
        valid_y = y_coords[valid_mask]
        valid_x = x_coords[valid_mask]
        valid_depths = depth_map[valid_mask]
        valid_intensities = image[valid_mask]
        
        # Unproject pixels to 3D points
        for i in range(len(valid_x)):
            x, y, depth = valid_x[i], valid_y[i], valid_depths[i]
            
            point_3d = self._unproject_pixel(x, y, depth, camera)
            
            if point_3d is not None:
                points_3d.append(point_3d)
                
                # Use intensity as color (can be enhanced with RGB)
                intensity = valid_intensities[i]
                colors.append([intensity, intensity, intensity])
        
        return points_3d, colors
    
    def _save_depth_map(self, depth_map, confidence_map, img_id):
        """Save depth map and confidence map as images"""
        depth_dir = self.output_dir / "depth_maps"
        depth_dir.mkdir(exist_ok=True)
        
        # Normalize depth map for visualization
        depth_norm = np.zeros_like(depth_map)
        valid_depths = depth_map > 0
        
        if np.any(valid_depths):
            min_depth = np.min(depth_map[valid_depths])
            max_depth = np.max(depth_map[valid_depths])
            depth_norm[valid_depths] = (depth_map[valid_depths] - min_depth) / (max_depth - min_depth)
        
        # Save as 16-bit images
        depth_16bit = (depth_norm * 65535).astype(np.uint16)
        confidence_16bit = (confidence_map * 65535).astype(np.uint16)
        
        cv2.imwrite(str(depth_dir / f"{img_id}_depth.png"), depth_16bit)
        cv2.imwrite(str(depth_dir / f"{img_id}_confidence.png"), confidence_16bit)
        
        # Save raw depth data
        np.savez_compressed(
            depth_dir / f"{img_id}_depth_data.npz",
            depth_map=depth_map,
            confidence_map=confidence_map
        )
    
    def filter_point_cloud(self, points, colors):
        """Apply various filters to clean up the point cloud"""
        print("Filtering point cloud...")
        
        if not OPEN3D_AVAILABLE:
            print("Open3D not available, skipping advanced filtering")
            return points, colors
        
        # Convert to Open3D point cloud
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points)
        pcd.colors = o3d.utility.Vector3dVector(colors)
        
        print(f"Initial point count: {len(pcd.points)}")
        
        # Statistical outlier removal
        if self.filter_params['statistical_outlier_removal']:
            pcd, _ = pcd.remove_statistical_outlier(
                nb_neighbors=self.filter_params['outlier_nb_neighbors'],
                std_ratio=self.filter_params['outlier_std_ratio']
            )
            print(f"After statistical outlier removal: {len(pcd.points)}")
        
        # Radius outlier removal
        if self.filter_params['radius_outlier_removal']:
            pcd, _ = pcd.remove_radius_outlier(
                nb_points=self.filter_params['radius_outlier_min_points'],
                radius=self.filter_params['radius_outlier_radius']
            )
            print(f"After radius outlier removal: {len(pcd.points)}")
        
        # Convert back to numpy arrays
        filtered_points = np.asarray(pcd.points)
        filtered_colors = np.asarray(pcd.colors)
        
        self.stats['points_after_filtering'] = len(filtered_points)
        
        return filtered_points, filtered_colors
    
    def save_point_cloud(self, points, colors, filename="dense_point_cloud"):
        """Save point cloud in multiple formats"""
        print("Saving point cloud...")
        
        # Save as PLY file
        ply_file = self.output_dir / f"{filename}.ply"
        
        if OPEN3D_AVAILABLE:
            # Use Open3D for better PLY export
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(points)
            pcd.colors = o3d.utility.Vector3dVector(colors)
            o3d.io.write_point_cloud(str(ply_file), pcd)
        else:
            # Manual PLY export
            self._write_ply_file(ply_file, points, colors)
        
        # Save as NumPy arrays
        np.savez_compressed(
            self.output_dir / f"{filename}.npz",
            points=points,
            colors=colors,
            stats=self.stats
        )
        
        # Save metadata
        metadata = {
            'num_points': len(points),
            'bounds': {
                'min_x': float(np.min(points[:, 0])),
                'max_x': float(np.max(points[:, 0])),
                'min_y': float(np.min(points[:, 1])),
                'max_y': float(np.max(points[:, 1])),
                'min_z': float(np.min(points[:, 2])),
                'max_z': float(np.max(points[:, 2]))
            },
            'processing_parameters': {
                **self.dense_params,
                **self.processing_params,
                **self.filter_params
            },
            'statistics': self.stats,
            'timestamp': datetime.now().isoformat()
        }
        
        with open(self.output_dir / f"{filename}_metadata.json", 'w') as f:
            json.dump(metadata, f, indent=2)
        
        print(f"Point cloud saved: {ply_file}")
        return ply_file
    
    def _write_ply_file(self, filename, points, colors):
        """Manual PLY file writer"""
        with open(filename, 'w') as f:
            # PLY header
            f.write("ply\n")
            f.write("format ascii 1.0\n")
            f.write(f"element vertex {len(points)}\n")
            f.write("property float x\n")
            f.write("property float y\n")
            f.write("property float z\n")
            f.write("property uchar red\n")
            f.write("property uchar green\n")
            f.write("property uchar blue\n")
            f.write("end_header\n")
            
            # Write vertex data
            for i in range(len(points)):
                x, y, z = points[i]
                r, g, b = (colors[i] * 255).astype(np.uint8)
                f.write(f"{x:.6f} {y:.6f} {z:.6f} {r} {g} {b}\n")
    
    def create_digital_elevation_model(self, points, resolution=0.1):
        """
        Create Digital Elevation Model (DEM) from point cloud
        
        Parameters:
        -----------
        points : np.ndarray
            3D points array
        resolution : float
            Grid resolution in meters
            
        Returns:
        --------
        tuple : (elevation_grid, x_coords, y_coords)
        """
        if not SCIPY_AVAILABLE:
            print("SciPy not available, skipping DEM generation")
            return None, None, None
        
        print(f"Creating Digital Elevation Model with {resolution}m resolution...")
        
        # Define grid bounds
        x_min, x_max = np.min(points[:, 0]), np.max(points[:, 0])
        y_min, y_max = np.min(points[:, 1]), np.max(points[:, 1])
        
        # Create regular grid
        x_coords = np.arange(x_min, x_max + resolution, resolution)
        y_coords = np.arange(y_min, y_max + resolution, resolution)
        X_grid, Y_grid = np.meshgrid(x_coords, y_coords)
        
        # Interpolate elevation values
        try:
            elevation_grid = griddata(
                points[:, :2], points[:, 2], 
                (X_grid, Y_grid), 
                method='linear',
                fill_value=np.nan
            )
            
            print(f"DEM created: {len(x_coords)} x {len(y_coords)} grid")
            
            # Save DEM as GeoTIFF if rasterio available
            try:
                import rasterio
                from rasterio.transform import from_bounds
                
                # Create transform
                transform = from_bounds(x_min, y_min, x_max, y_max, 
                                     len(x_coords), len(y_coords))
                
                # Save as GeoTIFF
                dem_file = self.output_dir / "digital_elevation_model.tif"
                
                with rasterio.open(
                    dem_file, 'w',
                    driver='GTiff',
                    height=elevation_grid.shape[0],
                    width=elevation_grid.shape[1],
                    count=1,
                    dtype=elevation_grid.dtype,
                    crs='EPSG:32633',  # UTM Zone 33N (adjust as needed)
                    transform=transform,
                ) as dst:
                    dst.write(elevation_grid, 1)
                
                print(f"DEM saved as GeoTIFF: {dem_file}")
                
            except ImportError:
                print("Rasterio not available, saving DEM as numpy array")
                np.savez_compressed(
                    self.output_dir / "digital_elevation_model.npz",
                    elevation=elevation_grid,
                    x_coords=x_coords,
                    y_coords=y_coords
                )
            
            return elevation_grid, x_coords, y_coords
            
        except Exception as e:
            print(f"Error creating DEM: {e}")
            return None, None, None
    
    def generate_mesh_surface(self, points, colors=None):
        """
        Generate 3D mesh surface from point cloud using Poisson reconstruction
        
        Parameters:
        -----------
        points : np.ndarray
            3D points array
        colors : np.ndarray, optional
            Color array for points
            
        Returns:
        --------
        mesh : Open3D mesh object or None
        """
        if not OPEN3D_AVAILABLE:
            print("Open3D not available, skipping mesh generation")
            return None
        
        print("Generating 3D mesh surface...")
        
        # Create point cloud
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points)
        
        if colors is not None:
            pcd.colors = o3d.utility.Vector3dVector(colors)
        
        # Estimate normals
        print("Estimating surface normals...")
        pcd.estimate_normals(
            search_param=o3d.geometry.KDTreeSearchParamHybrid(
                radius=0.5, max_nn=30
            )
        )
        
        # Orient normals consistently
        pcd.orient_normals_consistent_tangent_plane(100)
        
        # Poisson surface reconstruction
        print("Performing Poisson surface reconstruction...")
        try:
            mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
                pcd, depth=9
            )
            
            # Remove low-density vertices
            vertices_to_remove = densities < np.quantile(densities, 0.01)
            mesh.remove_vertices_by_mask(vertices_to_remove)
            
            # Clean up mesh
            mesh.remove_degenerate_triangles()
            mesh.remove_duplicated_triangles()
            mesh.remove_duplicated_vertices()
            mesh.remove_non_manifold_edges()
            
            print(f"Mesh created: {len(mesh.vertices)} vertices, {len(mesh.triangles)} triangles")
            
            # Save mesh
            mesh_file = self.output_dir / "surface_mesh.ply"
            o3d.io.write_triangle_mesh(str(mesh_file), mesh)
            print(f"Mesh saved: {mesh_file}")
            
            return mesh
            
        except Exception as e:
            print(f"Error generating mesh: {e}")
            return None
    
    def create_visualization_plots(self, points, colors):
        """Create visualization plots of the dense reconstruction results"""
        try:
            import matplotlib.pyplot as plt
            from mpl_toolkits.mplot3d import Axes3D
            
            fig = plt.figure(figsize=(20, 15))
            
            # Plot 1: 3D point cloud overview
            ax1 = fig.add_subplot(231, projection='3d')
            
            # Subsample points for visualization (if too many)
            max_plot_points = 50000
            if len(points) > max_plot_points:
                indices = np.random.choice(len(points), max_plot_points, replace=False)
                plot_points = points[indices]
                plot_colors = colors[indices]
            else:
                plot_points = points
                plot_colors = colors
            
            scatter = ax1.scatter(plot_points[:, 0], plot_points[:, 1], plot_points[:, 2],
                                c=plot_points[:, 2], cmap='terrain', s=0.1, alpha=0.6)
            ax1.set_xlabel('X (m)')
            ax1.set_ylabel('Y (m)')
            ax1.set_zlabel('Z (m)')
            ax1.set_title(f'Dense Point Cloud\n({len(points)} points)')
            plt.colorbar(scatter, ax=ax1, shrink=0.5)
            
            # Plot 2: Elevation map (top view)
            ax2 = fig.add_subplot(232)
            
            scatter2 = ax2.scatter(points[:, 0], points[:, 1], c=points[:, 2], 
                                 cmap='terrain', s=0.1, alpha=0.6)
            ax2.set_xlabel('X (m)')
            ax2.set_ylabel('Y (m)')
            ax2.set_title('Elevation Map (Top View)')
            ax2.axis('equal')
            plt.colorbar(scatter2, ax=ax2)
            
            # Plot 3: Elevation histogram
            ax3 = fig.add_subplot(233)
            
            ax3.hist(points[:, 2], bins=100, alpha=0.7, edgecolor='black')
            ax3.set_xlabel('Elevation (m)')
            ax3.set_ylabel('Point Count')
            ax3.set_title('Elevation Distribution')
            ax3.grid(True, alpha=0.3)
            ax3.axvline(np.mean(points[:, 2]), color='red', linestyle='--',
                       label=f'Mean: {np.mean(points[:, 2]):.1f}m')
            ax3.legend()
            
            # Plot 4: Point density analysis
            ax4 = fig.add_subplot(234)
            
            # Create 2D histogram of point density
            hist, x_edges, y_edges = np.histogram2d(
                points[:, 0], points[:, 1], bins=50
            )
            
            extent = [x_edges[0], x_edges[-1], y_edges[0], y_edges[-1]]
            im = ax4.imshow(hist.T, extent=extent, origin='lower', cmap='hot')
            ax4.set_xlabel('X (m)')
            ax4.set_ylabel('Y (m)')
            ax4.set_title('Point Density Distribution')
            plt.colorbar(im, ax=ax4, label='Points per bin')
            
            # Plot 5: Cross-section profile
            ax5 = fig.add_subplot(235)
            
            # Take cross-section at middle of survey area
            y_mid = (np.min(points[:, 1]) + np.max(points[:, 1])) / 2
            y_tolerance = (np.max(points[:, 1]) - np.min(points[:, 1])) * 0.05
            
            cross_section_mask = np.abs(points[:, 1] - y_mid) < y_tolerance
            if np.any(cross_section_mask):
                cross_points = points[cross_section_mask]
                ax5.scatter(cross_points[:, 0], cross_points[:, 2], s=1, alpha=0.6)
                ax5.set_xlabel('X (m)')
                ax5.set_ylabel('Elevation (m)')
                ax5.set_title('Cross-Section Profile')
                ax5.grid(True, alpha=0.3)
            
            # Plot 6: Statistics summary
            ax6 = fig.add_subplot(236)
            ax6.axis('off')
            
            # Calculate statistics
            stats_text = f"""
Dense Reconstruction Statistics

Total Points: {len(points):,}
Survey Area: {(np.max(points[:, 0]) - np.min(points[:, 0])) * 
              (np.max(points[:, 1]) - np.min(points[:, 1])) / 1e6:.3f} km²

Elevation Statistics:
Min: {np.min(points[:, 2]):.1f} m
Max: {np.max(points[:, 2]):.1f} m
Mean: {np.mean(points[:, 2]):.1f} m
Std: {np.std(points[:, 2]):.1f} m
Range: {np.max(points[:, 2]) - np.min(points[:, 2]):.1f} m

Point Density: {len(points) / ((np.max(points[:, 0]) - np.min(points[:, 0])) * 
                               (np.max(points[:, 1]) - np.min(points[:, 1]))):.1f} pts/m²

Processing Parameters:
Patch Size: {self.dense_params['patch_size']}
Depth Layers: {self.dense_params['max_depth_layers']}
Min Views: {self.dense_params['min_views']}
NCC Threshold: {self.dense_params['ncc_threshold']}
"""
            
            ax6.text(0.05, 0.95, stats_text, transform=ax6.transAxes, 
                    fontsize=10, verticalalignment='top', fontfamily='monospace')
            
            plt.tight_layout()
            plt.savefig(self.output_dir / 'dense_reconstruction_analysis.png', 
                       dpi=300, bbox_inches='tight')
            plt.close()
            
            print("Visualization plots created")
            
        except Exception as e:
            print(f"Error creating visualization plots: {e}")
    
    def run_complete_pipeline(self):
        """Run the complete dense reconstruction pipeline"""
        start_time = datetime.now()
        
        print("="*60)
        print("DENSE POINT CLOUD GENERATION PIPELINE")
        print("="*60)
        
        try:
            # Load bundle adjustment results
            self.load_bundle_adjustment_results()
            
            # Preprocess images
            self.preprocess_images()
            
            # Generate dense point cloud
            dense_points, dense_colors = self.generate_dense_point_cloud()
            
            if len(dense_points) == 0:
                raise ValueError("No dense points generated!")
            
            # Filter point cloud
            filtered_points, filtered_colors = self.filter_point_cloud(
                dense_points, dense_colors
            )
            
            # Save point cloud
            ply_file = self.save_point_cloud(
                filtered_points, filtered_colors, "dense_point_cloud_filtered"
            )
            
            # Create digital elevation model
            dem_grid, x_coords, y_coords = self.create_digital_elevation_model(
                filtered_points, resolution=0.1
            )
            
            # Generate mesh surface
            mesh = self.generate_mesh_surface(filtered_points, filtered_colors)
            
            # Create visualization plots
            self.create_visualization_plots(filtered_points, filtered_colors)
            
            # Update final statistics
            end_time = datetime.now()
            self.stats['processing_time'] = (end_time - start_time).total_seconds()
            self.stats['processed_images'] = len(self.image_cache)
            
            print(f"\n" + "="*60)
            print("DENSE RECONSTRUCTION COMPLETE")
            print("="*60)
            
            print(f"Processing time: {self.stats['processing_time']/60:.1f} minutes")
            print(f"Images processed: {self.stats['processed_images']}")
            print(f"Dense points generated: {self.stats['dense_points_generated']:,}")
            print(f"Points after filtering: {self.stats['points_after_filtering']:,}")
            print(f"Point cloud saved: {ply_file}")
            
            return self.stats
            
        except Exception as e:
            print(f"Dense reconstruction pipeline failed: {e}")
            raise


def main():
    """
    Example usage of the DenseReconstructionPipeline
    """
    # Configuration
    image_directory = "/path/to/your/dng/files"
    bundle_adjustment_dir = "bundle_adjustment_results"  # From step 3
    output_directory = "dense_reconstruction_results"
    
    # Initialize pipeline
    pipeline = DenseReconstructionPipeline(
        image_directory=image_directory,
        bundle_adjustment_dir=bundle_adjustment_dir,
        output_dir=output_directory
    )
    
    # Customize dense reconstruction parameters
    pipeline.dense_params.update({
        'patch_size': 7,              # Larger = smoother, smaller = more detail
        'max_depth_layers': 128,      # More layers = better depth resolution
        'min_depth': 10.0,            # Adjust based on flight altitude
        'max_depth': 200.0,           # Adjust based on terrain variation
        'ncc_threshold': 0.6,         # Higher = stricter matching
        'min_views': 3,               # Require multiple view confirmation
        'image_scale': 0.5,           # Reduce for faster processing
        'bilateral_filter': True      # Smooth depth maps
    })
    
    # Customize processing parameters
    pipeline.processing_params.update({
        'use_multiprocessing': True,
        'num_processes': max(1, mp.cpu_count() - 2),
        'cache_images': True,         # Keep images in memory
        'save_intermediate': True     # Save depth maps for inspection
    })
    
    # Customize filtering parameters
    pipeline.filter_params.update({
        'statistical_outlier_removal': True,
        'outlier_nb_neighbors': 20,
        'outlier_std_ratio': 2.0,
        'radius_outlier_removal': True,
        'radius_outlier_radius': 0.5  # Adjust based on point density
    })
    
    try:
        # Run complete pipeline
        stats = pipeline.run_complete_pipeline()
        
        print(f"\nDense Reconstruction Summary:")
        print(f"- Final point count: {stats['points_after_filtering']:,}")
        print(f"- Processing time: {stats['processing_time']/60:.1f} minutes")
        print(f"- Point density: {stats['points_after_filtering']/1e6:.2f} million points/km²")
        
        print(f"\nOutput files in: {output_directory}")
        print("- dense_point_cloud_filtered.ply: Main point cloud")
        print("- digital_elevation_model.tif: Gridded elevation data")
        print("- surface_mesh.ply: 3D mesh surface")
        print("- depth_maps/: Individual depth maps")
        print("- dense_reconstruction_analysis.png: Analysis plots")
        
    except Exception as e:
        print(f"Dense reconstruction failed: {e}")
        print("Check bundle adjustment results and image availability.")


if __name__ == "__main__":
    main()
