#!/usr/bin/env python3
"""
Working Bundle Adjustment Pipeline with coordinate system normalization
"""

import numpy as np
import pandas as pd
import json
from pathlib import Path
from datetime import datetime
import cv2
from bundle_adjustment_pipeline import BundleAdjustmentPipeline

class WorkingBundleAdjustmentPipeline(BundleAdjustmentPipeline):
    """
    Bundle adjustment pipeline with coordinate system normalization
    """
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.coordinate_transform = None  # Store transformation parameters
    
    def _normalize_coordinates(self):
        """Normalize coordinate system to improve numerical stability"""
        print("Normalizing coordinate system...")
        
        # Get camera positions
        positions = np.array([cam['position'] for cam in self.cameras.values()])
        
        # Calculate centroid and scale
        centroid = np.mean(positions, axis=0)
        max_extent = np.max(np.max(positions, axis=0) - np.min(positions, axis=0))
        scale = 1.0 / max_extent if max_extent > 0 else 1.0
        
        # Store transformation for later use
        self.coordinate_transform = {
            'centroid': centroid,
            'scale': scale
        }
        
        print(f"Coordinate normalization:")
        print(f"  Centroid: [{centroid[0]:.1f}, {centroid[1]:.1f}, {centroid[2]:.1f}]")
        print(f"  Scale factor: {scale:.6f}")
        
        # Transform camera positions
        for camera in self.cameras.values():
            camera['position'] = (camera['position'] - centroid) * scale
        
        # Transform 3D points if they exist
        if hasattr(self, 'points_3d') and self.points_3d:
            for point in self.points_3d.values():
                point['position'] = (point['position'] - centroid) * scale
    
    def _denormalize_coordinates(self):
        """Convert coordinates back to original scale"""
        if self.coordinate_transform is None:
            return
            
        centroid = self.coordinate_transform['centroid']
        scale = self.coordinate_transform['scale']
        
        # Transform camera positions back
        for camera in self.cameras.values():
            camera['position'] = camera['position'] / scale + centroid
        
        # Transform 3D points back
        if hasattr(self, 'points_3d') and self.points_3d:
            for point in self.points_3d.values():
                point['position'] = point['position'] / scale + centroid
    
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
    
    def _triangulate_two_views(self, point1, point2, cam1, cam2):
        """Triangulation with coordinate normalization"""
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
            
            # Use OpenCV's triangulation
            points_4d = cv2.triangulatePoints(
                P1, P2, 
                point1.reshape(2, 1).astype(np.float32), 
                point2.reshape(2, 1).astype(np.float32)
            )
            
            # Convert from homogeneous coordinates
            if abs(points_4d[3, 0]) < 1e-10:
                return None
            
            point_3d = points_4d[:3, 0] / points_4d[3, 0]
            
            # Basic validity checks
            if not np.all(np.isfinite(point_3d)):
                return None
            
            # Check reasonable distance bounds (normalized coordinates)
            distance_from_cameras = min(
                np.linalg.norm(point_3d - cam1['position']),
                np.linalg.norm(point_3d - cam2['position'])
            )
            
            # In normalized coordinates, reasonable distance is much smaller
            if distance_from_cameras > 10.0:  # 10x the normalized camera extent
                return None
            
            return point_3d
            
        except Exception as e:
            if self.debug_mode:
                print(f"Triangulation error: {e}")
            return None
    
    def _triangulate_track(self, track):
        """Triangulate using best camera pair"""
        if len(track) < 2:
            return None
        
        img_ids = list(track.keys())
        
        # Try all camera pairs and return first successful triangulation
        for i in range(len(img_ids)):
            for j in range(i + 1, len(img_ids)):
                img1_id = img_ids[i]
                img2_id = img_ids[j]
                
                # Get camera parameters
                cam1 = self.cameras[img1_id]
                cam2 = self.cameras[img2_id]
                
                # Check baseline (minimum distance between cameras)
                baseline = np.linalg.norm(cam1['position'] - cam2['position'])
                if baseline < 0.01:  # Very small baseline in normalized coordinates
                    continue
                
                # Get observation points
                kp1_idx = track[img1_id]
                kp2_idx = track[img2_id]
                
                kp1_data = self.keypoints[img1_id][kp1_idx]
                kp2_data = self.keypoints[img2_id][kp2_idx]
                
                # Handle both list and dict formats for keypoints
                if isinstance(kp1_data, dict):
                    point1 = np.array([kp1_data['x'], kp1_data['y']])
                    point2 = np.array([kp2_data['x'], kp2_data['y']])
                else:
                    point1 = np.array([kp1_data[0], kp1_data[1]])
                    point2 = np.array([kp2_data[0], kp2_data[1]])
                
                # Triangulate
                point_3d = self._triangulate_two_views(point1, point2, cam1, cam2)
                
                if point_3d is not None:
                    return point_3d
        
        return None

    def _fix_camera_intrinsics(self):
        """Fix camera intrinsics for actual image resolution"""
        print("Fixing camera intrinsics for actual image resolution...")
        
        for img_id, camera in self.cameras.items():
            # Get metadata for this image
            metadata_dict = {}
            for _, row in self.metadata.iterrows():
                filename_base = Path(row['filename']).stem
                metadata_dict[filename_base] = row.to_dict()
            
            if img_id in metadata_dict:
                meta = metadata_dict[img_id]
                
                # Calculate correct focal length for actual image size
                focal_length_mm = meta['focal_length_mm']
                sensor_width_mm = meta['sensor_width_mm']
                image_width = meta['image_width']
                
                # Focal length in pixels = (focal_length_mm / sensor_width_mm) * image_width
                focal_length_pixels = (focal_length_mm / sensor_width_mm) * image_width
                
                # Principal point should be at image center
                principal_point = np.array([image_width / 2.0, meta['image_height'] / 2.0])
                
                # Update camera parameters
                camera['focal_length'] = focal_length_pixels
                camera['principal_point'] = principal_point
                
                print(f"  {img_id}: focal_length={focal_length_pixels:.1f}px, principal_point=[{principal_point[0]:.1f}, {principal_point[1]:.1f}]")
    
    def run_complete_pipeline(self):
        """Run the complete bundle adjustment pipeline with normalization"""
        print("="*60)
        if self.debug_mode:
            print(f"WORKING BUNDLE ADJUSTMENT PIPELINE (DEBUG MODE - {self.max_debug_images} images)")
        else:
            print("WORKING BUNDLE ADJUSTMENT PIPELINE")
        print("="*60)
        
        # Load input data
        self.load_input_data()
        
        # Force GPS initialization for better results
        print("Using GPS-based camera initialization...")
        self._initialize_cameras_from_gps()
        
        # Fix camera intrinsics for actual image resolution
        self._fix_camera_intrinsics()
        
        # Normalize coordinate system
        self._normalize_coordinates()
        
        # Triangulate initial 3D points
        self.triangulate_initial_points()
        
        if not self.points_3d:
            raise ValueError("No 3D points triangulated! Check feature matches.")
        
        # Calculate initial reprojection errors
        initial_errors = self.calculate_reprojection_errors()
        valid_initial_errors = initial_errors[np.isfinite(initial_errors)]
        
        if len(valid_initial_errors) > 0:
            self.stats['initial_reprojection_error'] = np.mean(valid_initial_errors)
            print(f"Initial reprojection error: {self.stats['initial_reprojection_error']:.3f} pixels")
        else:
            print("WARNING: No valid initial reprojection errors")
            self.stats['initial_reprojection_error'] = float('nan')
        
        # Run optimization if errors are reasonable
        if len(valid_initial_errors) > 0 and np.mean(valid_initial_errors) < 100:
            print("\nRunning bundle adjustment optimization...")
            
            # Conservative parameters for normalized coordinates
            self.ba_params.update({
                'max_iterations': 50,
                'robust_kernel': 'huber',
                'robust_threshold': 2.0,  # Smaller threshold for normalized coordinates
                'fix_first_camera': True,
                'optimize_intrinsics': False
            })
            
            try:
                optimization_result = self.optimize_bundle_adjustment()
                
                # Denormalize coordinates back to original scale
                self._denormalize_coordinates()
                
                # Update final statistics
                self.stats['final_cameras'] = len(self.cameras)
                self.stats['final_points'] = len(self.points_3d)
                self.stats['final_observations'] = len(self.observations)
                
                # Save results
                self._save_results(optimization_result)
                
                print(f"\n🎉 BUNDLE ADJUSTMENT SUCCESS!")
                print(f"- Final RMSE: {self.stats['final_reprojection_error']:.3f} pixels")
                print(f"- Converged: {'Yes' if optimization_result.success else 'No'}")
                print(f"- Iterations: {optimization_result.nfev}")
                
                # Export for dense reconstruction
                dense_input = self.export_for_dense_reconstruction()
                print(f"\n✅ Results saved to: {dense_input}")
                
                return self.stats
                
            except Exception as e:
                print(f"Optimization failed: {e}")
                # Still denormalize coordinates
                self._denormalize_coordinates()
                raise
        else:
            print(f"❌ Reprojection errors too high for optimization: {np.mean(valid_initial_errors):.1f} pixels")
            # Denormalize coordinates
            self._denormalize_coordinates()
            raise ValueError("Initial reprojection errors too high")

def main():
    """Test the working bundle adjustment"""
    
    # Configuration
    feature_matching_dir = "feature_matching"
    metadata_csv = "image_metadata_with_xmp_corrected.csv"
    output_dir = "bundle_adjustment_results"
    
    print("="*60)
    print("WORKING BUNDLE ADJUSTMENT TEST")
    print("="*60)
    
    try:
        # Initialize working pipeline
        pipeline = WorkingBundleAdjustmentPipeline(
            feature_matching_dir=feature_matching_dir,
            metadata_csv=metadata_csv,
            output_dir=output_dir,
            debug_mode=True,
            max_debug_images=10
        )
        
        # Run complete pipeline
        stats = pipeline.run_complete_pipeline()
        
        print(f"\n🎉 BUNDLE ADJUSTMENT COMPLETE!")
        print(f"Final statistics:")
        print(f"- Cameras: {stats['final_cameras']}")
        print(f"- 3D Points: {stats['final_points']}")
        print(f"- Observations: {stats['final_observations']}")
        print(f"- Final RMSE: {stats['final_reprojection_error']:.3f} pixels")
        
        return 0
        
    except Exception as e:
        print(f"❌ Pipeline failed: {e}")
        import traceback
        traceback.print_exc()
        return 1

if __name__ == "__main__":
    exit(main())
