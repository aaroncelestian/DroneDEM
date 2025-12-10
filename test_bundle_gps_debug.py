#!/usr/bin/env python3
"""
Test script for debugging bundle adjustment with GPS-based initialization
"""

import sys
from pathlib import Path
from bundle_adjustment_pipeline import BundleAdjustmentPipeline

def main():
    """Run bundle adjustment with GPS-based initialization"""
    
    # Configuration
    feature_matching_dir = "feature_matching"
    metadata_csv = "image_metadata_with_xmp_corrected.csv"
    output_dir = "bundle_adjustment_gps_debug"
    
    print("="*60)
    print("BUNDLE ADJUSTMENT GPS DEBUG TEST")
    print("="*60)
    print(f"Feature matching directory: {feature_matching_dir}")
    print(f"Metadata CSV: {metadata_csv}")
    print(f"Output directory: {output_dir}")
    print()
    
    # Check if input files exist
    feature_dir = Path(feature_matching_dir)
    if not feature_dir.exists():
        print(f"ERROR: Feature matching directory not found: {feature_dir}")
        return 1
    
    if not Path(metadata_csv).exists():
        print(f"ERROR: Metadata CSV not found: {metadata_csv}")
        return 1
    
    try:
        # Initialize pipeline in debug mode
        pipeline = BundleAdjustmentPipeline(
            feature_matching_dir=feature_matching_dir,
            metadata_csv=metadata_csv,
            output_dir=output_dir,
            debug_mode=True,
            max_debug_images=10  # Even smaller subset
        )
        
        # Force GPS-based initialization by modifying the initialization method
        print("Forcing GPS-based camera initialization...")
        
        # Load input data manually
        pipeline.load_input_data()
        
        # Override with GPS initialization
        pipeline._initialize_cameras_from_gps()
        
        # Validate GPS initialization
        pipeline._validate_camera_initialization()
        
        # Triangulate points with GPS cameras
        pipeline.triangulate_initial_points()
        
        if not pipeline.points_3d:
            print("ERROR: No 3D points triangulated with GPS cameras")
            return 1
        
        # Check reprojection errors
        initial_errors = pipeline.calculate_reprojection_errors()
        valid_errors = initial_errors[pipeline.calculate_reprojection_errors() < float('inf')]
        
        if len(valid_errors) > 0:
            print(f"GPS-based reprojection error: {valid_errors.mean():.3f} pixels")
            
            # If errors are reasonable, try optimization
            if valid_errors.mean() < 100:
                print("Reprojection errors reasonable, attempting optimization...")
                
                # Use very conservative parameters
                pipeline.ba_params.update({
                    'max_iterations': 20,
                    'robust_kernel': 'huber',
                    'robust_threshold': 5.0,
                    'fix_first_camera': True,
                    'optimize_intrinsics': False,
                    'verbose': True
                })
                
                # Run optimization
                try:
                    result = pipeline.optimize_bundle_adjustment()
                    
                    print(f"\n✅ GPS-BASED BUNDLE ADJUSTMENT SUCCESS!")
                    print(f"- Cameras: {len(pipeline.cameras)}")
                    print(f"- 3D Points: {len(pipeline.points_3d)}")
                    print(f"- Observations: {len(pipeline.observations)}")
                    print(f"- Final RMSE: {pipeline.stats['final_reprojection_error']:.3f} pixels")
                    print(f"- Converged: {'Yes' if result.success else 'No'}")
                    
                    # Save results
                    pipeline._save_results(result)
                    dense_input_dir = pipeline.export_for_dense_reconstruction()
                    print(f"\nResults exported to: {dense_input_dir}")
                    
                    return 0
                    
                except Exception as e:
                    print(f"Optimization failed: {e}")
                    return 1
            else:
                print(f"Reprojection errors too large ({valid_errors.mean():.1f} pixels)")
                return 1
        else:
            print("ERROR: All GPS-based projections failed")
            return 1
        
    except Exception as e:
        print(f"\n❌ GPS DEBUG TEST FAILED: {e}")
        import traceback
        traceback.print_exc()
        return 1

if __name__ == "__main__":
    sys.exit(main())
