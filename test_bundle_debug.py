#!/usr/bin/env python3
"""
Test script for debugging bundle adjustment with small image subset
"""

import sys
from pathlib import Path
from bundle_adjustment_pipeline import BundleAdjustmentPipeline

def main():
    """Run bundle adjustment in debug mode with small subset"""
    
    # Configuration - adjust these paths as needed
    feature_matching_dir = "feature_matching"
    metadata_csv = "image_metadata_with_xmp_corrected.csv"  # Complete metadata with camera parameters
    output_dir = "bundle_adjustment_debug"
    
    print("="*60)
    print("BUNDLE ADJUSTMENT DEBUG TEST")
    print("="*60)
    print(f"Feature matching directory: {feature_matching_dir}")
    print(f"Metadata CSV: {metadata_csv}")
    print(f"Output directory: {output_dir}")
    print()
    
    # Check if input files exist
    feature_dir = Path(feature_matching_dir)
    if not feature_dir.exists():
        print(f"ERROR: Feature matching directory not found: {feature_dir}")
        print("Please run feature matching first or adjust the path.")
        return 1
    
    if not Path(metadata_csv).exists():
        print(f"ERROR: Metadata CSV not found: {metadata_csv}")
        print("Please run metadata extraction first or adjust the path.")
        return 1
    
    try:
        # Initialize pipeline in debug mode
        pipeline = BundleAdjustmentPipeline(
            feature_matching_dir=feature_matching_dir,
            metadata_csv=metadata_csv,
            output_dir=output_dir,
            debug_mode=True,  # Enable debug mode
            max_debug_images=15  # Use only 15 images for debugging
        )
        
        # Use conservative optimization parameters for debugging
        pipeline.ba_params.update({
            'max_iterations': 50,           # Fewer iterations
            'robust_kernel': 'huber',       # Use robust kernel
            'robust_threshold': 3.0,        # More lenient threshold
            'fix_first_camera': True,       # Fix first camera
            'optimize_intrinsics': False,   # Don't optimize intrinsics
            'verbose': True                 # Verbose output
        })
        
        # More lenient quality parameters for debugging
        pipeline.quality_params.update({
            'min_track_length': 2,              # Allow shorter tracks
            'max_reprojection_error': 20.0,     # More lenient error threshold
            'min_triangulation_angle': 1.0,     # Smaller angle requirement
            'max_depth_ratio': 50.0             # More lenient depth ratio
        })
        
        print("Starting debug bundle adjustment...")
        
        # Run the pipeline
        stats = pipeline.run_complete_pipeline()
        
        # Print detailed results
        print("\n" + "="*60)
        print("DEBUG BUNDLE ADJUSTMENT RESULTS")
        print("="*60)
        print(f"Images processed: {stats['final_cameras']}")
        print(f"3D points reconstructed: {stats['final_points']}")
        print(f"Total observations: {stats['final_observations']}")
        print(f"Initial RMSE: {stats['initial_reprojection_error']:.3f} pixels")
        print(f"Final RMSE: {stats['final_reprojection_error']:.3f} pixels")
        print(f"Optimization iterations: {stats['optimization_iterations']}")
        print(f"Converged: {'Yes' if stats['convergence_achieved'] else 'No'}")
        
        if stats['convergence_achieved'] and stats['final_reprojection_error'] < 10.0:
            print("\n✅ DEBUG TEST PASSED!")
            print("Bundle adjustment is working with small subset.")
            print("You can now try with more images or investigate specific issues.")
        else:
            print("\n⚠️  DEBUG TEST SHOWS ISSUES:")
            if not stats['convergence_achieved']:
                print("- Optimization did not converge")
            if stats['final_reprojection_error'] >= 10.0:
                print(f"- High reprojection error: {stats['final_reprojection_error']:.3f} pixels")
            print("\nThis indicates fundamental issues with:")
            print("- Feature matching quality")
            print("- Camera initialization")
            print("- Triangulation accuracy")
        
        # Export for dense reconstruction if successful
        if stats['convergence_achieved']:
            dense_input_dir = pipeline.export_for_dense_reconstruction()
            print(f"\nDebug results exported to: {dense_input_dir}")
        
        return 0
        
    except Exception as e:
        print(f"\n❌ DEBUG TEST FAILED: {e}")
        print("\nCommon issues:")
        print("1. No feature matches found - check feature matching results")
        print("2. Invalid camera parameters - check metadata extraction")
        print("3. Numerical instability - try different robust kernel settings")
        print("4. Insufficient overlap - ensure images have good overlap")
        
        import traceback
        print(f"\nFull error traceback:")
        traceback.print_exc()
        
        return 1

if __name__ == "__main__":
    sys.exit(main())
