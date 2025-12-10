#!/usr/bin/env python3
"""
Test script for the interactive bucket selection dialog
"""

import sys
from pathlib import Path
from PySide6.QtWidgets import QApplication, QMessageBox

# Add the project directory to the path
sys.path.append(str(Path(__file__).parent))

def test_bucket_selection():
    """Test the bucket selection dialog with a sample image"""
    app = QApplication(sys.argv)
    
    try:
        from gui_dialogs.bucket_selection_dialog import BucketSelectionDialog
        
        # Test with the target image mentioned in the user's request
        test_image = Path(__file__).parent / "assets" / "DJI_20250910081136_0057_D.DNG"
        
        if not test_image.exists():
            # Try alternative locations
            alternative_paths = [
                Path(__file__).parent / "DJI_20250910081136_0057_D.DNG",
                Path.home() / "Desktop" / "DJI_20250910081136_0057_D.DNG",
            ]
            
            for alt_path in alternative_paths:
                if alt_path.exists():
                    test_image = alt_path
                    break
            else:
                QMessageBox.information(None, "Test Image Not Found", 
                                      f"Test image not found at expected locations.\n"
                                      f"Looking for: DJI_20250910081136_0057_D.DNG\n\n"
                                      f"Please place the image in the assets directory or "
                                      f"update the test script with the correct path.")
                return
        
        print(f"Testing bucket selection dialog with image: {test_image}")
        
        # Create and show the dialog
        dialog = BucketSelectionDialog(test_image)
        
        if dialog.exec() == dialog.Accepted:
            bucket_data = dialog.get_bucket_data()
            gsd_result = dialog.calculate_gsd_from_selections()
            
            print(f"\n=== Test Results ===")
            print(f"Selected {len(bucket_data)} buckets")
            
            if gsd_result:
                print(f"Calculated GSD: {gsd_result['median_gsd']:.6f} m/px")
                print(f"GSD values: {[f'{gsd:.6f}' for gsd in gsd_result['gsd_values']]}")
                
                for i, bucket in enumerate(bucket_data):
                    print(f"Bucket {i+1}: center=({bucket['center_x']}, {bucket['center_y']}), "
                          f"radius={bucket['radius_px']}px, diameter={bucket['diameter_px']}px")
            
            QMessageBox.information(None, "Test Completed", 
                                  f"Successfully selected {len(bucket_data)} buckets!\n"
                                  f"GSD: {gsd_result['median_gsd']:.6f} m/px" if gsd_result else "Test completed")
        else:
            print("Dialog was cancelled")
            
    except ImportError as e:
        QMessageBox.critical(None, "Import Error", 
                           f"Could not import bucket selection dialog:\n{str(e)}\n\n"
                           f"Make sure all dependencies are installed.")
    except Exception as e:
        QMessageBox.critical(None, "Test Error", 
                           f"An error occurred during testing:\n{str(e)}")
        print(f"Error: {str(e)}")

if __name__ == "__main__":
    test_bucket_selection()
