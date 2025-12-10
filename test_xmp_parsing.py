#!/usr/bin/env python3
"""
Test script to debug XMP parsing from DJI DNG files
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent))

from dng_metadata_extractor import DroneMetadataExtractor

def test_single_file():
    """Test XMP parsing on a single DNG file"""
    
    # Test with one DNG file
    test_file = "/Users/aaroncelestian/Library/CloudStorage/Dropbox/Data/Drone/DJI_002/DJI_20250910094114_0393_D.DNG"
    
    print(f"Testing XMP parsing on: {test_file}")
    
    # Initialize extractor
    extractor = DroneMetadataExtractor(
        image_directory="/Users/aaroncelestian/Library/CloudStorage/Dropbox/Data/Drone/DJI_002",
        output_csv="test_metadata.csv"
    )
    
    # Test single image processing
    try:
        metadata = extractor.process_single_image(test_file)
        print(f"\nExtracted metadata keys: {list(metadata.keys()) if metadata else 'None'}")
        
        if metadata:
            # Print XMP-related fields
            xmp_fields = [k for k in metadata.keys() if any(x in k.lower() for x in ['gimbal', 'flight', 'altitude', 'yaw', 'pitch', 'roll'])]
            print(f"\nXMP/Drone fields found: {xmp_fields}")
            
            for field in xmp_fields:
                print(f"  {field}: {metadata[field]}")
                
        return metadata
        
    except Exception as e:
        print(f"Error processing single file: {e}")
        import traceback
        traceback.print_exc()
        return None

if __name__ == "__main__":
    test_single_file()
