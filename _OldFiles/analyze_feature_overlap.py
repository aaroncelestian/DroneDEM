#!/usr/bin/env python3
"""
Analyze Feature Matching Overlap Patterns
Understand why there are gaps instead of proper 50% overlap
"""

import cv2
import numpy as np
import pandas as pd
import json
from pathlib import Path
import logging
from PIL import Image
import matplotlib.pyplot as plt
from typing import List, Tuple, Optional, Dict

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)

class FeatureOverlapAnalyzer:
    """Analyze feature matching patterns to understand overlap issues"""
    
    def __init__(self, metadata_csv: str, image_directory: str, feature_matches_json: str):
        self.metadata_csv = metadata_csv
        self.image_directory = Path(image_directory)
        self.feature_matches_json = feature_matches_json
        
        self.df = None
        self.feature_matches = None
        
    def load_data(self):
        """Load metadata and feature matches"""
        logger.info("Loading data...")
        
        # Load metadata
        self.df = pd.read_csv(self.metadata_csv)
        
        # Filter for nadir images
        if 'gimbal_pitch_degree' in self.df.columns:
            nadir_mask = (self.df['gimbal_pitch_degree'].notna() & 
                         (self.df['gimbal_pitch_degree'] >= -95) & 
                         (self.df['gimbal_pitch_degree'] <= -85))
            self.df = self.df[nadir_mask].copy()
        
        # Sort by timestamp
        if 'timestamp' in self.df.columns:
            self.df = self.df.sort_values('timestamp').reset_index(drop=True)
        
        # Load feature matches
        with open(self.feature_matches_json, 'r') as f:
            self.feature_matches = json.load(f)
        
        logger.info(f"Loaded {len(self.df)} nadir images and {len(self.feature_matches)} feature matches")
    
    def analyze_sequential_overlaps(self, max_images: int = 20):
        """Analyze overlap patterns in sequential images"""
        logger.info(f"Analyzing sequential overlaps for first {max_images} images...")
        
        images_to_analyze = self.df.head(max_images)['filename'].tolist()
        
        overlap_data = []
        
        for i in range(len(images_to_analyze) - 1):
            img1 = images_to_analyze[i]
            img2 = images_to_analyze[i + 1]
            
            # Find feature match
            match_key = self._find_match_key(img1, img2)
            if match_key:
                match_data = self.feature_matches[match_key]
                matches = match_data['matches']
                
                if len(matches) >= 10:
                    # Analyze the feature distribution
                    overlap_info = self._analyze_match_overlap(img1, img2, matches)
                    overlap_data.append({
                        'img1': img1,
                        'img2': img2,
                        'num_matches': len(matches),
                        **overlap_info
                    })
                    
                    logger.info(f"{img1} -> {img2}: {len(matches)} matches, "
                              f"overlap_x: {overlap_info['overlap_x_percent']:.1f}%, "
                              f"overlap_y: {overlap_info['overlap_y_percent']:.1f}%")
        
        return overlap_data
    
    def _find_match_key(self, img1: str, img2: str) -> Optional[str]:
        """Find feature match key for two images"""
        img1_base = img1.replace('.DNG', '')
        img2_base = img2.replace('.DNG', '')
        
        for key, match_data in self.feature_matches.items():
            if ((match_data['image1'] == img1_base and match_data['image2'] == img2_base) or
                (match_data['image2'] == img1_base and match_data['image1'] == img2_base)):
                return key
        return None
    
    def _analyze_match_overlap(self, img1: str, img2: str, matches: List[Dict]) -> Dict:
        """Analyze the spatial distribution of feature matches to estimate overlap"""
        
        # Extract feature points
        pts1 = np.array([[m['pt1'][0], m['pt1'][1]] for m in matches], dtype=np.float32)
        pts2 = np.array([[m['pt2'][0], m['pt2'][1]] for m in matches], dtype=np.float32)
        
        # Get image dimensions (assume standard drone image size)
        img_width, img_height = 4000, 3000  # Typical DJI drone resolution
        
        # Calculate feature distribution bounds
        img1_bounds = {
            'min_x': np.min(pts1[:, 0]),
            'max_x': np.max(pts1[:, 0]),
            'min_y': np.min(pts1[:, 1]),
            'max_y': np.max(pts1[:, 1])
        }
        
        img2_bounds = {
            'min_x': np.min(pts2[:, 0]),
            'max_x': np.max(pts2[:, 0]),
            'min_y': np.min(pts2[:, 1]),
            'max_y': np.max(pts2[:, 1])
        }
        
        # Estimate overlap region size
        overlap_width_img1 = img1_bounds['max_x'] - img1_bounds['min_x']
        overlap_height_img1 = img1_bounds['max_y'] - img1_bounds['min_y']
        
        overlap_width_img2 = img2_bounds['max_x'] - img2_bounds['min_x']
        overlap_height_img2 = img2_bounds['max_y'] - img2_bounds['min_y']
        
        # Calculate overlap percentages (average of both images)
        overlap_x_percent = ((overlap_width_img1 + overlap_width_img2) / 2) / img_width * 100
        overlap_y_percent = ((overlap_height_img1 + overlap_height_img2) / 2) / img_height * 100
        
        # Calculate translation vector
        median_translation = np.median(pts2 - pts1, axis=0)
        
        return {
            'overlap_x_percent': overlap_x_percent,
            'overlap_y_percent': overlap_y_percent,
            'translation_x': median_translation[0],
            'translation_y': median_translation[1],
            'feature_spread_img1': {
                'width': overlap_width_img1,
                'height': overlap_height_img1
            },
            'feature_spread_img2': {
                'width': overlap_width_img2,
                'height': overlap_height_img2
            }
        }
    
    def calculate_expected_overlap_translation(self):
        """Calculate what the translation should be for 50% overlap"""
        
        # Typical drone survey parameters
        img_width, img_height = 4000, 3000
        expected_forward_overlap = 0.8  # 80% forward overlap
        expected_side_overlap = 0.6     # 60% side overlap
        
        # Expected translation for 80% forward overlap
        expected_forward_translation = img_height * (1 - expected_forward_overlap)
        expected_side_translation = img_width * (1 - expected_side_overlap)
        
        logger.info(f"Expected translations for proper overlap:")
        logger.info(f"  Forward (Y): {expected_forward_translation:.0f} pixels (80% overlap)")
        logger.info(f"  Side (X): {expected_side_translation:.0f} pixels (60% overlap)")
        
        return expected_forward_translation, expected_side_translation
    
    def diagnose_overlap_issues(self, overlap_data: List[Dict]):
        """Diagnose why overlaps are incorrect"""
        
        logger.info("\n🔍 OVERLAP DIAGNOSIS")
        logger.info("=" * 50)
        
        # Calculate expected translations
        expected_forward, expected_side = self.calculate_expected_overlap_translation()
        
        # Analyze actual vs expected
        translation_errors = []
        
        for data in overlap_data:
            actual_x = abs(data['translation_x'])
            actual_y = abs(data['translation_y'])
            
            # Determine if this is forward or side overlap
            if actual_y > actual_x:
                # Forward overlap (Y direction)
                expected = expected_forward
                actual = actual_y
                direction = "Forward"
            else:
                # Side overlap (X direction)
                expected = expected_side
                actual = actual_x
                direction = "Side"
            
            error_ratio = actual / expected if expected > 0 else float('inf')
            translation_errors.append({
                'images': f"{data['img1']} -> {data['img2']}",
                'direction': direction,
                'expected': expected,
                'actual': actual,
                'error_ratio': error_ratio,
                'overlap_x': data['overlap_x_percent'],
                'overlap_y': data['overlap_y_percent']
            })
        
        # Sort by error ratio
        translation_errors.sort(key=lambda x: x['error_ratio'], reverse=True)
        
        logger.info("\nTranslation Analysis (sorted by error ratio):")
        for error in translation_errors[:10]:  # Show top 10
            logger.info(f"  {error['images']}")
            logger.info(f"    {error['direction']} - Expected: {error['expected']:.0f}px, "
                       f"Actual: {error['actual']:.0f}px, Ratio: {error['error_ratio']:.2f}x")
            logger.info(f"    Overlap: X={error['overlap_x']:.1f}%, Y={error['overlap_y']:.1f}%")
        
        # Summary statistics
        avg_error_ratio = np.mean([e['error_ratio'] for e in translation_errors])
        logger.info(f"\nAverage error ratio: {avg_error_ratio:.2f}x")
        
        if avg_error_ratio > 2.0:
            logger.warning("⚠️  Translations are 2x+ larger than expected - images too far apart")
        elif avg_error_ratio < 0.5:
            logger.warning("⚠️  Translations are 2x+ smaller than expected - images too close")
        else:
            logger.info("✅ Translation magnitudes are reasonable")


def main():
    """Analyze feature overlap patterns"""
    base_dir = Path("/Users/aaroncelestian/Library/CloudStorage/Dropbox/Python/DroneDEM")
    
    analyzer = FeatureOverlapAnalyzer(
        metadata_csv=str(base_dir / "image_metadata_with_xmp_corrected.csv"),
        image_directory="/Users/aaroncelestian/Library/CloudStorage/Dropbox/Data/Drone/DJI_002",
        feature_matches_json=str(base_dir / "feature_matching/feature_matches.json")
    )
    
    try:
        analyzer.load_data()
        overlap_data = analyzer.analyze_sequential_overlaps(max_images=30)
        analyzer.diagnose_overlap_issues(overlap_data)
        
    except Exception as e:
        print(f"❌ Failed: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
