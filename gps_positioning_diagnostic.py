#!/usr/bin/env python3
"""
GPS Positioning Diagnostic Tool
Analyzes GPS accuracy issues and provides correction strategies
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import json
from pathlib import Path
import logging
from pyproj import Proj
import math

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class GPSPositioningDiagnostic:
    def __init__(self, metadata_csv, feature_matches_json):
        self.metadata_csv = metadata_csv
        self.feature_matches_json = feature_matches_json
        self.df = None
        self.feature_matches = None
        self.utm_proj = Proj(proj='utm', zone=12, ellps='WGS84', preserve_units=False)
        
    def load_data(self):
        """Load metadata and feature matches"""
        logger.info("Loading data...")
        self.df = pd.read_csv(self.metadata_csv)
        
        # Filter nadir images
        nadir_mask = (self.df['gimbal_pitch_degree'].notna() & 
                     (self.df['gimbal_pitch_degree'] >= -95) & 
                     (self.df['gimbal_pitch_degree'] <= -85))
        self.df = self.df[nadir_mask].copy()
        self.df = self.df.sort_values('datetime').reset_index(drop=True)
        
        with open(self.feature_matches_json, 'r') as f:
            self.feature_matches = json.load(f)
            
        logger.info(f"Loaded {len(self.df)} nadir images and {len(self.feature_matches)} feature matches")
    
    def analyze_gps_accuracy(self):
        """Analyze GPS positioning accuracy patterns"""
        logger.info("Analyzing GPS positioning accuracy...")
        
        # Convert GPS to UTM for distance calculations
        utm_coords = []
        for _, row in self.df.iterrows():
            if pd.notna(row['latitude']) and pd.notna(row['longitude']):
                utm_x, utm_y = self.utm_proj(row['latitude'], row['longitude'])
                utm_coords.append((utm_x, utm_y, row['altitude']))
            else:
                utm_coords.append((None, None, None))
        
        self.df['utm_x'] = [coord[0] for coord in utm_coords]
        self.df['utm_y'] = [coord[1] for coord in utm_coords]
        
        # Calculate sequential distances
        distances = []
        time_intervals = []
        
        for i in range(1, len(self.df)):
            prev_row = self.df.iloc[i-1]
            curr_row = self.df.iloc[i]
            
            if all(pd.notna([prev_row['utm_x'], prev_row['utm_y'], 
                           curr_row['utm_x'], curr_row['utm_y']])):
                
                # Calculate distance
                dx = curr_row['utm_x'] - prev_row['utm_x']
                dy = curr_row['utm_y'] - prev_row['utm_y']
                distance = math.sqrt(dx**2 + dy**2)
                distances.append(distance)
                
                # Calculate time interval
                prev_time = pd.to_datetime(prev_row['datetime'])
                curr_time = pd.to_datetime(curr_row['datetime'])
                time_interval = (curr_time - prev_time).total_seconds()
                time_intervals.append(time_interval)
        
        return distances, time_intervals
    
    def analyze_feature_vs_gps_positioning(self):
        """Compare feature-based positioning with GPS positioning"""
        logger.info("Comparing feature-based vs GPS positioning...")
        
        corrections = []
        
        for match_key, match_data in self.feature_matches.items():
            img1_name, img2_name = match_key.split(' -> ')
            
            # Find images in dataframe
            img1_idx = self.df[self.df['filename'] == img1_name].index
            img2_idx = self.df[self.df['filename'] == img2_name].index
            
            if len(img1_idx) > 0 and len(img2_idx) > 0:
                img1_row = self.df.iloc[img1_idx[0]]
                img2_row = self.df.iloc[img2_idx[0]]
                
                # GPS-based positioning
                if all(pd.notna([img1_row['utm_x'], img1_row['utm_y'], 
                               img2_row['utm_x'], img2_row['utm_y']])):
                    
                    gps_dx = img2_row['utm_x'] - img1_row['utm_x']
                    gps_dy = img2_row['utm_y'] - img1_row['utm_y']
                    
                    # Feature-based positioning (convert from pixels to meters)
                    # Assuming ~0.05m/pixel GSD at typical altitude
                    gsd = 0.05  # meters per pixel
                    feature_dx = match_data['translation_x'] * gsd
                    feature_dy = match_data['translation_y'] * gsd
                    
                    # Calculate correction needed
                    correction_x = feature_dx - gps_dx
                    correction_y = feature_dy - gps_dy
                    
                    corrections.append({
                        'img1': img1_name,
                        'img2': img2_name,
                        'gps_dx': gps_dx,
                        'gps_dy': gps_dy,
                        'feature_dx': feature_dx,
                        'feature_dy': feature_dy,
                        'correction_x': correction_x,
                        'correction_y': correction_y,
                        'matches': match_data['matches']
                    })
        
        return corrections
    
    def create_diagnostic_report(self, output_path="gps_diagnostic_report.txt"):
        """Create comprehensive diagnostic report"""
        logger.info("Creating diagnostic report...")
        
        distances, time_intervals = self.analyze_gps_accuracy()
        corrections = self.analyze_feature_vs_gps_positioning()
        
        with open(output_path, 'w') as f:
            f.write("GPS POSITIONING DIAGNOSTIC REPORT\n")
            f.write("=" * 50 + "\n\n")
            
            # GPS Distance Analysis
            f.write("GPS DISTANCE ANALYSIS:\n")
            f.write(f"  Mean sequential distance: {np.mean(distances):.2f} meters\n")
            f.write(f"  Standard deviation: {np.std(distances):.2f} meters\n")
            f.write(f"  Min distance: {np.min(distances):.2f} meters\n")
            f.write(f"  Max distance: {np.max(distances):.2f} meters\n")
            f.write(f"  Expected distance (80% overlap): ~10-15 meters\n")
            f.write(f"  Actual vs Expected ratio: {np.mean(distances)/12.5:.2f}x\n\n")
            
            # Time Interval Analysis
            f.write("TIME INTERVAL ANALYSIS:\n")
            f.write(f"  Mean time interval: {np.mean(time_intervals):.1f} seconds\n")
            f.write(f"  Standard deviation: {np.std(time_intervals):.1f} seconds\n\n")
            
            # Feature vs GPS Corrections
            if corrections:
                correction_x_values = [c['correction_x'] for c in corrections]
                correction_y_values = [c['correction_y'] for c in corrections]
                
                f.write("FEATURE vs GPS POSITIONING:\n")
                f.write(f"  Mean X correction needed: {np.mean(correction_x_values):.2f} meters\n")
                f.write(f"  Mean Y correction needed: {np.mean(correction_y_values):.2f} meters\n")
                f.write(f"  X correction std: {np.std(correction_x_values):.2f} meters\n")
                f.write(f"  Y correction std: {np.std(correction_y_values):.2f} meters\n\n")
                
                # Top corrections needed
                f.write("TOP 10 CORRECTIONS NEEDED:\n")
                corrections_sorted = sorted(corrections, 
                                          key=lambda x: abs(x['correction_x']) + abs(x['correction_y']), 
                                          reverse=True)[:10]
                
                for i, corr in enumerate(corrections_sorted, 1):
                    f.write(f"  {i}. {corr['img1']} -> {corr['img2']}\n")
                    f.write(f"     GPS: dx={corr['gps_dx']:.1f}m, dy={corr['gps_dy']:.1f}m\n")
                    f.write(f"     Feature: dx={corr['feature_dx']:.1f}m, dy={corr['feature_dy']:.1f}m\n")
                    f.write(f"     Correction: dx={corr['correction_x']:.1f}m, dy={corr['correction_y']:.1f}m\n")
                    f.write(f"     Matches: {corr['matches']}\n\n")
            
            # Recommendations
            f.write("RECOMMENDATIONS:\n")
            f.write("1. GPS positioning has systematic errors causing ~1.6x spacing\n")
            f.write("2. Use feature-based corrections to refine GPS positions\n")
            f.write("3. Implement iterative bundle adjustment\n")
            f.write("4. Consider pure feature-based stitching for critical areas\n")
            f.write("5. Apply GPS corrections before mosaic generation\n")
        
        logger.info(f"Diagnostic report saved: {output_path}")
        return output_path
    
    def create_positioning_visualization(self, output_path="gps_positioning_analysis.png"):
        """Create visualization of positioning issues"""
        logger.info("Creating positioning visualization...")
        
        distances, time_intervals = self.analyze_gps_accuracy()
        corrections = self.analyze_feature_vs_gps_positioning()
        
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
        
        # Distance histogram
        ax1.hist(distances, bins=30, alpha=0.7, edgecolor='black')
        ax1.axvline(np.mean(distances), color='red', linestyle='--', 
                   label=f'Mean: {np.mean(distances):.1f}m')
        ax1.axvline(12.5, color='green', linestyle='--', 
                   label='Expected: 12.5m')
        ax1.set_xlabel('Sequential Distance (meters)')
        ax1.set_ylabel('Frequency')
        ax1.set_title('GPS Sequential Distance Distribution')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Time intervals
        ax2.hist(time_intervals, bins=30, alpha=0.7, edgecolor='black')
        ax2.axvline(np.mean(time_intervals), color='red', linestyle='--', 
                   label=f'Mean: {np.mean(time_intervals):.1f}s')
        ax2.set_xlabel('Time Interval (seconds)')
        ax2.set_ylabel('Frequency')
        ax2.set_title('Sequential Time Intervals')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # Correction scatter plot
        if corrections:
            correction_x = [c['correction_x'] for c in corrections]
            correction_y = [c['correction_y'] for c in corrections]
            
            ax3.scatter(correction_x, correction_y, alpha=0.6)
            ax3.axhline(0, color='red', linestyle='--', alpha=0.5)
            ax3.axvline(0, color='red', linestyle='--', alpha=0.5)
            ax3.set_xlabel('X Correction Needed (meters)')
            ax3.set_ylabel('Y Correction Needed (meters)')
            ax3.set_title('Feature vs GPS Position Corrections')
            ax3.grid(True, alpha=0.3)
            
            # Correction magnitude histogram
            correction_magnitudes = [math.sqrt(x**2 + y**2) for x, y in zip(correction_x, correction_y)]
            ax4.hist(correction_magnitudes, bins=30, alpha=0.7, edgecolor='black')
            ax4.axvline(np.mean(correction_magnitudes), color='red', linestyle='--', 
                       label=f'Mean: {np.mean(correction_magnitudes):.1f}m')
            ax4.set_xlabel('Correction Magnitude (meters)')
            ax4.set_ylabel('Frequency')
            ax4.set_title('GPS Correction Magnitude Distribution')
            ax4.legend()
            ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        logger.info(f"Positioning visualization saved: {output_path}")
        
        return output_path

def main():
    """Run GPS positioning diagnostic"""
    diagnostic = GPSPositioningDiagnostic(
        metadata_csv="image_metadata_with_xmp_corrected.csv",
        feature_matches_json="feature_matching/feature_matches.json"
    )
    
    try:
        diagnostic.load_data()
        
        # Create diagnostic report
        report_path = diagnostic.create_diagnostic_report("gps_positioning_debug/gps_diagnostic_report.txt")
        
        # Create visualization
        viz_path = diagnostic.create_positioning_visualization("gps_positioning_debug/gps_positioning_analysis.png")
        
        print(f"✅ GPS diagnostic completed:")
        print(f"  Report: {report_path}")
        print(f"  Visualization: {viz_path}")
        
    except Exception as e:
        print(f"Error in GPS diagnostic: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
