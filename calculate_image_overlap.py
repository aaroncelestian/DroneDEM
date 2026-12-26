#!/usr/bin/env python3
"""
Calculate Image Overlap Percentage for Drone Survey
Analyzes image spacing and camera parameters to determine overlap percentages
"""

import pandas as pd
import numpy as np
from math import radians, cos, sin, asin, sqrt, atan2, degrees
import matplotlib_config  # noqa: F401
import matplotlib.pyplot as plt
from pathlib import Path

class ImageOverlapCalculator:
    """Calculate image overlap percentages for drone surveys"""
    
    def __init__(self, metadata_csv):
        """
        Initialize overlap calculator
        
        Parameters:
        -----------
        metadata_csv : str
            Path to CSV file containing image metadata with GPS coordinates
        """
        self.metadata_csv = metadata_csv
        self.df = None
        self.camera_params = {
            'focal_length_mm': 6.72,  # DJI Mini 4 Pro
            'sensor_width_mm': 9.7,   # 1/1.3" sensor
            'sensor_height_mm': 9.7 * 2268 / 4032,  # part of the sensor used at 16:9
            'image_width_px': 4032,
            'image_height_px': 2268   # this survey was shot 16:9, not 4:3
        }
        
    def load_data(self):
        """Load and prepare metadata"""
        print("Loading metadata...")
        self.df = pd.read_csv(self.metadata_csv)
        
        # Filter valid GPS data
        self.df = self.df.dropna(subset=['latitude', 'longitude']).copy()
        
        # Filter nadir images if gimbal pitch data available
        if 'gimbal_pitch_degree' in self.df.columns:
            nadir_mask = (self.df['gimbal_pitch_degree'] >= -95) & (self.df['gimbal_pitch_degree'] <= -85)
            self.df = self.df[nadir_mask].copy()
            print(f"Filtered to {len(self.df)} nadir images (gimbal pitch -95° to -85°)")
        elif 'nadir_image' in self.df.columns:
            self.df = self.df[self.df['nadir_image'] == True].copy()
            print(f"Filtered to {len(self.df)} nadir images")
        
        # Height above the takeoff point, as recorded by the drone. The lowest camera
        # altitude is not ground level, so it is only used when nothing better exists.
        if 'relative_altitude' in self.df.columns and self.df['relative_altitude'].notna().any():
            self.df['altitude_agl'] = self.df['relative_altitude']
        elif 'altitude_agl' not in self.df.columns and 'altitude' in self.df.columns:
            print("Warning: no relative altitude; heights are measured from the lowest photo")
            self.df['altitude_agl'] = self.df['altitude'] - self.df['altitude'].min()
        if 'altitude_agl' in self.df.columns:
            avg_altitude = self.df['altitude_agl'].mean()
            print(f"Average flight height: {avg_altitude:.1f}m AGL")
        
        print(f"Loaded {len(self.df)} images for overlap analysis")
        return self.df
    
    def haversine_distance(self, lat1, lon1, lat2, lon2):
        """Calculate distance between two GPS coordinates in meters"""
        R = 6371000  # Earth radius in meters
        
        lat1, lon1, lat2, lon2 = map(radians, [lat1, lon1, lat2, lon2])
        dlat = lat2 - lat1
        dlon = lon2 - lon1
        
        a = sin(dlat/2)**2 + cos(lat1) * cos(lat2) * sin(dlon/2)**2
        c = 2 * asin(sqrt(a))
        
        return R * c
    
    def calculate_ground_footprint(self, altitude_agl):
        """
        Calculate ground footprint dimensions for given altitude
        
        Parameters:
        -----------
        altitude_agl : float
            Altitude above ground level in meters
            
        Returns:
        --------
        tuple : (width_m, height_m) ground footprint in meters
        """
        # Calculate ground sample distance (GSD)
        gsd = (altitude_agl * self.camera_params['sensor_width_mm']) / (
            self.camera_params['focal_length_mm'] * self.camera_params['image_width_px'])
        
        # Ground footprint dimensions
        footprint_width = gsd * self.camera_params['image_width_px']
        footprint_height = gsd * self.camera_params['image_height_px']
        
        return footprint_width, footprint_height, gsd
    
    def calculate_overlap_between_images(self, idx1, idx2):
        """
        Calculate overlap percentage between two consecutive images
        
        Parameters:
        -----------
        idx1, idx2 : int
            Indices of images in dataframe
            
        Returns:
        --------
        dict : Overlap information including forward and side overlap percentages
        """
        img1 = self.df.iloc[idx1]
        img2 = self.df.iloc[idx2]
        
        # Calculate distance between image centers
        distance = self.haversine_distance(
            img1['latitude'], img1['longitude'],
            img2['latitude'], img2['longitude']
        )
        
        # Use average altitude for footprint calculation
        avg_altitude = (img1.get('altitude_agl', 50) + img2.get('altitude_agl', 50)) / 2
        footprint_width, footprint_height, gsd = self.calculate_ground_footprint(avg_altitude)
        
        # Calculate bearing between images
        lat1, lon1 = radians(img1['latitude']), radians(img1['longitude'])
        lat2, lon2 = radians(img2['latitude']), radians(img2['longitude'])
        
        dlon = lon2 - lon1
        bearing = atan2(sin(dlon) * cos(lat2),
                       cos(lat1) * sin(lat2) - sin(lat1) * cos(lat2) * cos(dlon))
        bearing = degrees(bearing)
        
        # Determine if this is forward or side overlap based on flight direction
        # Assume forward overlap if distance is less than 1.5x footprint diagonal
        footprint_diagonal = sqrt(footprint_width**2 + footprint_height**2)
        
        if distance < footprint_diagonal * 1.5:
            # Forward overlap calculation
            overlap_distance = footprint_height - distance
            forward_overlap = max(0, (overlap_distance / footprint_height) * 100)
            side_overlap = 0
        else:
            # Side overlap calculation (between flight lines)
            overlap_distance = footprint_width - distance
            side_overlap = max(0, (overlap_distance / footprint_width) * 100)
            forward_overlap = 0
        
        return {
            'distance_m': distance,
            'footprint_width_m': footprint_width,
            'footprint_height_m': footprint_height,
            'gsd_m': gsd,
            'bearing_deg': bearing,
            'forward_overlap_pct': forward_overlap,
            'side_overlap_pct': side_overlap,
            'altitude_agl_m': avg_altitude
        }
    
    def analyze_survey_overlap(self):
        """
        Analyze overlap patterns across the entire survey
        
        Returns:
        --------
        dict : Comprehensive overlap analysis results
        """
        if self.df is None:
            self.load_data()
        
        print("Analyzing image overlap patterns...")
        
        # Sort by acquisition order (use index as proxy if no timestamp)
        self.df = self.df.sort_index()
        
        overlaps = []
        forward_overlaps = []
        side_overlaps = []
        distances = []
        
        # Calculate overlap for consecutive image pairs
        for i in range(len(self.df) - 1):
            overlap_info = self.calculate_overlap_between_images(i, i + 1)
            overlaps.append(overlap_info)
            
            if overlap_info['forward_overlap_pct'] > 0:
                forward_overlaps.append(overlap_info['forward_overlap_pct'])
            if overlap_info['side_overlap_pct'] > 0:
                side_overlaps.append(overlap_info['side_overlap_pct'])
            
            distances.append(overlap_info['distance_m'])
        
        # Calculate statistics
        all_overlaps = forward_overlaps + side_overlaps
        
        results = {
            'total_image_pairs': len(overlaps),
            'forward_overlap_pairs': len(forward_overlaps),
            'side_overlap_pairs': len(side_overlaps),
            'average_overlap_pct': np.mean(all_overlaps) if all_overlaps else 0,
            'median_overlap_pct': np.median(all_overlaps) if all_overlaps else 0,
            'min_overlap_pct': np.min(all_overlaps) if all_overlaps else 0,
            'max_overlap_pct': np.max(all_overlaps) if all_overlaps else 0,
            'std_overlap_pct': np.std(all_overlaps) if all_overlaps else 0,
            'average_forward_overlap_pct': np.mean(forward_overlaps) if forward_overlaps else 0,
            'average_side_overlap_pct': np.mean(side_overlaps) if side_overlaps else 0,
            'average_distance_m': np.mean(distances),
            'median_distance_m': np.median(distances),
            'average_gsd_m': overlaps[0]['gsd_m'] if overlaps else 0,
            'average_footprint_width_m': overlaps[0]['footprint_width_m'] if overlaps else 0,
            'average_footprint_height_m': overlaps[0]['footprint_height_m'] if overlaps else 0,
            'average_altitude_agl_m': overlaps[0]['altitude_agl_m'] if overlaps else 0,
            'overlap_details': overlaps
        }
        
        return results
    
    def create_overlap_visualization(self, results, output_dir="overlap_analysis"):
        """Create visualization plots for overlap analysis"""
        Path(output_dir).mkdir(exist_ok=True)
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('Drone Survey Image Overlap Analysis', fontsize=16, fontweight='bold')
        
        # Extract overlap data
        forward_overlaps = [d['forward_overlap_pct'] for d in results['overlap_details'] 
                           if d['forward_overlap_pct'] > 0]
        side_overlaps = [d['side_overlap_pct'] for d in results['overlap_details'] 
                        if d['side_overlap_pct'] > 0]
        distances = [d['distance_m'] for d in results['overlap_details']]
        
        # Plot 1: Overlap distribution
        ax1 = axes[0, 0]
        all_overlaps = forward_overlaps + side_overlaps
        if all_overlaps:
            ax1.hist(all_overlaps, bins=20, alpha=0.7, edgecolor='black')
            ax1.axvline(results['average_overlap_pct'], color='red', linestyle='--',
                       label=f'Mean: {results["average_overlap_pct"]:.1f}%')
            ax1.set_xlabel('Overlap Percentage (%)')
            ax1.set_ylabel('Frequency')
            ax1.set_title('Image Overlap Distribution')
            ax1.legend()
            ax1.grid(True, alpha=0.3)
        
        # Plot 2: Forward vs Side overlap
        ax2 = axes[0, 1]
        if forward_overlaps and side_overlaps:
            ax2.boxplot([forward_overlaps, side_overlaps], 
                       tick_labels=['Forward Overlap', 'Side Overlap'])
            ax2.set_ylabel('Overlap Percentage (%)')
            ax2.set_title('Forward vs Side Overlap Comparison')
            ax2.grid(True, alpha=0.3)
        elif forward_overlaps:
            ax2.boxplot([forward_overlaps], tick_labels=['Forward Overlap'])
            ax2.set_ylabel('Overlap Percentage (%)')
            ax2.set_title('Forward Overlap Distribution')
            ax2.grid(True, alpha=0.3)
        
        # Plot 3: Distance between images
        ax3 = axes[1, 0]
        if distances:
            ax3.hist(distances, bins=20, alpha=0.7, edgecolor='black')
            ax3.axvline(results['average_distance_m'], color='red', linestyle='--',
                       label=f'Mean: {results["average_distance_m"]:.1f}m')
            ax3.set_xlabel('Distance Between Images (m)')
            ax3.set_ylabel('Frequency')
            ax3.set_title('Image Spacing Distribution')
            ax3.legend()
            ax3.grid(True, alpha=0.3)
        
        # Plot 4: Survey statistics table
        ax4 = axes[1, 1]
        ax4.axis('off')
        
        stats_data = [
            ['Total Images', f"{len(self.df)}"],
            ['Average Overlap', f"{results['average_overlap_pct']:.1f}%"],
            ['Forward Overlap', f"{results['average_forward_overlap_pct']:.1f}%"],
            ['Side Overlap', f"{results['average_side_overlap_pct']:.1f}%"],
            ['Average Distance', f"{results['average_distance_m']:.1f}m"],
            ['Ground Sample Distance', f"{results['average_gsd_m']:.3f}m/pixel"],
            ['Image Footprint', f"{results['average_footprint_width_m']:.1f}m × {results['average_footprint_height_m']:.1f}m"],
            ['Flight Height', f"{results['average_altitude_agl_m']:.1f}m AGL"]
        ]
        
        table = ax4.table(cellText=stats_data, colLabels=['Parameter', 'Value'],
                         cellLoc='left', loc='center', bbox=[0, 0, 1, 1])
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1, 1.5)
        ax4.set_title('Survey Statistics', pad=20)
        
        plt.tight_layout()
        plt.savefig(f"{output_dir}/image_overlap_analysis.png", dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Overlap visualization saved to: {output_dir}/image_overlap_analysis.png")
    
    def generate_overlap_report(self, results, output_dir="overlap_analysis"):
        """Generate detailed overlap analysis report"""
        Path(output_dir).mkdir(exist_ok=True)
        
        report_path = f"{output_dir}/image_overlap_report.txt"
        
        with open(report_path, 'w') as f:
            f.write("DRONE SURVEY IMAGE OVERLAP ANALYSIS REPORT\n")
            f.write("=" * 55 + "\n\n")
            
            f.write("SURVEY OVERVIEW\n")
            f.write("-" * 20 + "\n")
            f.write(f"Total images analyzed: {len(self.df)}\n")
            f.write(f"Image pairs evaluated: {results['total_image_pairs']}\n")
            f.write(f"Forward overlap pairs: {results['forward_overlap_pairs']}\n")
            f.write(f"Side overlap pairs: {results['side_overlap_pairs']}\n\n")
            
            f.write("OVERLAP STATISTICS\n")
            f.write("-" * 20 + "\n")
            f.write(f"Average overall overlap: {results['average_overlap_pct']:.1f}%\n")
            f.write(f"Median overlap: {results['median_overlap_pct']:.1f}%\n")
            f.write(f"Minimum overlap: {results['min_overlap_pct']:.1f}%\n")
            f.write(f"Maximum overlap: {results['max_overlap_pct']:.1f}%\n")
            f.write(f"Standard deviation: {results['std_overlap_pct']:.1f}%\n\n")
            
            f.write("OVERLAP BY TYPE\n")
            f.write("-" * 20 + "\n")
            f.write(f"Average forward overlap: {results['average_forward_overlap_pct']:.1f}%\n")
            f.write(f"Average side overlap: {results['average_side_overlap_pct']:.1f}%\n\n")
            
            f.write("SURVEY PARAMETERS\n")
            f.write("-" * 20 + "\n")
            f.write(f"Average flight height: {results['average_altitude_agl_m']:.1f}m AGL\n")
            f.write(f"Ground sample distance: {results['average_gsd_m']:.3f}m/pixel\n")
            f.write(f"Image footprint: {results['average_footprint_width_m']:.1f}m × {results['average_footprint_height_m']:.1f}m\n")
            f.write(f"Average image spacing: {results['average_distance_m']:.1f}m\n")
            f.write(f"Median image spacing: {results['median_distance_m']:.1f}m\n\n")
            
            f.write("PHOTOGRAMMETRY ASSESSMENT\n")
            f.write("-" * 30 + "\n")
            
            # Quality assessment
            if results['average_overlap_pct'] >= 80:
                f.write("✓ Excellent: High overlap suitable for dense reconstruction\n")
            elif results['average_overlap_pct'] >= 60:
                f.write("✓ Good: Adequate overlap for photogrammetry\n")
            elif results['average_overlap_pct'] >= 40:
                f.write("⚠ Fair: Marginal overlap, may affect reconstruction quality\n")
            else:
                f.write("⚠ Poor: Low overlap may cause reconstruction failures\n")
            
            if results['std_overlap_pct'] < 10:
                f.write("✓ Consistent: Low variation in overlap percentages\n")
            else:
                f.write("⚠ Variable: High variation in overlap percentages\n")
            
            f.write(f"\nReport generated: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        
        print(f"Overlap report saved to: {report_path}")


def main():
    """Command line interface for overlap calculator"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Calculate image overlap percentages for drone survey')
    parser.add_argument('metadata_csv', help='Path to CSV file containing image metadata')
    parser.add_argument('--output-dir', default='overlap_analysis', 
                       help='Output directory for analysis results')
    
    args = parser.parse_args()
    
    try:
        # Initialize calculator
        calculator = ImageOverlapCalculator(args.metadata_csv)
        
        # Analyze overlap
        results = calculator.analyze_survey_overlap()
        
        # Create visualizations
        calculator.create_overlap_visualization(results, args.output_dir)
        
        # Generate report
        calculator.generate_overlap_report(results, args.output_dir)
        
        # Print summary
        print("\n" + "="*50)
        print("IMAGE OVERLAP ANALYSIS SUMMARY")
        print("="*50)
        print(f"Total images: {len(calculator.df)}")
        print(f"Average overlap: {results['average_overlap_pct']:.1f}%")
        print(f"Forward overlap: {results['average_forward_overlap_pct']:.1f}%")
        print(f"Side overlap: {results['average_side_overlap_pct']:.1f}%")
        print(f"Image spacing: {results['average_distance_m']:.1f}m")
        print(f"Ground sample distance: {results['average_gsd_m']:.3f}m/pixel")
        print(f"Flight height: {results['average_altitude_agl_m']:.1f}m AGL")
        
    except Exception as e:
        print(f"Error during overlap analysis: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
