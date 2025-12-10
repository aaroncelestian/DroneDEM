#!/usr/bin/env python3
"""
Flight Path Visualization and Analysis for Drone Survey Data
Analyzes multiple flights based on temporal gaps and visualizes survey patterns
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
import seaborn as sns
from pathlib import Path
from matplotlib.patches import Rectangle
from scipy.spatial.distance import cdist
from math import radians, cos, sin, atan2, degrees, sqrt

try:
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    CARTOPY_AVAILABLE = True
except ImportError:
    CARTOPY_AVAILABLE = False
    print("Cartopy not available. Install with: pip install cartopy")

# Import mosaic generator
try:
    from image_mosaic_generator import AdvancedImageMosaicGenerator, ImageMosaicGenerator
    MOSAIC_AVAILABLE = True
except ImportError:
    MOSAIC_AVAILABLE = False
    print("Image mosaic generator not available. Check image_mosaic_generator.py")

class FlightPathAnalyzer:
    """
    Analyze and visualize drone flight paths from GPS metadata
    """
    
    def __init__(self, metadata_csv, flight_gap_threshold=30, image_directory=None):
        """
        Initialize flight path analyzer
        
        Parameters:
        -----------
        metadata_csv : str
            Path to CSV file containing image metadata
        flight_gap_threshold : int
            Time gap in seconds to separate individual flights (default: 30s)
        image_directory : str, optional
            Directory containing drone images for mosaic generation
        """
        self.metadata_csv = metadata_csv
        self.flight_gap_threshold = flight_gap_threshold
        self.image_directory = image_directory
        self.df = None
        self.flights = []
        self.mosaic_generator = None
        
        # Camera parameters for ground coverage calculation
        self.camera_params = {
            'focal_length_mm': 6.72,  # DJI Mini 4 Pro
            'sensor_width_mm': 9.6,   # 1/1.3" sensor
            'sensor_height_mm': 7.2,
            'image_width_px': 4032,
            'image_height_px': 3024
        }
        
        # Set plot styling
        plt.style.use('seaborn-v0_8')
        sns.set_palette("husl")
        
    def load_and_clean_data(self):
        """
        Load metadata and clean GPS data
        
        Returns:
        --------
        pd.DataFrame : Cleaned GPS data with timestamps
        """
        print("Loading metadata...")
        self.df = pd.read_csv(self.metadata_csv)
        
        # Filter rows with valid GPS data
        gps_data = self.df.dropna(subset=['latitude', 'longitude']).copy()
        
        if gps_data.empty:
            raise ValueError("No valid GPS coordinates found in metadata!")
        
        print(f"Found GPS data for {len(gps_data)} images")
        
        # Filter out non-nadir images based on gimbal pitch angle
        if 'gimbal_pitch' in gps_data.columns:
            # Check if we have actual gimbal data (not all NaN)
            has_gimbal_data = gps_data['gimbal_pitch'].notna().any()
            if has_gimbal_data:
                initial_count = len(gps_data)
                # Filter for nadir images (gimbal pitch around -90 degrees)
                # Allow for small tolerance (±5 degrees) to account for measurement variations
                nadir_mask = (gps_data['gimbal_pitch'].notna() & 
                             (gps_data['gimbal_pitch'] >= -95) & 
                             (gps_data['gimbal_pitch'] <= -85))
                gps_data = gps_data[nadir_mask].copy()
                filtered_count = initial_count - len(gps_data)
                print(f"Gimbal filtering - Excluded {filtered_count} non-nadir images")
                print(f"Remaining nadir images: {len(gps_data)}")
                
                if gps_data.empty:
                    print("Warning: No nadir images found after gimbal filtering - proceeding with all images")
                    gps_data = self.df.dropna(subset=['latitude', 'longitude']).copy()
            else:
                print("Info: Gimbal pitch data is empty - assuming all images are nadir (typical for DJI survey missions)")
        else:
            print("Info: No gimbal_pitch column found - assuming all images are nadir (typical for DJI survey missions)")
        
        # Parse datetime information
        gps_data = self._parse_timestamps(gps_data)
        
        # Sort by timestamp
        gps_data = gps_data.sort_values('timestamp').reset_index(drop=True)
        
        # Debug: Check timestamp parsing
        print(f"Timestamp parsing - Valid timestamps: {gps_data['timestamp'].notna().sum()}/{len(gps_data)}")
        if len(gps_data) > 0:
            print(f"First timestamp: {gps_data['timestamp'].iloc[0]}")
            print(f"Last timestamp: {gps_data['timestamp'].iloc[-1]}")
        
        # Calculate time differences between consecutive images
        gps_data['time_diff'] = gps_data['timestamp'].diff().dt.total_seconds()
        
        # Calculate ground speed (if available)
        if 'utm_x' in gps_data.columns and 'utm_y' in gps_data.columns:
            gps_data = self._calculate_ground_speed(gps_data)
        
        # Use AGL altitude if available, otherwise calculate it from MSL
        if 'altitude_agl' not in gps_data.columns and 'altitude' in gps_data.columns:
            if not gps_data['altitude'].isna().all():
                ground_elevation = gps_data['altitude'].min()
                gps_data['altitude_agl'] = gps_data['altitude'] - ground_elevation
                print(f"Calculated AGL altitude - Ground elevation: {ground_elevation:.1f}m MSL")
                print(f"Flight height range: {gps_data['altitude_agl'].min():.1f}m to {gps_data['altitude_agl'].max():.1f}m AGL")
        
        self.df = gps_data
        return gps_data
    
    def _parse_timestamps(self, df):
        """
        Parse various timestamp formats from EXIF data
        
        Parameters:
        -----------
        df : pd.DataFrame
            DataFrame with timestamp columns
            
        Returns:
        --------
        pd.DataFrame : DataFrame with parsed timestamp column
        """
        timestamp_col = None
        
        # Try different timestamp columns
        for col in ['datetime', 'DateTime', 'gps_date', 'DateTimeOriginal']:
            if col in df.columns:
                timestamp_col = col
                break
        
        if timestamp_col is None:
            # Use filename timestamp if available (common in drone images)
            if 'filename' in df.columns:
                print("No EXIF timestamp found, attempting to extract from filename...")
                df['timestamp'] = pd.to_datetime(df.index)  # Fallback to index
            else:
                raise ValueError("No timestamp information found!")
        else:
            # Parse the timestamp - handle EXIF format (YYYY:MM:DD HH:MM:SS)
            df['timestamp'] = pd.to_datetime(df[timestamp_col].str.replace(':', '-', n=2), errors='coerce')
        
        # Remove rows with invalid timestamps
        original_count = len(df)
        df = df.dropna(subset=['timestamp'])
        final_count = len(df)
        
        print(f"Timestamp filtering: {original_count} → {final_count} images ({original_count - final_count} removed)")
        
        return df
    
    def _calculate_ground_speed(self, df):
        """
        Calculate ground speed between consecutive images
        
        Parameters:
        -----------
        df : pd.DataFrame
            DataFrame with UTM coordinates and timestamps
            
        Returns:
        --------
        pd.DataFrame : DataFrame with ground speed calculations
        """
        # Calculate distance between consecutive points
        df['dx'] = df['utm_x'].diff()
        df['dy'] = df['utm_y'].diff()
        df['distance_m'] = np.sqrt(df['dx']**2 + df['dy']**2)
        
        # Calculate ground speed (m/s)
        df['ground_speed_ms'] = df['distance_m'] / df['time_diff']
        df['ground_speed_kmh'] = df['ground_speed_ms'] * 3.6
        
        return df
    
    def identify_flights(self):
        """
        Identify individual flights based on temporal gaps
        
        Returns:
        --------
        list : List of flight DataFrames
        """
        if self.df is None:
            self.load_and_clean_data()
        
        print(f"Identifying flights with gap threshold: {self.flight_gap_threshold}s")
        
        # Debug: Check time differences
        time_diffs = self.df['time_diff'].dropna()
        if len(time_diffs) > 0:
            print(f"Time differences - Min: {time_diffs.min():.1f}s, Max: {time_diffs.max():.1f}s, Mean: {time_diffs.mean():.1f}s")
            gaps_over_threshold = (time_diffs > self.flight_gap_threshold).sum()
            print(f"Number of gaps > {self.flight_gap_threshold}s: {gaps_over_threshold}")
        
        # Find flight boundaries based on time gaps
        # Handle NaN values in time_diff (first row will be NaN)
        flight_breaks = self.df['time_diff'].fillna(0) > self.flight_gap_threshold
        flight_numbers = flight_breaks.cumsum()
        
        # Group by flight
        flights = []
        max_flight_num = int(flight_numbers.max()) if not flight_numbers.empty else 0
        for flight_num in range(max_flight_num + 1):
            flight_data = self.df[flight_numbers == flight_num].copy()
            # Include flights with at least 1 image (changed from >1 to >=1)
            if len(flight_data) >= 1:
                flight_data['flight_number'] = flight_num + 1
                flights.append(flight_data)
        
        self.flights = flights
        
        print(f"Identified {len(flights)} separate flights:")
        for i, flight in enumerate(flights):
            duration = (flight['timestamp'].max() - flight['timestamp'].min()).total_seconds()
            print(f"  Flight {i+1}: {len(flight)} images, {duration/60:.1f} minutes")
        
        return flights
    
    def create_comprehensive_plots(self, output_dir="flight_analysis", create_mosaic=False):
        """
        Create comprehensive flight path visualizations
        
        Parameters:
        -----------
        output_dir : str
            Directory to save output plots
        create_mosaic : bool
            Whether to create mosaic overlay visualizations
        """
        if not self.flights:
            self.identify_flights()
        
        # Create output directory
        Path(output_dir).mkdir(exist_ok=True)
        
        # 1. Overview map with all flights
        self._plot_flight_overview(output_dir)
        
        # 2. Individual flight details
        self._plot_individual_flights(output_dir)
        
        # 3. Temporal analysis
        self._plot_temporal_analysis(output_dir)
        
        # 4. Survey patterns
        self._plot_survey_patterns(output_dir)
        
        # 5. GPS quality assessment
        self._plot_gps_quality(output_dir)
        
        # 6. Ground coverage analysis with rectangles and heatmap
        self._plot_ground_coverage_rectangles(output_dir)
        
        # 7. Mosaic visualizations (if requested and available)
        if create_mosaic and MOSAIC_AVAILABLE and self.image_directory:
            self._create_mosaic_visualizations(output_dir)
        elif create_mosaic and not MOSAIC_AVAILABLE:
            print("Warning: Mosaic generation not available - missing dependencies")
        elif create_mosaic and not self.image_directory:
            print("Warning: Mosaic generation requires image directory path")
        
        print(f"\nAll plots saved to: {output_dir}/")
    
    def _plot_flight_overview(self, output_dir):
        """Create overview plot of all flights"""
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('Drone Survey Flight Path Overview', fontsize=16, fontweight='bold')
        
        # Plot 1: GPS coordinates (lat/lon)
        ax1 = axes[0, 0]
        colors = plt.cm.tab10(np.linspace(0, 1, len(self.flights)))
        
        for i, flight in enumerate(self.flights):
            ax1.plot(flight['longitude'], flight['latitude'], 
                    'o-', color=colors[i], markersize=3, linewidth=1,
                    label=f'Flight {flight["flight_number"].iloc[0]}', alpha=0.8)
            
            # Mark start and end points
            ax1.plot(flight['longitude'].iloc[0], flight['latitude'].iloc[0], 
                    's', color=colors[i], markersize=8, label='_nolegend_')
            ax1.plot(flight['longitude'].iloc[-1], flight['latitude'].iloc[-1], 
                    '^', color=colors[i], markersize=8, label='_nolegend_')
        
        ax1.set_xlabel('Longitude (°)')
        ax1.set_ylabel('Latitude (°)')
        ax1.set_title('Flight Paths (Geographic Coordinates)')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        ax1.axis('equal')
        
        # Plot 2: UTM coordinates (if available)
        ax2 = axes[0, 1]
        if 'utm_x' in self.df.columns:
            for i, flight in enumerate(self.flights):
                ax2.plot(flight['utm_x'], flight['utm_y'], 
                        'o-', color=colors[i], markersize=3, linewidth=1,
                        label=f'Flight {flight["flight_number"].iloc[0]}', alpha=0.8)
            
            ax2.set_xlabel('UTM Easting (m)')
            ax2.set_ylabel('UTM Northing (m)')
            ax2.set_title('Flight Paths (UTM Coordinates)')
            ax2.grid(True, alpha=0.3)
            ax2.axis('equal')
        else:
            ax2.text(0.5, 0.5, 'UTM coordinates not available', 
                    ha='center', va='center', transform=ax2.transAxes)
        
        # Plot 3: Altitude profile
        ax3 = axes[1, 0]
        # Prefer AGL altitude if available, otherwise use MSL altitude
        if 'altitude_agl' in self.df.columns:
            altitude_col = 'altitude_agl'
            altitude_label = 'Altitude AGL (m)'
        elif 'altitude' in self.df.columns:
            altitude_col = 'altitude'
            altitude_label = 'Altitude MSL (m)'
        else:
            altitude_col = 'gps_altitude'
            altitude_label = 'Altitude MSL (m)'
            
        if altitude_col in self.df.columns:
            all_times = []
            all_alts = []
            
            for i, flight in enumerate(self.flights):
                flight_times = (flight['timestamp'] - flight['timestamp'].iloc[0]).dt.total_seconds()
                ax3.plot(flight_times, flight[altitude_col], 
                        'o-', color=colors[i], markersize=3, linewidth=1,
                        label=f'Flight {flight["flight_number"].iloc[0]}')
                
                all_times.extend(flight_times)
                all_alts.extend(flight[altitude_col])
            
            ax3.set_xlabel('Time (seconds from flight start)')
            ax3.set_ylabel(altitude_label)
            ax3.set_title('Altitude Profiles')
            ax3.grid(True, alpha=0.3)
            ax3.legend()
        else:
            ax3.text(0.5, 0.5, 'Altitude data not available', 
                    ha='center', va='center', transform=ax3.transAxes)
        
        # Plot 4: Image distribution timeline
        ax4 = axes[1, 1]
        for i, flight in enumerate(self.flights):
            y_pos = np.full(len(flight), i)
            ax4.scatter(flight['timestamp'], y_pos, 
                       color=colors[i], alpha=0.7, s=20)
        
        ax4.set_xlabel('Timestamp')
        ax4.set_ylabel('Flight Number')
        ax4.set_title('Image Acquisition Timeline')
        ax4.grid(True, alpha=0.3)
        
        # Format x-axis dates
        fig.autofmt_xdate()
        
        plt.tight_layout()
        plt.savefig(f"{output_dir}/flight_overview.png", dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_individual_flights(self, output_dir):
        """Create detailed plots for each individual flight"""
        for flight_data in self.flights:
            flight_num = flight_data['flight_number'].iloc[0]
            
            fig, axes = plt.subplots(2, 2, figsize=(15, 10))
            fig.suptitle(f'Flight {flight_num} Detailed Analysis', fontsize=14, fontweight='bold')
            
            # Flight path
            ax1 = axes[0, 0]
            ax1.plot(flight_data['longitude'], flight_data['latitude'], 'o-', markersize=4)
            ax1.plot(flight_data['longitude'].iloc[0], flight_data['latitude'].iloc[0], 
                    's', markersize=10, color='green', label='Start')
            ax1.plot(flight_data['longitude'].iloc[-1], flight_data['latitude'].iloc[-1], 
                    '^', markersize=10, color='red', label='End')
            ax1.set_xlabel('Longitude (°)')
            ax1.set_ylabel('Latitude (°)')
            ax1.set_title('Flight Path')
            ax1.legend()
            ax1.grid(True, alpha=0.3)
            ax1.axis('equal')
            
            # Ground speed (if available)
            ax2 = axes[0, 1]
            if 'ground_speed_kmh' in flight_data.columns:
                time_elapsed = (flight_data['timestamp'] - flight_data['timestamp'].iloc[0]).dt.total_seconds()
                ax2.plot(time_elapsed, flight_data['ground_speed_kmh'], 'o-', markersize=3)
                ax2.set_xlabel('Time (seconds)')
                ax2.set_ylabel('Ground Speed (km/h)')
                ax2.set_title('Ground Speed Profile')
                ax2.grid(True, alpha=0.3)
            else:
                ax2.text(0.5, 0.5, 'Ground speed data not available', 
                        ha='center', va='center', transform=ax2.transAxes)
            
            # Altitude profile
            ax3 = axes[1, 0]
            altitude_col = 'altitude' if 'altitude' in flight_data.columns else 'gps_altitude'
            if altitude_col in flight_data.columns:
                time_elapsed = (flight_data['timestamp'] - flight_data['timestamp'].iloc[0]).dt.total_seconds()
                ax3.plot(time_elapsed, flight_data[altitude_col], 'o-', markersize=3)
                ax3.set_xlabel('Time (seconds)')
                ax3.set_ylabel('Altitude (m)')
                ax3.set_title('Altitude Profile')
                ax3.grid(True, alpha=0.3)
            else:
                ax3.text(0.5, 0.5, 'Altitude data not available', 
                        ha='center', va='center', transform=ax3.transAxes)
            
            # Image intervals
            ax4 = axes[1, 1]
            if len(flight_data) > 1:
                intervals = flight_data['time_diff'].dropna()
                ax4.hist(intervals, bins=20, alpha=0.7, edgecolor='black')
                ax4.axvline(intervals.mean(), color='red', linestyle='--', 
                           label=f'Mean: {intervals.mean():.1f}s')
                ax4.set_xlabel('Time Interval (seconds)')
                ax4.set_ylabel('Frequency')
                ax4.set_title('Image Interval Distribution')
                ax4.legend()
                ax4.grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.savefig(f"{output_dir}/flight_{flight_num}_detail.png", dpi=300, bbox_inches='tight')
            plt.close()
    
    def _plot_temporal_analysis(self, output_dir):
        """Analyze temporal patterns in the survey"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('Temporal Analysis of Survey Operations', fontsize=14, fontweight='bold')
        
        # Flight durations
        ax1 = axes[0, 0]
        durations = []
        flight_names = []
        
        for flight in self.flights:
            duration_min = (flight['timestamp'].max() - flight['timestamp'].min()).total_seconds() / 60
            durations.append(duration_min)
            flight_names.append(f"Flight {flight['flight_number'].iloc[0]}")
        
        ax1.bar(flight_names, durations, alpha=0.7)
        ax1.set_ylabel('Duration (minutes)')
        ax1.set_title('Flight Durations')
        ax1.grid(True, alpha=0.3)
        plt.setp(ax1.get_xticklabels(), rotation=45)
        
        # Images per flight
        ax2 = axes[0, 1]
        image_counts = [len(flight) for flight in self.flights]
        ax2.bar(flight_names, image_counts, alpha=0.7, color='orange')
        ax2.set_ylabel('Number of Images')
        ax2.set_title('Images per Flight')
        ax2.grid(True, alpha=0.3)
        plt.setp(ax2.get_xticklabels(), rotation=45)
        
        # Time gaps between flights
        ax3 = axes[1, 0]
        if len(self.flights) > 1:
            gaps = []
            gap_labels = []
            
            for i in range(1, len(self.flights)):
                prev_end = self.flights[i-1]['timestamp'].max()
                curr_start = self.flights[i]['timestamp'].min()
                gap_minutes = (curr_start - prev_end).total_seconds() / 60
                gaps.append(gap_minutes)
                gap_labels.append(f"Gap {i}")
            
            ax3.bar(gap_labels, gaps, alpha=0.7, color='green')
            ax3.set_ylabel('Gap Duration (minutes)')
            ax3.set_title('Time Gaps Between Flights')
            ax3.grid(True, alpha=0.3)
        else:
            ax3.text(0.5, 0.5, 'Single flight - no gaps to analyze', 
                    ha='center', va='center', transform=ax3.transAxes)
        
        # Overall survey timeline
        ax4 = axes[1, 1]
        colors = plt.cm.tab10(np.linspace(0, 1, len(self.flights)))
        
        for i, flight in enumerate(self.flights):
            start_time = flight['timestamp'].min()
            end_time = flight['timestamp'].max()
            duration = (end_time - start_time).total_seconds() / 3600  # hours
            
            ax4.barh(i, duration, left=(start_time - self.df['timestamp'].min()).total_seconds() / 3600,
                    color=colors[i], alpha=0.7, label=f'Flight {flight["flight_number"].iloc[0]}')
        
        ax4.set_xlabel('Time (hours from survey start)')
        ax4.set_ylabel('Flight Number')
        ax4.set_title('Survey Timeline')
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f"{output_dir}/temporal_analysis.png", dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_survey_patterns(self, output_dir):
        """Analyze survey patterns and coverage"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('Survey Pattern Analysis', fontsize=14, fontweight='bold')
        
        # Flight direction analysis
        ax1 = axes[0, 0]
        if 'utm_x' in self.df.columns:
            for i, flight in enumerate(self.flights):
                if len(flight) > 1:
                    # Calculate bearing between consecutive points
                    dx = flight['utm_x'].diff()
                    dy = flight['utm_y'].diff()
                    bearings = np.arctan2(dx, dy) * 180 / np.pi
                    bearings = (bearings + 360) % 360  # Convert to 0-360
                    
                    ax1.hist(bearings, bins=36, alpha=0.5, 
                            label=f'Flight {flight["flight_number"].iloc[0]}')
            
            ax1.set_xlabel('Bearing (degrees)')
            ax1.set_ylabel('Frequency')
            ax1.set_title('Flight Direction Distribution')
            ax1.legend()
            ax1.grid(True, alpha=0.3)
        else:
            ax1.text(0.5, 0.5, 'UTM coordinates required for bearing analysis', 
                    ha='center', va='center', transform=ax1.transAxes)
        
        # Coverage density heatmap
        ax2 = axes[0, 1]
        if 'utm_x' in self.df.columns:
            # Create 2D histogram of image positions
            hist, xedges, yedges = np.histogram2d(self.df['utm_x'], self.df['utm_y'], bins=30)
            extent = [xedges[0], xedges[-1], yedges[0], yedges[-1]]
            im = ax2.imshow(hist.T, extent=extent, origin='lower', cmap='viridis', aspect='equal')
            plt.colorbar(im, ax=ax2, label='Image Count')
            ax2.set_xlabel('UTM Easting (m)')
            ax2.set_ylabel('UTM Northing (m)')
            ax2.set_title('Image Coverage Density')
        else:
            ax2.text(0.5, 0.5, 'UTM coordinates required for coverage analysis', 
                    ha='center', va='center', transform=ax2.transAxes)
        
        # Image spacing analysis
        ax3 = axes[1, 0]
        if 'distance_m' in self.df.columns:
            all_distances = []
            for flight in self.flights:
                distances = flight['distance_m'].dropna()
                all_distances.extend(distances)
            
            if all_distances:
                ax3.hist(all_distances, bins=30, alpha=0.7, edgecolor='black')
                ax3.axvline(np.mean(all_distances), color='red', linestyle='--', 
                           label=f'Mean: {np.mean(all_distances):.1f}m')
                ax3.set_xlabel('Distance Between Images (m)')
                ax3.set_ylabel('Frequency')
                ax3.set_title('Image Spacing Distribution')
                ax3.legend()
                ax3.grid(True, alpha=0.3)
        else:
            ax3.text(0.5, 0.5, 'Distance calculations not available', 
                    ha='center', va='center', transform=ax3.transAxes)
        
        # Survey area calculation
        ax4 = axes[1, 1]
        if 'utm_x' in self.df.columns and len(self.df) > 2:
            from matplotlib.patches import Polygon
            
            # Calculate convex hull of all positions
            from scipy.spatial import ConvexHull
            points = self.df[['utm_x', 'utm_y']].values
            hull = ConvexHull(points)
            
            # Plot survey area
            hull_points = points[hull.vertices]
            polygon = Polygon(hull_points, alpha=0.3, color='lightblue')
            ax4.add_patch(polygon)
            
            # Plot image positions
            ax4.scatter(self.df['utm_x'], self.df['utm_y'], s=10, alpha=0.6)
            
            # Calculate area
            area_m2 = hull.volume  # In 2D, volume is area
            area_km2 = area_m2 / 1e6
            
            ax4.set_xlabel('UTM Easting (m)')
            ax4.set_ylabel('UTM Northing (m)')
            ax4.set_title(f'Survey Area: {area_km2:.3f} km²')
            ax4.axis('equal')
            ax4.grid(True, alpha=0.3)
        else:
            ax4.text(0.5, 0.5, 'Insufficient data for area calculation', 
                    ha='center', va='center', transform=ax4.transAxes)
        
        plt.tight_layout()
        plt.savefig(f"{output_dir}/survey_patterns.png", dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_gps_quality(self, output_dir):
        """Assess GPS data quality"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('GPS Data Quality Assessment', fontsize=14, fontweight='bold')
        
        # Coordinate precision analysis
        ax1 = axes[0, 0]
        lat_precision = np.diff(np.sort(self.df['latitude'].unique()))
        lon_precision = np.diff(np.sort(self.df['longitude'].unique()))
        
        if len(lat_precision) > 0 and len(lon_precision) > 0:
            min_lat_diff = lat_precision[lat_precision > 0].min() if np.any(lat_precision > 0) else 0
            min_lon_diff = lon_precision[lon_precision > 0].min() if np.any(lon_precision > 0) else 0
            
            ax1.bar(['Latitude', 'Longitude'], [min_lat_diff, min_lon_diff])
            ax1.set_ylabel('Minimum Coordinate Difference (degrees)')
            ax1.set_title('GPS Coordinate Precision')
            ax1.grid(True, alpha=0.3)
        else:
            ax1.text(0.5, 0.5, 'Insufficient data for precision analysis', 
                    ha='center', va='center', transform=ax1.transAxes)
        
        # Altitude consistency
        ax2 = axes[0, 1]
        altitude_col = 'altitude' if 'altitude' in self.df.columns else 'gps_altitude'
        if altitude_col in self.df.columns:
            altitudes = self.df[altitude_col].dropna()
            ax2.hist(altitudes, bins=30, alpha=0.7, edgecolor='black')
            ax2.axvline(altitudes.mean(), color='red', linestyle='--', 
                       label=f'Mean: {altitudes.mean():.1f}m')
            ax2.axvline(altitudes.mean() + altitudes.std(), color='orange', linestyle=':', 
                       label=f'±1σ: {altitudes.std():.1f}m')
            ax2.axvline(altitudes.mean() - altitudes.std(), color='orange', linestyle=':', 
                       label='_nolegend_')
            ax2.set_xlabel('Altitude (m)')
            ax2.set_ylabel('Frequency')
            ax2.set_title('GPS Altitude Distribution')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
        else:
            ax2.text(0.5, 0.5, 'Altitude data not available', 
                    ha='center', va='center', transform=ax2.transAxes)
        
        # Coordinate scatter plot
        ax3 = axes[1, 0]
        colors = plt.cm.viridis(np.linspace(0, 1, len(self.df)))
        scatter = ax3.scatter(self.df['longitude'], self.df['latitude'], 
                            c=range(len(self.df)), cmap='viridis', s=20, alpha=0.7)
        ax3.set_xlabel('Longitude (°)')
        ax3.set_ylabel('Latitude (°)')
        ax3.set_title('GPS Coordinate Distribution')
        ax3.axis('equal')
        ax3.grid(True, alpha=0.3)
        plt.colorbar(scatter, ax=ax3, label='Image Sequence')
        
        # GPS data summary table
        ax4 = axes[1, 1]
        ax4.axis('off')
        
        # Calculate statistics
        stats = []
        stats.append(['Total Images with GPS', f"{len(self.df)}"])
        stats.append(['Coordinate Range (Lat)', f"{self.df['latitude'].max() - self.df['latitude'].min():.6f}°"])
        stats.append(['Coordinate Range (Lon)', f"{self.df['longitude'].max() - self.df['longitude'].min():.6f}°"])
        
        altitude_col = 'altitude' if 'altitude' in self.df.columns else 'gps_altitude'
        if altitude_col in self.df.columns:
            alt_data = self.df[altitude_col].dropna()
            stats.append(['Altitude Range', f"{alt_data.max() - alt_data.min():.1f}m"])
            stats.append(['Altitude Std Dev', f"{alt_data.std():.1f}m"])
        
        if 'utm_x' in self.df.columns:
            survey_width = self.df['utm_x'].max() - self.df['utm_x'].min()
            survey_height = self.df['utm_y'].max() - self.df['utm_y'].min()
            stats.append(['Survey Width', f"{survey_width:.0f}m"])
            stats.append(['Survey Height', f"{survey_height:.0f}m"])
        
        # Create table
        table = ax4.table(cellText=stats, colLabels=['Metric', 'Value'],
                         cellLoc='left', loc='center', bbox=[0, 0, 1, 1])
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1, 2)
        ax4.set_title('GPS Data Summary', pad=20)
        
        plt.tight_layout()
        plt.savefig(f"{output_dir}/gps_quality.png", dpi=300, bbox_inches='tight')
        plt.close()
    
    def generate_summary_report(self, output_dir="flight_analysis"):
        """Generate a text summary report of the flight analysis"""
        if not self.flights:
            self.identify_flights()
        
        report_path = f"{output_dir}/flight_analysis_report.txt"
        
        with open(report_path, 'w') as f:
            f.write("DRONE SURVEY FLIGHT ANALYSIS REPORT\n")
            f.write("=" * 50 + "\n\n")
            
            # Overall statistics
            f.write("SURVEY OVERVIEW\n")
            f.write("-" * 20 + "\n")
            f.write(f"Total images processed: {len(self.df)}\n")
            f.write(f"Number of flights: {len(self.flights)}\n")
            
            # Survey duration
            total_start = self.df['timestamp'].min()
            total_end = self.df['timestamp'].max()
            total_duration = (total_end - total_start).total_seconds() / 3600
            f.write(f"Survey duration: {total_duration:.2f} hours\n")
            
            # Survey area
            if 'utm_x' in self.df.columns:
                from scipy.spatial import ConvexHull
                points = self.df[['utm_x', 'utm_y']].values
                if len(points) > 2:
                    hull = ConvexHull(points)
                    area_km2 = hull.volume / 1e6
                    f.write(f"Survey area: {area_km2:.3f} km²\n")
            
            f.write("\n")
            
            # Individual flight details
            f.write("FLIGHT DETAILS\n")
            f.write("-" * 20 + "\n")
            
            for i, flight in enumerate(self.flights):
                flight_num = flight['flight_number'].iloc[0]
                duration_min = (flight['timestamp'].max() - flight['timestamp'].min()).total_seconds() / 60
                
                f.write(f"\nFlight {flight_num}:\n")
                f.write(f"  Images: {len(flight)}\n")
                f.write(f"  Duration: {duration_min:.1f} minutes\n")
                f.write(f"  Start time: {flight['timestamp'].min().strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"  End time: {flight['timestamp'].max().strftime('%Y-%m-%d %H:%M:%S')}\n")
                
                # Add starting and ending image filenames
                if 'filename' in flight.columns:
                    start_filename = flight.iloc[0]['filename']
                    end_filename = flight.iloc[-1]['filename']
                    f.write(f"  Starting image: {start_filename}\n")
                    f.write(f"  Ending image: {end_filename}\n")
                
                # Image intervals
                if len(flight) > 1:
                    intervals = flight['time_diff'].dropna()
                    f.write(f"  Average interval: {intervals.mean():.1f}s (±{intervals.std():.1f}s)\n")
                
                # Ground speed
                if 'ground_speed_kmh' in flight.columns:
                    speeds = flight['ground_speed_kmh'].dropna()
                    if len(speeds) > 0:
                        f.write(f"  Average ground speed: {speeds.mean():.1f} km/h\n")
                
                # Altitude consistency
                altitude_col = 'altitude' if 'altitude' in flight.columns else 'gps_altitude'
                if altitude_col in flight.columns:
                    alts = flight[altitude_col].dropna()
                    if len(alts) > 0:
                        f.write(f"  Altitude: {alts.mean():.1f}m ±{alts.std():.1f}m\n")
            
            # Data quality assessment
            f.write("\nDATA QUALITY ASSESSMENT\n")
            f.write("-" * 30 + "\n")
            
            # GPS coverage
            gps_coverage = len(self.df) / len(pd.read_csv(self.metadata_csv)) * 100
            f.write(f"GPS coverage: {gps_coverage:.1f}%\n")
            
            # Coordinate precision
            lat_range = self.df['latitude'].max() - self.df['latitude'].min()
            lon_range = self.df['longitude'].max() - self.df['longitude'].min()
            f.write(f"Coordinate range: {lat_range:.6f}° × {lon_range:.6f}°\n")
            
            # Image spacing (if available)
            if 'distance_m' in self.df.columns:
                distances = self.df['distance_m'].dropna()
                if len(distances) > 0:
                    f.write(f"Average image spacing: {distances.mean():.1f}m ±{distances.std():.1f}m\n")
            
            # Recommendations
            f.write("\nRECOMMENDations FOR PHOTOGRAMMETRY\n")
            f.write("-" * 40 + "\n")
            
            # Check image intervals
            all_intervals = []
            for flight in self.flights:
                intervals = flight['time_diff'].dropna()
                all_intervals.extend(intervals)
            
            if all_intervals:
                mean_interval = np.mean(all_intervals)
                if mean_interval < 2 or mean_interval > 4:
                    f.write(f"⚠ Warning: Image intervals vary from expected 3s (mean: {mean_interval:.1f}s)\n")
                else:
                    f.write(f"✓ Good: Image intervals consistent with 3s target (mean: {mean_interval:.1f}s)\n")
            
            # Check altitude consistency
            altitude_col = 'altitude' if 'altitude' in self.df.columns else 'gps_altitude'
            if altitude_col in self.df.columns:
                all_alts = self.df[altitude_col].dropna()
                if len(all_alts) > 0:
                    alt_std = all_alts.std()
                    if alt_std > 5:  # More than 5m variation
                        f.write(f"⚠ Warning: Large altitude variation (±{alt_std:.1f}m)\n")
                    else:
                        f.write(f"✓ Good: Consistent flight altitude (±{alt_std:.1f}m)\n")
            
            # Check survey coverage
            if 'distance_m' in self.df.columns:
                distances = self.df['distance_m'].dropna()
                if len(distances) > 0:
                    # At 80m altitude, expect ~2-3cm GSD, so 80% overlap needs ~16m spacing
                    expected_spacing = 16  # meters for 80% forward overlap at 80m altitude
                    mean_spacing = distances.mean()
                    
                    if mean_spacing > expected_spacing * 1.5:
                        f.write(f"⚠ Warning: Large image spacing ({mean_spacing:.1f}m) may reduce overlap\n")
                    elif mean_spacing < expected_spacing * 0.5:
                        f.write(f"ℹ Info: Very dense coverage ({mean_spacing:.1f}m spacing) - more than needed\n")
                    else:
                        f.write(f"✓ Good: Appropriate image spacing ({mean_spacing:.1f}m) for photogrammetry\n")
            
            f.write(f"\nReport generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        
        print(f"Summary report saved to: {report_path}")
    
    def _calculate_ground_footprint(self, altitude_agl):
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
        
        return footprint_width, footprint_height
    
    def _convert_to_utm(self, df):
        """Convert lat/lon coordinates to UTM for accurate distance calculations"""
        try:
            import utm
            
            # Convert first point to get UTM zone
            lat_sample = df['latitude'].iloc[0]
            lon_sample = df['longitude'].iloc[0]
            utm_sample = utm.from_latlon(lat_sample, lon_sample)
            zone_number = utm_sample[2]
            zone_letter = utm_sample[3]
            
            # Convert all points using the same zone
            utm_coords = [utm.from_latlon(lat, lon, force_zone_number=zone_number, 
                                        force_zone_letter=zone_letter) 
                         for lat, lon in zip(df['latitude'], df['longitude'])]
            
            df['utm_x'] = [coord[0] for coord in utm_coords]
            df['utm_y'] = [coord[1] for coord in utm_coords]
            
        except ImportError:
            print("Warning: UTM library not available, using approximate conversion")
            # Approximate conversion using equirectangular projection
            lat_center = df['latitude'].mean()
            lon_center = df['longitude'].mean()
            
            # Convert to meters (approximate)
            df['utm_x'] = (df['longitude'] - lon_center) * 111320 * cos(radians(lat_center))
            df['utm_y'] = (df['latitude'] - lat_center) * 110540
            
        return df
    
    def _plot_ground_coverage_rectangles(self, output_dir):
        """
        Create visualization showing ground coverage rectangles for each photo
        """
        print("Creating ground coverage rectangle visualization...")
        
        # Convert to UTM coordinates for accurate measurements
        df_utm = self._convert_to_utm(self.df.copy())
        
        fig, axes = plt.subplots(1, 2, figsize=(20, 10))
        fig.suptitle('Ground Coverage Analysis - Image Footprints', fontsize=16, fontweight='bold')
        
        # Plot 1: Individual coverage rectangles
        ax1 = axes[0]
        
        # Use average altitude for footprint calculation
        avg_altitude = df_utm['altitude_agl'].mean() if 'altitude_agl' in df_utm.columns else 50
        footprint_width, footprint_height = self._calculate_ground_footprint(avg_altitude)
        
        print(f"Image footprint: {footprint_width:.1f}m × {footprint_height:.1f}m at {avg_altitude:.1f}m AGL")
        
        # Plot image positions and rectangles
        colors = plt.cm.viridis(np.linspace(0, 1, len(self.flights)))
        
        for i, flight in enumerate(self.flights):
            flight_utm = df_utm[df_utm.index.isin(flight.index)].copy()
            
            # Plot flight path
            ax1.plot(flight_utm['utm_x'], flight_utm['utm_y'], 
                    'o-', color=colors[i], markersize=2, linewidth=1, alpha=0.7,
                    label=f'Flight {flight["flight_number"].iloc[0]}')
            
            # Add coverage rectangles for ALL images
            for idx in range(len(flight_utm)):
                row = flight_utm.iloc[idx]
                
                # Create rectangle centered on image position
                rect_x = row['utm_x'] - footprint_width / 2
                rect_y = row['utm_y'] - footprint_height / 2
                
                rect = Rectangle((rect_x, rect_y), footprint_width, footprint_height,
                               linewidth=0.3, edgecolor=colors[i], facecolor=colors[i], 
                               alpha=0.15)
                ax1.add_patch(rect)
        
        ax1.set_xlabel('UTM Easting (m)')
        ax1.set_ylabel('UTM Northing (m)')
        ax1.set_title(f'Image Coverage Rectangles\n({footprint_width:.1f}m × {footprint_height:.1f}m per image)')
        ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        ax1.grid(True, alpha=0.3)
        ax1.axis('equal')
        
        # Plot 2: Coverage density analysis
        ax2 = axes[1]
        
        # Create grid for coverage analysis
        x_min, x_max = df_utm['utm_x'].min(), df_utm['utm_x'].max()
        y_min, y_max = df_utm['utm_y'].min(), df_utm['utm_y'].max()
        
        # Expand bounds slightly
        x_margin = (x_max - x_min) * 0.1
        y_margin = (y_max - y_min) * 0.1
        x_min -= x_margin
        x_max += x_margin
        y_min -= y_margin
        y_max += y_margin
        
        # Create grid
        grid_resolution = 50  # 50x50 grid
        x_grid = np.linspace(x_min, x_max, grid_resolution)
        y_grid = np.linspace(y_min, y_max, grid_resolution)
        coverage_grid = np.zeros((grid_resolution, grid_resolution))
        
        # Calculate coverage for each grid cell
        for i, x in enumerate(x_grid):
            for j, y in enumerate(y_grid):
                # Count how many images cover this point
                for _, row in df_utm.iterrows():
                    img_x_min = row['utm_x'] - footprint_width / 2
                    img_x_max = row['utm_x'] + footprint_width / 2
                    img_y_min = row['utm_y'] - footprint_height / 2
                    img_y_max = row['utm_y'] + footprint_height / 2
                    
                    if (img_x_min <= x <= img_x_max and img_y_min <= y <= img_y_max):
                        coverage_grid[j, i] += 1
        
        # Plot coverage heatmap
        im = ax2.imshow(coverage_grid, extent=[x_min, x_max, y_min, y_max], 
                       origin='lower', cmap='YlOrRd', alpha=0.8)
        
        # Overlay image positions
        ax2.scatter(df_utm['utm_x'], df_utm['utm_y'], c='blue', s=1, alpha=0.6)
        
        # Add colorbar
        cbar = plt.colorbar(im, ax=ax2)
        cbar.set_label('Number of Overlapping Images')
        
        ax2.set_xlabel('UTM Easting (m)')
        ax2.set_ylabel('UTM Northing (m)')
        ax2.set_title('Coverage Overlap Heatmap')
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f"{output_dir}/ground_coverage_analysis.png", dpi=300, bbox_inches='tight')
        plt.close()
        
        # Generate coverage statistics
        total_coverage = np.sum(coverage_grid > 0)
        max_overlap = np.max(coverage_grid)
        avg_overlap = np.mean(coverage_grid[coverage_grid > 0])
        
        print(f"Coverage Statistics:")
        print(f"  - Grid cells with coverage: {total_coverage}/{grid_resolution*grid_resolution}")
        print(f"  - Maximum overlap: {max_overlap:.0f} images")
        print(f"  - Average overlap in covered areas: {avg_overlap:.1f} images")
        
        return {
            'footprint_width_m': footprint_width,
            'footprint_height_m': footprint_height,
            'max_overlap': max_overlap,
            'avg_overlap': avg_overlap,
            'coverage_percentage': (total_coverage / (grid_resolution * grid_resolution)) * 100
        }
    
    def _create_mosaic_visualizations(self, output_dir):
        """Create mosaic visualizations with flight path overlays"""
        print("Creating mosaic visualizations...")
        
        try:
            # Initialize advanced mosaic generator with limited images for GUI performance
            self.mosaic_generator = AdvancedImageMosaicGenerator(
                metadata_csv=self.metadata_csv,
                image_directory=self.image_directory,
                max_images=100,  # Limit for GUI performance
                high_res_scale=2.0
            )
            
            # Load and filter metadata (includes nadir filtering)
            self.mosaic_generator.load_metadata()
            
            # Create high-resolution and preview mosaics
            output_paths = self.mosaic_generator.save_mosaics(output_dir, "flight_analysis")
            
            # Create mosaic with flight overlay using preview size
            mosaic_path = f"{output_dir}/flight_mosaic_overlay.png"
            self.mosaic_generator.create_mosaic_with_flight_overlay(
                flights_data=self.flights,
                mosaic_size=(2000, 1500),
                output_path=mosaic_path
            )
            
            # Create coverage heatmap
            heatmap_path = f"{output_dir}/coverage_heatmap.png"
            self.mosaic_generator.create_coverage_heatmap(
                flights_data=self.flights,
                output_path=heatmap_path
            )
            
            # Generate mosaic report
            self.mosaic_generator.generate_mosaic_report(output_dir)
            
            print(f"✓ Advanced mosaic visualizations created:")
            print(f"  - High-resolution mosaic: {output_paths['high_res']}")
            print(f"  - Preview mosaic: {output_paths['preview']}")
            print(f"  - Web-optimized mosaic: {output_paths['web']}")
            print(f"  - Flight overlay: {mosaic_path}")
            print(f"  - Coverage heatmap: {heatmap_path}")
            
        except Exception as e:
            print(f"Error creating mosaic visualizations: {e}")
            import traceback
            traceback.print_exc()
    
    def set_image_directory(self, image_directory):
        """Set the image directory for mosaic generation"""
        self.image_directory = image_directory


def main():
    """
    Command line interface for FlightPathAnalyzer
    """
    import argparse
    
    parser = argparse.ArgumentParser(description='Analyze and visualize drone flight paths')
    parser.add_argument('metadata_csv', help='Path to CSV file containing image metadata')
    parser.add_argument('--output-dir', default='flight_analysis', 
                       help='Output directory for plots and reports')
    parser.add_argument('--image-dir', help='Directory containing drone images for mosaic generation')
    parser.add_argument('--gap-threshold', type=int, default=30,
                       help='Time gap in seconds to separate flights (default: 30)')
    parser.add_argument('--create-mosaic', action='store_true',
                       help='Create mosaic overlay visualizations')
    
    args = parser.parse_args()
    
    # Initialize analyzer with command line arguments
    analyzer = FlightPathAnalyzer(
        metadata_csv=args.metadata_csv,
        flight_gap_threshold=args.gap_threshold,
        image_directory=args.image_dir
    )
    
    try:
        # Load and process data
        print("Loading GPS data...")
        analyzer.load_and_clean_data()
        
        # Identify individual flights
        print("Identifying individual flights...")
        flights = analyzer.identify_flights()
        
        if flights:
            # Create comprehensive visualizations
            analyzer.create_comprehensive_plots(
                output_dir=args.output_dir,
                create_mosaic=args.create_mosaic
            )
            
            # Generate summary report
            analyzer.generate_summary_report(output_dir=args.output_dir)
            
            print(f"\nFlight Analysis Summary:")
            print(f"- Total flights identified: {len(flights)}")
            
            total_duration = 0
            for flight in flights:
                duration = (flight['timestamp'].max() - flight['timestamp'].min()).total_seconds() / 60
                total_duration += duration
                print(f"- Flight {flight['flight_number'].iloc[0]}: {len(flight)} images, {duration:.1f} min")
            
            print(f"- Total flight time: {total_duration:.1f} minutes")
    
    except Exception as e:
        print(f"Error during analysis: {e}")
        print("Make sure you have run the metadata extraction script first!")


if __name__ == "__main__":
    main()
            