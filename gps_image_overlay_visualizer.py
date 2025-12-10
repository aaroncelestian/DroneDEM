#!/usr/bin/env python3
"""
GPS Image Overlay Visualizer for Drone Survey Data
Overlays drone images at their respective GPS locations on a flight path map
"""

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
from PIL import Image
import cv2
import json
import logging
from pathlib import Path
from pyproj import Proj
import math
import numpy as np
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
from matplotlib.patches import Rectangle, Circle
import logging
import pyproj
from typing import Tuple, Optional

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class GPSImageOverlayVisualizer:
    """
    Visualize drone images overlaid on their GPS flight path locations
    """
    
    def __init__(self, metadata_csv, image_directory, flight_gap_threshold=30):
        """
        Initialize GPS image overlay visualizer
        
        Parameters:
        -----------
        metadata_csv : str
            Path to CSV file containing image metadata with GPS coordinates
        image_directory : str
            Directory containing drone images
        flight_gap_threshold : int
            Time gap in seconds to separate individual flights (default: 30s)
        """
        self.metadata_csv = metadata_csv
        self.image_directory = Path(image_directory)
        self.flight_gap_threshold = flight_gap_threshold
        
        # Load and process metadata
        self.df = self._load_metadata()
        self.flights = self._identify_flights()
        
        # Setup UTM projection for coordinate conversion
        self.utm_proj = None
        self._setup_utm_projection()
        
        logger.info(f"Loaded {len(self.df)} images across {len(self.flights)} flights")
    
    def _load_metadata(self):
        """Load and process metadata CSV"""
        df = pd.read_csv(self.metadata_csv)
        
        # Convert datetime string to datetime object (handle the format: 2025:09:10 08:09:48)
        df['datetime'] = pd.to_datetime(df['datetime'], format='%Y:%m:%d %H:%M:%S', errors='coerce')
        
        # Sort by timestamp
        df = df.sort_values('datetime').reset_index(drop=True)
        
        # Calculate time differences
        df['time_diff'] = df['datetime'].diff().dt.total_seconds()
        
        return df
    
    def _identify_flights(self):
        """Identify individual flights based on temporal gaps"""
        flights = []
        current_flight = []
        
        for idx, row in self.df.iterrows():
            if idx == 0 or row['time_diff'] <= self.flight_gap_threshold:
                current_flight.append(idx)
            else:
                # Start new flight
                if current_flight:
                    flights.append(current_flight)
                current_flight = [idx]
        
        # Add final flight
        if current_flight:
            flights.append(current_flight)
        
        return flights
    
    def _setup_utm_projection(self):
        """Setup UTM projection for accurate coordinate conversion"""
        if len(self.df) == 0:
            return
            
        # Use first GPS coordinate to determine UTM zone
        first_lat = self.df.iloc[0]['latitude']
        first_lon = self.df.iloc[0]['longitude']
        
        # Determine UTM zone
        utm_zone = int((first_lon + 180) / 6) + 1
        hemisphere = 'north' if first_lat >= 0 else 'south'
        
        # Create UTM projection
        self.utm_proj = pyproj.Proj(proj='utm', zone=utm_zone, datum='WGS84', 
                                   south=(hemisphere == 'south'))
        
        logger.info(f"Using UTM Zone {utm_zone}{hemisphere[0].upper()} for coordinate conversion")
    
    def convert_gps_to_utm(self, lat: float, lon: float) -> Tuple[float, float]:
        """Convert GPS coordinates to UTM"""
        if self.utm_proj is None:
            return lat, lon
        return self.utm_proj(lon, lat)
    
    def _validate_gps_coordinates(self, df):
        """Validate GPS coordinates and return indices of valid coordinates"""
        valid_indices = []
        
        for idx, row in df.iterrows():
            lat, lon = row['latitude'], row['longitude']
            
            # Check if coordinates are valid numbers
            try:
                lat_float = float(lat)
                lon_float = float(lon)
                
                # Check if coordinates are within reasonable ranges
                # Latitude: -90 to 90, Longitude: -180 to 180
                if -90 <= lat_float <= 90 and -180 <= lon_float <= 180:
                    # Check if coordinates are not zero (common error)
                    if not (lat_float == 0 and lon_float == 0):
                        valid_indices.append(idx)
                    else:
                        logger.warning(f"Zero coordinates found for {row['filename']}")
                else:
                    logger.warning(f"Coordinates out of range for {row['filename']}: lat={lat_float}, lon={lon_float}")
                    
            except (ValueError, TypeError):
                logger.warning(f"Invalid coordinate format for {row['filename']}: lat={lat}, lon={lon}")
        
        return valid_indices
    
    def _load_and_resize_image(self, filename, target_size=(100, 100), apply_rotation=True):
        """Load, resize and optionally rotate image for overlay based on drone orientation"""
        # First try to get the full path from metadata
        img_row = self.df[self.df['filename'] == filename]
        if not img_row.empty and 'filepath' in img_row.columns:
            image_path = Path(img_row.iloc[0]['filepath'])
            row_data = img_row.iloc[0]
        else:
            # Fallback to image_directory
            image_path = self.image_directory / filename
            
            if not image_path.exists():
                # Try with .DNG extension
                image_path = self.image_directory / f"{filename}.DNG"
                if not image_path.exists():
                    logger.warning(f"Image not found: {filename}")
                    return None
            
            # Get row data for rotation
            row_data = self.df[self.df['filename'] == filename].iloc[0] if not self.df[self.df['filename'] == filename].empty else None
        
        try:
            with Image.open(image_path) as img:
                if img.mode != 'RGB':
                    img = img.convert('RGB')
                
                # Apply rotation based on drone orientation if requested and data available
                if apply_rotation and row_data is not None:
                    rotation_angle = self._calculate_image_rotation(row_data)
                    if rotation_angle != 0:
                        img = img.rotate(rotation_angle, expand=True, fillcolor=(255, 255, 255))
                
                # Resize for overlay
                img_resized = img.resize(target_size, Image.Resampling.LANCZOS)
                return np.array(img_resized)
        
        except Exception as e:
            logger.warning(f"Failed to load {filename}: {e}")
            return None
    
    def _calculate_image_rotation(self, row_data):
        """Calculate the rotation angle for image based on drone orientation data"""
        try:
            # Use flight_heading if available, otherwise use gimbal_yaw_degree + flight_yaw_degree
            if 'flight_heading' in row_data and pd.notna(row_data['flight_heading']):
                # Flight heading gives us the direction the drone was facing
                # For morning flights (around 8 AM), sun is in the east, shadows should point west
                # We need to rotate the image so it aligns with the flight direction
                heading = float(row_data['flight_heading'])
                
                # Convert heading to rotation angle for proper orientation
                # 0° heading = North, 90° = East, 180° = South, 270° = West
                # For image overlay, we want to rotate so the image is oriented correctly
                rotation_angle = -heading  # Negative because matplotlib rotates counter-clockwise
                
            elif 'gimbal_yaw_degree' in row_data and 'flight_yaw_degree' in row_data:
                gimbal_yaw = float(row_data['gimbal_yaw_degree']) if pd.notna(row_data['gimbal_yaw_degree']) else 0
                flight_yaw = float(row_data['flight_yaw_degree']) if pd.notna(row_data['flight_yaw_degree']) else 0
                
                # Combine gimbal and flight yaw for total orientation
                total_yaw = gimbal_yaw + flight_yaw
                rotation_angle = -total_yaw  # Negative for counter-clockwise rotation
                
            else:
                rotation_angle = 0
            
            # Normalize angle to [-180, 180] range
            while rotation_angle > 180:
                rotation_angle -= 360
            while rotation_angle < -180:
                rotation_angle += 360
                
            return rotation_angle
            
        except (ValueError, KeyError) as e:
            logger.warning(f"Could not calculate rotation angle: {e}")
            return 0
    
    def create_gps_image_overlay_map(self, output_path="gps_image_overlay_map.png", 
                                   max_images=50, image_size=(60, 60), 
                                   figsize=(16, 12), show_flight_path=True, 
                                   output_dir=None, coordinate_system='geographic'):
        """
        Create GPS map with image overlays at their respective locations
        
        Parameters:
        -----------
        output_path : str
            Path to save the overlay map
        max_images : int
            Maximum number of images to overlay (for performance)
        image_size : tuple
            Size of overlaid images in pixels
        figsize : tuple
            Figure size for the plot
        show_flight_path : bool
            Whether to show the flight path lines
        coordinate_system : str
            'geographic' for lat/lon or 'utm' for UTM coordinates
        """
        
        # Create figure and axis
        fig, ax = plt.subplots(figsize=figsize)
        
        # Select images to overlay (evenly distributed)
        total_images = len(self.df)
        if total_images > max_images:
            step = total_images // max_images
            selected_indices = list(range(0, total_images, step))[:max_images]
        else:
            selected_indices = list(range(total_images))
        
        selected_df = self.df.iloc[selected_indices].copy()
        
        # Overlay images at their GPS locations first (lower z-order)
        logger.info(f"Loading and overlaying {len(selected_df)} images...")
        
        # Validate GPS coordinates
        valid_coords = self._validate_gps_coordinates(selected_df)
        logger.info(f"GPS coordinate validation: {len(valid_coords)} valid out of {len(selected_df)} total")
        
        overlaid_count = 0
        for idx, row in selected_df.iterrows():
            # Skip if GPS coordinates are invalid
            if idx not in valid_coords:
                logger.warning(f"Skipping {row['filename']} due to invalid GPS coordinates: lat={row['latitude']}, lon={row['longitude']}")
                continue
                
            # Load image with rotation
            img_array = self._load_and_resize_image(row['filename'], target_size=image_size, apply_rotation=True)
            
            if img_array is not None:
                # Create OffsetImage for overlay
                imagebox = OffsetImage(img_array, zoom=0.8)
                
                # Position at coordinates based on coordinate system
                lat, lon = float(row['latitude']), float(row['longitude'])
                
                if coordinate_system == 'utm':
                    # Convert to UTM coordinates
                    utm_x, utm_y = self.convert_gps_to_utm(lat, lon)
                    pos_x, pos_y = utm_x, utm_y
                    coord_label = f"UTM: {utm_x:.1f}, {utm_y:.1f}"
                else:
                    # Use geographic coordinates
                    pos_x, pos_y = lon, lat
                    coord_label = f"GPS: {lat:.6f}, {lon:.6f}"
                
                # Log positioning for debugging
                if overlaid_count < 5:  # Log first few for debugging
                    heading = row.get('flight_heading', 'N/A')
                    logger.info(f"Positioning {row['filename']}: {coord_label}, heading={heading}")
                
                ab = AnnotationBbox(imagebox, (pos_x, pos_y), 
                                  frameon=True, boxcoords="data", pad=0.1)
                ab.patch.set_facecolor('white')
                ab.patch.set_alpha(0.8)
                ab.patch.set_linewidth(1)
                ab.zorder = 1  # Lower z-order for images
                
                ax.add_artist(ab)
                overlaid_count += 1
        
        logger.info(f"Successfully overlaid {overlaid_count} images")
        
        # Plot flight paths on top of images (higher z-order)
        if show_flight_path:
            for flight_idx, flight_indices in enumerate(self.flights):
                flight_data = self.df.iloc[flight_indices]
                
                # Plot flight paths if requested
                if len(flight_data) > 1:
                    logger.info(f"Plotting flight path for flight {flight_idx} with {len(flight_data)} points")
                    
                    if coordinate_system == 'utm':
                        # Convert to UTM for plotting
                        utm_coords = [self.utm_proj(lat, lon) for lat, lon in zip(flight_data['latitude'], flight_data['longitude'])]
                        x_coords = [coord[0] for coord in utm_coords]
                        y_coords = [coord[1] for coord in utm_coords]
                    else:
                        x_coords = flight_data['longitude'].tolist()
                        y_coords = flight_data['latitude'].tolist()
                    
                    # Plot flight path
                    ax.plot(x_coords, y_coords, 'r-', linewidth=2, alpha=0.7, 
                           label=f'Flight {flight_idx + 1} Path')
                    
                    # Mark start and end points
                    if len(x_coords) > 0:
                        ax.scatter(x_coords[0], y_coords[0], 
                                  c='green', s=100, marker='o', 
                                  label=f'Flight {flight_idx + 1} Start', zorder=5)
                        ax.scatter(x_coords[-1], y_coords[-1], 
                                  c='red', s=100, marker='s', 
                                  label=f'Flight {flight_idx + 1} End', zorder=5)
        
        # Set axis properties and labels based on coordinate system
        if coordinate_system == 'utm':
            ax.set_xlabel('UTM Easting (m)', fontsize=12)
            ax.set_ylabel('UTM Northing (m)', fontsize=12)
            ax.set_title(f'Drone Flight Analysis - UTM Coordinate System\n{len(self.flights)} Flights, {overlaid_count} Images Displayed', 
                        fontsize=14, fontweight='bold')
            
            # Set reasonable axis limits for UTM coordinates to prevent huge figure sizes
            if overlaid_count > 0:
                # Get the bounds of all overlaid images
                utm_coords = []
                for _, row in selected_df.iterrows():
                    if pd.notna(row['latitude']) and pd.notna(row['longitude']):
                        try:
                            utm_x, utm_y = self.utm_proj(row['latitude'], row['longitude'])
                            if not (np.isnan(utm_x) or np.isnan(utm_y) or np.isinf(utm_x) or np.isinf(utm_y)):
                                utm_coords.append((utm_x, utm_y))
                        except Exception as e:
                            logger.warning(f"Failed to convert coordinates for {row['filename']}: {e}")
                            continue
                
                if utm_coords and len(utm_coords) > 1:
                    x_coords_bounds = [coord[0] for coord in utm_coords]
                    y_coords_bounds = [coord[1] for coord in utm_coords]
                    
                    # Validate bounds
                    x_min, x_max = min(x_coords_bounds), max(x_coords_bounds)
                    y_min, y_max = min(y_coords_bounds), max(y_coords_bounds)
                    
                    if not any(np.isnan([x_min, x_max, y_min, y_max]) + np.isinf([x_min, x_max, y_min, y_max])):
                        # Add some padding around the data
                        x_range = x_max - x_min
                        y_range = y_max - y_min
                        padding = max(x_range, y_range, 1000) * 0.1  # Minimum 100m padding
                        
                        ax.set_xlim(x_min - padding, x_max + padding)
                        ax.set_ylim(y_min - padding, y_max + padding)
                    else:
                        logger.warning("Invalid UTM coordinate bounds, using automatic axis limits")
                else:
                    logger.warning("No valid UTM coordinates found, setting default axis limits")
                    # Set reasonable default limits for Montana UTM Zone 12N
                    ax.set_xlim(430000, 440000)  # 10km range
                    ax.set_ylim(5170000, 5180000)  # 10km range
        else:
            ax.set_xlabel('Longitude (°)', fontsize=12)
            ax.set_ylabel('Latitude (°)', fontsize=12)
            ax.set_title(f'Drone Flight Analysis - Geographic Coordinate System\n{len(self.flights)} Flights, {overlaid_count} Images Displayed', 
                        fontsize=14, fontweight='bold')
        
        # Add legend if showing flight paths
        if show_flight_path and len(self.flights) > 1:
            ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        
        # Add statistics text box
        coord_system_label = "UTM" if coordinate_system == 'utm' else "Geographic"
        stats_text = f"""Image Overlay Statistics ({coord_system_label}):
• Total Images: {len(self.df)}
• Images Displayed: {overlaid_count}
• Flight Segments: {len(self.flights)}
• Survey Area: {self._calculate_survey_area():.2f} km²
• Flight Duration: {self._calculate_flight_duration()}
• Coordinate System: {coord_system_label}"""
        
        ax.text(0.02, 0.98, stats_text, transform=ax.transAxes, 
               verticalalignment='top', bbox=dict(boxstyle='round', 
               facecolor='wheat', alpha=0.8), fontsize=10)
        
        # Adjust layout and save
        plt.tight_layout()
        
        # Handle output directory
        if output_dir:
            output_dir = Path(output_dir)
            output_dir.mkdir(exist_ok=True)
            full_output_path = output_dir / output_path
        else:
            full_output_path = output_path
            
        plt.savefig(full_output_path, dpi=150, bbox_inches='tight')
        logger.info(f"GPS image overlay map saved: {full_output_path}")
        
        return str(full_output_path)
    
    def create_coordinate_comparison_maps(self, output_dir=None, max_images=50, image_size=(60, 60), figsize=(16, 12)):
        """
        Create both geographic and UTM coordinate system overlay maps for comparison
        
        Parameters:
        -----------
        output_dir : str
            Directory to save comparison maps
        max_images : int
            Maximum number of images to overlay
        image_size : tuple
            Size of overlaid images in pixels
        figsize : tuple
            Figure size for the plots
        
        Returns:
        --------
        dict: Paths to generated comparison maps
        """
        logger.info("Creating coordinate system comparison maps...")
        
        if output_dir:
            output_dir = Path(output_dir)
            output_dir.mkdir(exist_ok=True)
        
        # Create geographic coordinate map
        logger.info("Generating geographic coordinate overlay map...")
        geographic_path = self.create_gps_image_overlay_map(
            output_path="flight_analysis_geographic_overlay.png",
            max_images=max_images,
            image_size=image_size,
            figsize=figsize,
            show_flight_path=True,
            output_dir=output_dir,
            coordinate_system='geographic'
        )
        
        # Create UTM coordinate map
        logger.info("Generating UTM coordinate overlay map...")
        utm_path = self.create_gps_image_overlay_map(
            output_path="flight_analysis_utm_overlay.png",
            max_images=max_images,
            image_size=image_size,
            figsize=figsize,
            show_flight_path=True,
            output_dir=output_dir,
            coordinate_system='utm'
        )
        
        # Analyze coordinate precision differences
        precision_analysis = self._analyze_coordinate_precision()
        
        # Create comparison report
        comparison_report = self._create_coordinate_comparison_report(precision_analysis, output_dir)
        
        logger.info("✅ Coordinate system comparison maps completed")
        
        return {
            'geographic_map': geographic_path,
            'utm_map': utm_path,
            'comparison_report': comparison_report,
            'precision_analysis': precision_analysis
        }
    
    def _analyze_coordinate_precision(self):
        """Analyze precision differences between geographic and UTM coordinates"""
        logger.info("Analyzing coordinate precision differences...")
        
        analysis = {
            'geographic_precision': {},
            'utm_precision': {},
            'spacing_analysis': {},
            'feature_matching_implications': {}
        }
        
        # Calculate geographic coordinate precision
        lat_diff = np.diff(self.df['latitude'])
        lon_diff = np.diff(self.df['longitude'])
        
        analysis['geographic_precision'] = {
            'lat_min_diff': np.min(np.abs(lat_diff[lat_diff != 0])) if len(lat_diff[lat_diff != 0]) > 0 else 0,
            'lon_min_diff': np.min(np.abs(lon_diff[lon_diff != 0])) if len(lon_diff[lon_diff != 0]) > 0 else 0,
            'lat_std': np.std(lat_diff),
            'lon_std': np.std(lon_diff)
        }
        
        # Calculate UTM coordinate precision
        utm_coords = [self.convert_gps_to_utm(row['latitude'], row['longitude']) 
                     for _, row in self.df.iterrows()]
        utm_x = np.array([coord[0] for coord in utm_coords])
        utm_y = np.array([coord[1] for coord in utm_coords])
        
        utm_x_diff = np.diff(utm_x)
        utm_y_diff = np.diff(utm_y)
        
        analysis['utm_precision'] = {
            'x_min_diff': np.min(np.abs(utm_x_diff[utm_x_diff != 0])) if len(utm_x_diff[utm_x_diff != 0]) > 0 else 0,
            'y_min_diff': np.min(np.abs(utm_y_diff[utm_y_diff != 0])) if len(utm_y_diff[utm_y_diff != 0]) > 0 else 0,
            'x_std': np.std(utm_x_diff),
            'y_std': np.std(utm_y_diff)
        }
        
        # Calculate spacing analysis
        geographic_distances = []
        utm_distances = []
        
        for i in range(len(self.df) - 1):
            # Geographic distance (Haversine)
            lat1, lon1 = self.df.iloc[i][['latitude', 'longitude']]
            lat2, lon2 = self.df.iloc[i + 1][['latitude', 'longitude']]
            
            dlat = np.radians(lat2 - lat1)
            dlon = np.radians(lon2 - lon1)
            a = (np.sin(dlat/2)**2 + np.cos(np.radians(lat1)) * 
                 np.cos(np.radians(lat2)) * np.sin(dlon/2)**2)
            c = 2 * np.arcsin(np.sqrt(a))
            geo_dist = 6371000 * c  # Earth radius in meters
            geographic_distances.append(geo_dist)
            
            # UTM distance (Euclidean)
            utm_dist = np.sqrt((utm_x[i+1] - utm_x[i])**2 + (utm_y[i+1] - utm_y[i])**2)
            utm_distances.append(utm_dist)
        
        analysis['spacing_analysis'] = {
            'geographic_mean_spacing': np.mean(geographic_distances),
            'utm_mean_spacing': np.mean(utm_distances),
            'geographic_std_spacing': np.std(geographic_distances),
            'utm_std_spacing': np.std(utm_distances),
            'distance_correlation': np.corrcoef(geographic_distances, utm_distances)[0, 1]
        }
        
        # Feature matching implications
        analysis['feature_matching_implications'] = {
            'utm_advantages': [
                "Linear coordinate system reduces distortion",
                "Meter-based units match image pixel scaling",
                "Simplified distance calculations",
                "Better for local area feature matching"
            ],
            'geographic_advantages': [
                "Global coordinate system",
                "Direct GPS compatibility",
                "Standard for navigation systems"
            ],
            'precision_improvement_utm': {
                'x_precision_meters': analysis['utm_precision']['x_min_diff'],
                'y_precision_meters': analysis['utm_precision']['y_min_diff']
            }
        }
        
        return analysis
    
    def _create_coordinate_comparison_report(self, analysis, output_dir):
        """Create a detailed comparison report"""
        report_path = Path(output_dir) / "coordinate_system_comparison_report.txt" if output_dir else "coordinate_system_comparison_report.txt"
        
        with open(report_path, 'w') as f:
            f.write("COORDINATE SYSTEM COMPARISON REPORT\n")
            f.write("=" * 50 + "\n\n")
            
            f.write("GEOGRAPHIC COORDINATE PRECISION:\n")
            f.write(f"  Latitude minimum difference: {analysis['geographic_precision']['lat_min_diff']:.8f}°\n")
            f.write(f"  Longitude minimum difference: {analysis['geographic_precision']['lon_min_diff']:.8f}°\n")
            f.write(f"  Latitude standard deviation: {analysis['geographic_precision']['lat_std']:.8f}°\n")
            f.write(f"  Longitude standard deviation: {analysis['geographic_precision']['lon_std']:.8f}°\n\n")
            
            f.write("UTM COORDINATE PRECISION:\n")
            f.write(f"  X minimum difference: {analysis['utm_precision']['x_min_diff']:.3f} meters\n")
            f.write(f"  Y minimum difference: {analysis['utm_precision']['y_min_diff']:.3f} meters\n")
            f.write(f"  X standard deviation: {analysis['utm_precision']['x_std']:.3f} meters\n")
            f.write(f"  Y standard deviation: {analysis['utm_precision']['y_std']:.3f} meters\n\n")
            
            f.write("SPACING ANALYSIS:\n")
            f.write(f"  Geographic mean spacing: {analysis['spacing_analysis']['geographic_mean_spacing']:.2f} meters\n")
            f.write(f"  UTM mean spacing: {analysis['spacing_analysis']['utm_mean_spacing']:.2f} meters\n")
            f.write(f"  Geographic spacing std: {analysis['spacing_analysis']['geographic_std_spacing']:.2f} meters\n")
            f.write(f"  UTM spacing std: {analysis['spacing_analysis']['utm_std_spacing']:.2f} meters\n")
            f.write(f"  Distance correlation: {analysis['spacing_analysis']['distance_correlation']:.4f}\n\n")
            
            f.write("FEATURE MATCHING IMPLICATIONS:\n\n")
            f.write("UTM Advantages for Feature Matching:\n")
            for advantage in analysis['feature_matching_implications']['utm_advantages']:
                f.write(f"  • {advantage}\n")
            
            f.write("\nGeographic Advantages:\n")
            for advantage in analysis['feature_matching_implications']['geographic_advantages']:
                f.write(f"  • {advantage}\n")
            
            f.write(f"\nUTM Precision Improvement:\n")
            f.write(f"  X precision: {analysis['feature_matching_implications']['precision_improvement_utm']['x_precision_meters']:.3f} meters\n")
            f.write(f"  Y precision: {analysis['feature_matching_implications']['precision_improvement_utm']['y_precision_meters']:.3f} meters\n")
            
            f.write("\nRECOMMENDATIONS:\n")
            f.write("• Use UTM coordinates for feature matching algorithms\n")
            f.write("• UTM provides better spatial precision for local surveys\n")
            f.write("• Geographic coordinates better for global positioning\n")
            f.write("• Consider coordinate system when analyzing feature overlap patterns\n")
        
        logger.info(f"Coordinate comparison report saved: {report_path}")
        return str(report_path)
    
    def create_detailed_coverage_map(self, output_path="detailed_coverage_map.png",
                                   coverage_radius_m=50, figsize=(14, 10)):
        """
        Create detailed coverage map showing image footprints and overlap areas
        
        Parameters:
        -----------
        output_path : str
            Path to save the coverage map
        coverage_radius_m : float
            Approximate radius of image coverage in meters
        figsize : tuple
            Figure size for the plot
        """
        
        # Convert coverage radius to approximate degrees (rough approximation)
        # 1 degree latitude ≈ 111 km, longitude varies by latitude
        avg_lat = self.df['latitude'].mean()
        lat_deg_per_m = 1 / 111000
        lon_deg_per_m = 1 / (111000 * np.cos(np.radians(avg_lat)))
        
        coverage_radius_lat = coverage_radius_m * lat_deg_per_m
        coverage_radius_lon = coverage_radius_m * lon_deg_per_m
        
        # Create figure
        fig, ax = plt.subplots(figsize=figsize)
        
        # Set up the plot
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3)
        ax.set_xlabel('Longitude (°)', fontsize=12)
        ax.set_ylabel('Latitude (°)', fontsize=12)
        ax.set_title(f'Detailed Image Coverage Map\nApproximate coverage radius: {coverage_radius_m}m', 
                    fontsize=14, fontweight='bold')
        
        # Color palette for different flights
        colors = plt.cm.Set1(np.linspace(0, 1, len(self.flights)))
        
        # Plot coverage circles for each image
        for flight_idx, flight_indices in enumerate(self.flights):
            flight_data = self.df.iloc[flight_indices]
            
            for _, row in flight_data.iterrows():
                # Create coverage circle
                circle = Circle((row['longitude'], row['latitude']), 
                              radius=max(coverage_radius_lat, coverage_radius_lon),
                              color=colors[flight_idx], alpha=0.3, 
                              linewidth=0.5, edgecolor=colors[flight_idx])
                ax.add_patch(circle)
            
            # Plot flight path
            ax.plot(flight_data['longitude'], flight_data['latitude'], 
                   color=colors[flight_idx], linewidth=2, alpha=0.8,
                   label=f'Flight {flight_idx + 1} ({len(flight_indices)} images)')
            
            # Mark waypoints
            ax.scatter(flight_data['longitude'], flight_data['latitude'], 
                      color=colors[flight_idx], s=20, alpha=0.8, zorder=5)
        
        # Add legend
        if len(self.flights) > 1:
            ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        
        # Calculate and display overlap statistics
        overlap_stats = self._calculate_overlap_statistics(coverage_radius_m)
        
        stats_text = f"""Coverage Statistics:
• Total Images: {len(self.df)}
• Coverage Radius: {coverage_radius_m}m
• Estimated Forward Overlap: {overlap_stats['forward_overlap']:.1f}%
• Estimated Side Overlap: {overlap_stats['side_overlap']:.1f}%
• Survey Area: {self._calculate_survey_area():.2f} km²"""
        
        ax.text(0.02, 0.98, stats_text, transform=ax.transAxes, 
               verticalalignment='top', bbox=dict(boxstyle='round', 
               facecolor='lightblue', alpha=0.8), fontsize=10)
        
        # Adjust layout and save
        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        logger.info(f"Detailed coverage map saved: {output_path}")
        
        return output_path
    
    def _calculate_survey_area(self):
        """Calculate approximate survey area in km²"""
        if len(self.df) < 3:
            return 0.0
        
        # Calculate bounding box
        lat_range = self.df['latitude'].max() - self.df['latitude'].min()
        lon_range = self.df['longitude'].max() - self.df['longitude'].min()
        
        # Convert to approximate km (rough calculation)
        avg_lat = self.df['latitude'].mean()
        lat_km = lat_range * 111
        lon_km = lon_range * 111 * np.cos(np.radians(avg_lat))
        
        return lat_km * lon_km
    
    def _calculate_flight_duration(self):
        """Calculate total flight duration"""
        if len(self.df) < 2:
            return "N/A"
        
        total_duration = self.df['datetime'].iloc[-1] - self.df['datetime'].iloc[0]
        
        # Format duration
        hours, remainder = divmod(total_duration.total_seconds(), 3600)
        minutes, seconds = divmod(remainder, 60)
        
        if hours > 0:
            return f"{int(hours)}h {int(minutes)}m"
        else:
            return f"{int(minutes)}m {int(seconds)}s"
    
    def _calculate_overlap_statistics(self, coverage_radius_m):
        """Calculate estimated overlap statistics"""
        overlaps = {'forward_overlap': 0, 'side_overlap': 0}
        
        if len(self.df) < 2:
            return overlaps
        
        # Calculate distances between consecutive images
        distances = []
        for i in range(len(self.df) - 1):
            lat1, lon1 = self.df.iloc[i][['latitude', 'longitude']]
            lat2, lon2 = self.df.iloc[i + 1][['latitude', 'longitude']]
            
            # Haversine distance calculation (approximate)
            dlat = np.radians(lat2 - lat1)
            dlon = np.radians(lon2 - lon1)
            a = (np.sin(dlat/2)**2 + np.cos(np.radians(lat1)) * 
                 np.cos(np.radians(lat2)) * np.sin(dlon/2)**2)
            c = 2 * np.arcsin(np.sqrt(a))
            distance_m = 6371000 * c  # Earth radius in meters
            
            distances.append(distance_m)
        
        if distances:
            avg_distance = np.mean(distances)
            coverage_diameter = coverage_radius_m * 2
            
            # Estimate overlap percentage
            if avg_distance < coverage_diameter:
                overlap_pct = ((coverage_diameter - avg_distance) / coverage_diameter) * 100
                overlaps['forward_overlap'] = max(0, min(100, overlap_pct))
        
        return overlaps


def main():
    """Test the GPS image overlay visualizer with coordinate system comparison"""
    visualizer = GPSImageOverlayVisualizer(
        metadata_csv="image_metadata_with_xmp_corrected.csv",
        image_directory="/Users/aaroncelestian/Library/CloudStorage/Dropbox/Python/DroneDEM/assets"
    )
    
    try:
        # Create coordinate system comparison maps
        comparison_results = visualizer.create_coordinate_comparison_maps(
            output_dir="flight_analysis_enhanced",
            max_images=50,  # Increased for better comparison
            image_size=(80, 80)
        )
        
        print("✅ Coordinate system comparison completed:")
        print(f"  Geographic map: {comparison_results['geographic_map']}")
        print(f"  UTM map: {comparison_results['utm_map']}")
        print(f"  Comparison report: {comparison_results['comparison_report']}")
        
        # Create detailed coverage map
        coverage_path = visualizer.create_detailed_coverage_map(
            output_path="flight_analysis_enhanced/detailed_coverage_map.png",
            coverage_radius_m=50  # Approximate image footprint radius
        )
        print(f"  Detailed coverage map: {coverage_path}")
        
        # Print key findings
        analysis = comparison_results['precision_analysis']
        print("\n🔍 Key Findings:")
        print(f"  UTM X precision: {analysis['utm_precision']['x_min_diff']:.3f} meters")
        print(f"  UTM Y precision: {analysis['utm_precision']['y_min_diff']:.3f} meters")
        print(f"  Geographic mean spacing: {analysis['spacing_analysis']['geographic_mean_spacing']:.2f} meters")
        print(f"  UTM mean spacing: {analysis['spacing_analysis']['utm_mean_spacing']:.2f} meters")
        print(f"  Distance correlation: {analysis['spacing_analysis']['distance_correlation']:.4f}")
        
    except Exception as e:
        print(f"Error creating visualizations: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
