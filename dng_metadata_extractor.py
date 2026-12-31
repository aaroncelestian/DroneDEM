#!/usr/bin/env python3
"""
DNG Metadata Extraction Pipeline for Photogrammetric Processing
Extracts GPS coordinates, camera parameters, and flight data from DJI drone images
"""

import os
import numpy as np
import pandas as pd
from pathlib import Path
import json
from datetime import datetime
import warnings
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
from multiprocessing import cpu_count
import time

try:
    from PIL import Image
    from PIL.ExifTags import TAGS, GPSTAGS
except ImportError:
    print("PIL/Pillow not found. Install with: pip install Pillow")

try:
    import rawpy
except ImportError:
    print("rawpy not found. Install with: pip install rawpy")

try:
    import pyproj
except ImportError:
    print("pyproj not found. Install with: pip install pyproj")

try:
    import exifread
    EXIFREAD_AVAILABLE = True
except ImportError:
    EXIFREAD_AVAILABLE = False
    print("exifread not found. Install with: pip install exifread for better DNG support")

class DroneMetadataExtractor:
    """
    Extract and process metadata from DJI drone DNG files for photogrammetric reconstruction
    """
    
    def __init__(self, image_directory, output_csv="image_metadata.csv", max_workers=None):
        """
        Initialize the metadata extractor
        
        Parameters:
        -----------
        image_directory : str
            Path to directory containing DNG files
        output_csv : str
            Output CSV filename for metadata
        max_workers : int, optional
            Maximum number of worker threads (default: CPU count)
        """
        self.image_dir = Path(image_directory)
        self.output_csv = output_csv
        self.metadata_list = []
        self.max_workers = max_workers or min(cpu_count(), 8)  # Cap at 8 to avoid overwhelming system
        
        # DJI Mini 4 Pro sensor specifications (approximate)
        self.sensor_width_mm = 9.7  # mm
        self.sensor_height_mm = 7.3  # mm
        self.auto_detect_camera = True
        
    def decimal_coords(self, coords, ref):
        """
        Convert GPS coordinates from DMS to decimal degrees
        
        Parameters:
        -----------
        coords : tuple
            GPS coordinates in degrees, minutes, seconds
        ref : str
            Reference direction (N, S, E, W)
        
        Returns:
        --------
        float : Decimal degree coordinate
        """
        decimal_degrees = coords[0] + coords[1]/60 + coords[2]/3600
        if ref in ['S', 'W']:
            decimal_degrees = -decimal_degrees
        return decimal_degrees
    
    def extract_gps_info(self, exif_data):
        """
        Extract GPS information from EXIF data
        
        Parameters:
        -----------
        exif_data : dict
            EXIF data dictionary
            
        Returns:
        --------
        dict : GPS information including lat, lon, altitude
        """
        gps_info = {}
        
        if 'GPSInfo' in exif_data:
            gps_data = exif_data['GPSInfo']
            
            # Extract GPS coordinates
            if 2 in gps_data and 4 in gps_data:  # GPSLatitude and GPSLongitude
                lat_coords = gps_data[2]
                lat_ref = gps_data[1]
                lon_coords = gps_data[4]
                lon_ref = gps_data[3]
                
                gps_info['latitude'] = self.decimal_coords(lat_coords, lat_ref)
                gps_info['longitude'] = self.decimal_coords(lon_coords, lon_ref)
            
            # Extract GPS altitude
            if 6 in gps_data:  # GPSAltitude
                altitude = float(gps_data[6])
                altitude_ref = gps_data.get(5, 0)  # GPSAltitudeRef
                if altitude_ref == 1:  # Below sea level
                    altitude = -altitude
                gps_info['gps_altitude'] = altitude
            
            # Extract GPS timestamp
            if 29 in gps_data:  # GPSDateStamp
                gps_info['gps_date'] = gps_data[29]
            if 7 in gps_data:  # GPSTimeStamp
                time_vals = gps_data[7]
                gps_info['gps_time'] = f"{int(time_vals[0]):02d}:{int(time_vals[1]):02d}:{int(time_vals[2]):02d}"
        
        return gps_info
    
    def extract_camera_parameters(self, exif_data, image_width, image_height):
        """
        Extract camera intrinsic parameters
        
        Parameters:
        -----------
        exif_data : dict
            EXIF data dictionary
        image_width : int
            Image width in pixels
        image_height : int
            Image height in pixels
            
        Returns:
        --------
        dict : Camera parameters including focal length, sensor size
        """
        camera_params = {}
        
        # Extract focal length
        if 'FocalLength' in exif_data:
            focal_length_mm = float(exif_data['FocalLength'])
            camera_params['focal_length_mm'] = focal_length_mm
            
            # Calculate focal length in pixels
            focal_length_px_x = (focal_length_mm / self.sensor_width_mm) * image_width
            focal_length_px_y = (focal_length_mm / self.sensor_height_mm) * image_height
            
            camera_params['focal_length_px_x'] = focal_length_px_x
            camera_params['focal_length_px_y'] = focal_length_px_y
        
        # Principal point (assume center of image)
        camera_params['principal_point_x'] = image_width / 2.0
        camera_params['principal_point_y'] = image_height / 2.0
        
        # Image dimensions
        camera_params['image_width'] = image_width
        camera_params['image_height'] = image_height
        
        # Sensor dimensions
        camera_params['sensor_width_mm'] = self.sensor_width_mm
        camera_params['sensor_height_mm'] = self.sensor_height_mm
        
        # Extract additional camera settings
        if 'FNumber' in exif_data:
            camera_params['f_number'] = float(exif_data['FNumber'])
        if 'ExposureTime' in exif_data:
            camera_params['exposure_time'] = float(exif_data['ExposureTime'])
        if 'ISOSpeedRatings' in exif_data:
            camera_params['iso'] = int(exif_data['ISOSpeedRatings'])
        
        return camera_params
    
    def extract_drone_specific_data(self, exif_data, image_path=None):
        """
        Extract drone-specific metadata from EXIF data
        
        Parameters:
        -----------
        exif_data : dict
            EXIF data dictionary from exifread
        image_path : str or Path, optional
            Path to the image file for XMP extraction
            
        Returns:
        --------
        dict : Dictionary containing drone-specific metadata
        """
        drone_data = {}
        
        # Extract gimbal pitch from various possible EXIF tags
        gimbal_pitch_tags = [
            'EXIF GimbalPitchDegree',
            'GPS GPSPitch', 
            'MakerNote GimbalPitchDegree',
            'Image GimbalPitchDegree'
        ]
        
        for tag in gimbal_pitch_tags:
            if tag in exif_data:
                try:
                    pitch_value = float(str(exif_data[tag]))
                    drone_data['gimbal_pitch'] = pitch_value
                    break
                except (ValueError, TypeError):
                    continue
        
        # Extract gimbal yaw from various possible EXIF tags
        gimbal_yaw_tags = [
            'EXIF GimbalYawDegree',
            'GPS GPSImgDirection',
            'MakerNote GimbalYawDegree', 
            'Image GimbalYawDegree'
        ]
        
        for tag in gimbal_yaw_tags:
            if tag in exif_data:
                try:
                    yaw_value = float(str(exif_data[tag]))
                    drone_data['gimbal_yaw'] = yaw_value
                    break
                except (ValueError, TypeError):
                    continue
        
        # Extract gimbal roll from various possible EXIF tags
        gimbal_roll_tags = [
            'EXIF GimbalRollDegree',
            'GPS GPSRoll',
            'MakerNote GimbalRollDegree',
            'Image GimbalRollDegree'
        ]
        
        for tag in gimbal_roll_tags:
            if tag in exif_data:
                try:
                    roll_value = float(str(exif_data[tag]))
                    drone_data['gimbal_roll'] = roll_value
                    break
                except (ValueError, TypeError):
                    continue
        
        # Camera orientation (standard EXIF)
        if 'Orientation' in exif_data:
            drone_data['orientation'] = exif_data['Orientation']
        
        # Extract XMP data from DNG file using direct binary reading
        if image_path:
            try:
                xmp_data = self._extract_xmp_data(image_path)
                drone_data.update(xmp_data)
            except Exception as e:
                print(f"Error extracting XMP data from {image_path}: {e}")
        
        return drone_data
    
    def _extract_xmp_data(self, image_path):
        """
        Extract DJI drone-specific metadata from XMP data in DNG files
        
        Parameters:
        -----------
        image_path : str or Path
            Path to the DNG image file
            
        Returns:
        --------
        dict : Dictionary containing extracted XMP metadata
        """
        import re
        
        xmp_data = {}
        
        try:
            # Read the DNG file as binary to extract XMP data
            with open(image_path, 'rb') as f:
                file_content = f.read()
            
            # Find XMP packet in the binary data
            xmp_start = file_content.find(b'<x:xmpmeta')
            xmp_end = file_content.find(b'</x:xmpmeta>') + len(b'</x:xmpmeta>')
            
            if xmp_start != -1 and xmp_end != -1:
                xmp_packet = file_content[xmp_start:xmp_end].decode('utf-8', errors='ignore')
                
                # Define regex patterns for DJI drone-dji namespace attributes
                dji_patterns = {
                    'gimbal_yaw_degree': r'drone-dji:GimbalYawDegree="([^"]*)"',
                    'gimbal_pitch_degree': r'drone-dji:GimbalPitchDegree="([^"]*)"',
                    'gimbal_roll_degree': r'drone-dji:GimbalRollDegree="([^"]*)"',
                    'flight_yaw_degree': r'drone-dji:FlightYawDegree="([^"]*)"',
                    'flight_pitch_degree': r'drone-dji:FlightPitchDegree="([^"]*)"',
                    'flight_roll_degree': r'drone-dji:FlightRollDegree="([^"]*)"',
                    'relative_altitude': r'drone-dji:RelativeAltitude="([^"]*)"',
                    'absolute_altitude': r'drone-dji:AbsoluteAltitude="([^"]*)"',
                    'camera_reverse': r'drone-dji:CameraReverse="([^"]*)"',
                    'gimbal_reverse': r'drone-dji:GimbalReverse="([^"]*)"',
                    'rtk_flag': r'drone-dji:RtkFlag="([^"]*)"',
                    'rtk_std_lon': r'drone-dji:RtkStdLon="([^"]*)"',
                    'rtk_std_lat': r'drone-dji:RtkStdLat="([^"]*)"',
                    'rtk_std_hgt': r'drone-dji:RtkStdHgt="([^"]*)"',
                    'speed_x': r'drone-dji:SpeedX="([^"]*)"',
                    'speed_y': r'drone-dji:SpeedY="([^"]*)"',
                    'speed_z': r'drone-dji:SpeedZ="([^"]*)"',
                    'self_data': r'drone-dji:SelfData="([^"]*)"',
                    'dewarp_data': r'drone-dji:DewarpData="([^"]*)"'
                }
                
                # Extract values using regex patterns
                for key, pattern in dji_patterns.items():
                    match = re.search(pattern, xmp_packet)
                    if match:
                        value_str = match.group(1)
                        # Try to convert to float for numeric values
                        try:
                            if key in ['gimbal_yaw_degree', 'gimbal_pitch_degree', 'gimbal_roll_degree',
                                     'flight_yaw_degree', 'flight_pitch_degree', 'flight_roll_degree',
                                     'relative_altitude', 'absolute_altitude', 'speed_x', 'speed_y', 'speed_z',
                                     'rtk_std_lon', 'rtk_std_lat', 'rtk_std_hgt']:
                                xmp_data[key] = float(value_str)
                            else:
                                xmp_data[key] = value_str
                        except ValueError:
                            xmp_data[key] = value_str
                
                # Also extract standard XMP metadata if available
                standard_patterns = {
                    'camera_make': r'tiff:Make="([^"]*)"',
                    'camera_model': r'tiff:Model="([^"]*)"',
                    'software': r'tiff:Software="([^"]*)"',
                    'date_time': r'xmp:CreateDate="([^"]*)"',
                    'modify_date': r'xmp:ModifyDate="([^"]*)"'
                }
                
                for key, pattern in standard_patterns.items():
                    match = re.search(pattern, xmp_packet)
                    if match:
                        xmp_data[key] = match.group(1)
                
                if xmp_data:
                    print(f"Extracted XMP data from {image_path}: {list(xmp_data.keys())}")
            
        except Exception as e:
            print(f"Error extracting XMP data from {image_path}: {e}")
        
        return xmp_data
    
    def _calculate_flight_heading(self, df):
        """
        Calculate flight heading from GPS track between consecutive images
        
        Parameters:
        -----------
        df : pd.DataFrame
            Metadata DataFrame with GPS coordinates
            
        Returns:
        --------
        pd.DataFrame : DataFrame with added flight_heading column
        """
        import numpy as np
        
        # Check if DataFrame is empty or missing required columns
        if df.empty:
            print("Warning: Empty DataFrame, cannot calculate flight heading")
            return df
            
        if 'latitude' not in df.columns or 'longitude' not in df.columns:
            print("Warning: Missing GPS coordinates, cannot calculate flight heading")
            df['flight_heading'] = np.nan
            return df
        
        # Sort by timestamp if available
        if 'datetime' in df.columns:
            df = df.sort_values('datetime').reset_index(drop=True)
        
        # Calculate bearing between consecutive GPS points
        df['flight_heading'] = np.nan
        
        for i in range(len(df) - 1):
            lat1, lon1 = df.loc[i, 'latitude'], df.loc[i, 'longitude']
            lat2, lon2 = df.loc[i+1, 'latitude'], df.loc[i+1, 'longitude']
            
            if pd.notna(lat1) and pd.notna(lon1) and pd.notna(lat2) and pd.notna(lon2):
                # Convert to radians
                lat1_rad, lon1_rad = np.radians(lat1), np.radians(lon1)
                lat2_rad, lon2_rad = np.radians(lat2), np.radians(lon2)
                
                # Calculate bearing
                dlon = lon2_rad - lon1_rad
                y = np.sin(dlon) * np.cos(lat2_rad)
                x = np.cos(lat1_rad) * np.sin(lat2_rad) - np.sin(lat1_rad) * np.cos(lat2_rad) * np.cos(dlon)
                bearing = np.degrees(np.arctan2(y, x))
                
                # Normalize to 0-360 degrees
                bearing = (bearing + 360) % 360
                df.loc[i, 'flight_heading'] = bearing
        
        # For the last image, use the previous heading
        if len(df) > 1 and not np.isnan(df.loc[len(df)-2, 'flight_heading']):
            df.loc[len(df)-1, 'flight_heading'] = df.loc[len(df)-2, 'flight_heading']
        
        # Fill any remaining NaN values with interpolation or forward fill
        df['flight_heading'] = df['flight_heading'].ffill().bfill()
        
        print(f"Calculated flight heading for {(~df['flight_heading'].isna()).sum()} images")
        if not df['flight_heading'].isna().all():
            print(f"Heading range: {df['flight_heading'].min():.1f}° to {df['flight_heading'].max():.1f}°")
        
        return df
    
    def _filter_nadir_images(self, df, pitch_tolerance=5.0):
        """
        Filter images based on gimbal pitch to ensure nadir (straight-down) orientation
        
        Parameters:
        -----------
        df : pd.DataFrame
            Metadata DataFrame
        pitch_tolerance : float
            Tolerance in degrees from -90° (default: 5.0°)
            
        Returns:
        --------
        pd.DataFrame : DataFrame with nadir_image flag and filtered results
        """
        import numpy as np
        
        # Initialize flags
        df['nadir_image'] = True
        df['gimbal_pitch_deviation'] = np.nan
        
        # Check for gimbal pitch data
        pitch_columns = ['gimbal_pitch_degree', 'gimbal_pitch']
        pitch_col = None
        
        for col in pitch_columns:
            if col in df.columns and not df[col].isna().all():
                pitch_col = col
                break
        
        if pitch_col is None:
            print("Warning: No gimbal pitch data found. Cannot filter for nadir images.")
            print("All images will be marked as nadir_image=True")
            return df
        
        # Calculate deviation from nadir (-90 degrees)
        nadir_pitch = -90.0
        df['gimbal_pitch_deviation'] = np.abs(df[pitch_col] - nadir_pitch)
        
        # Flag non-nadir images
        non_nadir_mask = df['gimbal_pitch_deviation'] > pitch_tolerance
        df.loc[non_nadir_mask, 'nadir_image'] = False
        
        # Count results
        total_images = len(df)
        nadir_images = df['nadir_image'].sum()
        non_nadir_images = total_images - nadir_images
        
        print(f"\nGimbal Pitch Filtering Results:")
        print(f"Total images: {total_images}")
        print(f"Nadir images (±{pitch_tolerance}° from -90°): {nadir_images}")
        print(f"Non-nadir images (filtered out): {non_nadir_images}")
        
        if non_nadir_images > 0:
            print(f"Non-nadir pitch range: {df.loc[non_nadir_mask, pitch_col].min():.1f}° to {df.loc[non_nadir_mask, pitch_col].max():.1f}°")
            print(f"Max deviation from nadir: {df['gimbal_pitch_deviation'].max():.1f}°")
        
        if nadir_images > 0:
            nadir_pitch_range = df.loc[df['nadir_image'], pitch_col]
            print(f"Nadir pitch range: {nadir_pitch_range.min():.1f}° to {nadir_pitch_range.max():.1f}°")
        
        return df
    
    def convert_to_utm(self, latitude, longitude):
        """
        Convert GPS coordinates to UTM projection
        
        Parameters:
        -----------
        latitude : float
            Latitude in decimal degrees
        longitude : float
            Longitude in decimal degrees
            
        Returns:
        --------
        tuple : (UTM_X, UTM_Y, UTM_zone, UTM_hemisphere)
        """
        try:
            # Determine UTM zone
            utm_zone = int((longitude + 180) / 6) + 1
            hemisphere = 'north' if latitude >= 0 else 'south'
            
            # Create coordinate reference systems
            wgs84 = pyproj.CRS('EPSG:4326')  # WGS84
            utm_crs = pyproj.CRS(f'+proj=utm +zone={utm_zone} +{hemisphere} +datum=WGS84')
            
            # Transform coordinates
            transformer = pyproj.Transformer.from_crs(wgs84, utm_crs, always_xy=True)
            utm_x, utm_y = transformer.transform(longitude, latitude)
            
            return utm_x, utm_y, utm_zone, hemisphere
            
        except Exception as e:
            print(f"UTM conversion error: {e}")
            return None, None, None, None
    
    @staticmethod
    def _full_image_size(image_path):
        """
        Return the (width, height) of the full photo in pixels
        
        A DNG's first image is a small thumbnail (160x90 on the Mini 4 Pro), and that is
        what PIL and the basic EXIF tags report, so DNG sizes are read with rawpy.
        """
        from photo_files import RAW_SUFFIXES
        if Path(image_path).suffix.lower() in RAW_SUFFIXES:
            with rawpy.imread(str(image_path)) as raw:
                return raw.sizes.width, raw.sizes.height
        with Image.open(image_path) as img:
            return img.size
    
    def _set_image_geometry(self, metadata, width, height):
        """Fill in every field that depends on the photo's pixel size"""
        metadata['image_width'] = width
        metadata['image_height'] = height
        metadata['principal_point_x'] = width / 2.0
        metadata['principal_point_y'] = height / 2.0
        if metadata.get('focal_length_mm'):
            # Pixels are square. 16:9 photos crop the sensor's height, so the sensor
            # height cannot be used for a separate vertical focal length.
            focal_px = metadata['focal_length_mm'] / self.sensor_width_mm * width
            metadata['focal_length_px_x'] = focal_px
            metadata['focal_length_px_y'] = focal_px
    
    def process_single_image(self, image_path):
        """
        Process a single DNG image and extract all relevant metadata (optimized version)
        
        Parameters:
        -----------
        image_path : Path
            Path to the DNG image file
            
        Returns:
        --------
        dict : Metadata dictionary for the image
        """
        from pathlib import Path
        import exifread
        from PIL import Image
        
        image_path = Path(image_path)
        filename = image_path.name
        file_path = str(image_path)
        
        # Extract EXIF data
        try:
            with open(image_path, 'rb') as f:
                exif_data = exifread.process_file(f, details=False)
        except Exception as e:
            print(f"Error reading EXIF data from {filename}: {e}")
            return None
        
        # Get image dimensions
        try:
            image_width, image_height = self._full_image_size(image_path)
        except Exception as e:
            print(f"Error reading image dimensions from {filename}: {e}")
            return None
        
        gps_data = self.extract_gps_info(exif_data)
        camera_params = self.extract_camera_parameters(exif_data, image_width, image_height)
        drone_data = self.extract_drone_specific_data(exif_data, image_path)
        
        # Combine all metadata
        metadata = {
            'filename': filename,
            'filepath': str(file_path),
            **gps_data,
            **camera_params,
            **drone_data,
            'iso': None,
            'shutter_speed': None,
            'datetime': None,
            'camera_make': None,
            'camera_model': None,
            'lens_model': None
        }
        
        try:
            # Try exifread first for DNG files (more reliable)
            if EXIFREAD_AVAILABLE:
                metadata = self._extract_with_exifread(image_path, metadata)
                metadata.update({k: v for k, v in drone_data.items() if v is not None})
                self._set_image_geometry(metadata, image_width, image_height)
                return metadata
            
            # Use PIL for faster EXIF extraction
            with Image.open(image_path) as img:
                
                # Extract EXIF data efficiently (handle DNG files properly)
                try:
                    exif_data = img._getexif()
                except AttributeError:
                    # For DNG files, use getexif() method instead
                    try:
                        exif_data = img.getexif()
                    except AttributeError:
                        # Fallback to manual EXIF extraction
                        exif_data = getattr(img, '_getexif', lambda: {})() or {}
                
                if not exif_data:
                    # Try exifread as fallback
                    if EXIFREAD_AVAILABLE:
                        return self._extract_with_exifread(image_path, metadata)
                    return metadata
                
                # Convert numeric EXIF tags to readable names (only for needed tags)
                needed_tags = {
                    'GPSInfo', 'FocalLength', 'FocalLengthIn35mmFilm', 'FNumber', 
                    'ISOSpeedRatings', 'ISO', 'ExposureTime', 'Make', 'Model', 
                    'LensModel', 'DateTime'
                }
                
                readable_exif = {}
                # Handle both old-style dict and new-style Exif object
                if hasattr(exif_data, 'items'):
                    # Old-style dictionary from _getexif()
                    for tag_id, value in exif_data.items():
                        tag_name = TAGS.get(tag_id, tag_id)
                        if tag_name in needed_tags:
                            readable_exif[tag_name] = value
                else:
                    # New-style Exif object from getexif()
                    for tag_id in exif_data:
                        tag_name = TAGS.get(tag_id, tag_id)
                        if tag_name in needed_tags:
                            readable_exif[tag_name] = exif_data[tag_id]
                
                # Extract GPS data efficiently
                gps_data = readable_exif.get('GPSInfo', {})
                if gps_data:
                    # Convert GPS tags only for needed ones
                    gps_readable = {}
                    # Handle both dict and Exif object for GPS data
                    if hasattr(gps_data, 'items'):
                        for tag_id, value in gps_data.items():
                            tag_name = GPSTAGS.get(tag_id, tag_id)
                            if tag_name in ['GPSLatitude', 'GPSLatitudeRef', 'GPSLongitude', 'GPSLongitudeRef', 'GPSAltitude']:
                                gps_readable[tag_name] = value
                    else:
                        # Handle Exif object GPS data
                        for tag_id in gps_data:
                            tag_name = GPSTAGS.get(tag_id, tag_id)
                            if tag_name in ['GPSLatitude', 'GPSLatitudeRef', 'GPSLongitude', 'GPSLongitudeRef', 'GPSAltitude']:
                                gps_readable[tag_name] = gps_data[tag_id]
                    
                    # Extract coordinates
                    if 'GPSLatitude' in gps_readable and 'GPSLatitudeRef' in gps_readable:
                        lat = self.decimal_coords(gps_readable['GPSLatitude'], gps_readable['GPSLatitudeRef'])
                        metadata['latitude'] = lat
                    
                    if 'GPSLongitude' in gps_readable and 'GPSLongitudeRef' in gps_readable:
                        lon = self.decimal_coords(gps_readable['GPSLongitude'], gps_readable['GPSLongitudeRef'])
                        metadata['longitude'] = lon
                    
                    if 'GPSAltitude' in gps_readable:
                        alt = float(gps_readable['GPSAltitude'])
                        metadata['altitude'] = alt
                    
                    # Convert to UTM if we have coordinates
                    if metadata['latitude'] and metadata['longitude']:
                        utm_x, utm_y, utm_zone, utm_letter = self.convert_to_utm(
                            metadata['latitude'], metadata['longitude']
                        )
                        metadata['utm_x'] = utm_x
                        metadata['utm_y'] = utm_y
                        metadata['utm_zone'] = f"{utm_zone}{utm_letter}"
                
                # Extract camera parameters efficiently
                if 'FocalLength' in readable_exif:
                    metadata['focal_length_mm'] = float(readable_exif['FocalLength'])
                
                if 'FocalLengthIn35mmFilm' in readable_exif:
                    metadata['focal_length_35mm'] = float(readable_exif['FocalLengthIn35mmFilm'])
                
                if 'FNumber' in readable_exif:
                    metadata['aperture'] = float(readable_exif['FNumber'])
                
                # Handle ISO with fallback
                iso_value = readable_exif.get('ISOSpeedRatings') or readable_exif.get('ISO')
                if iso_value:
                    metadata['iso'] = int(iso_value)
                
                if 'ExposureTime' in readable_exif:
                    metadata['shutter_speed'] = float(readable_exif['ExposureTime'])
                
                # Camera information
                if 'Make' in readable_exif:
                    metadata['camera_make'] = readable_exif['Make']
                
                if 'Model' in readable_exif:
                    metadata['camera_model'] = readable_exif['Model']
                
                if 'LensModel' in readable_exif:
                    metadata['lens_model'] = readable_exif['LensModel']
                
                # Date/time
                if 'DateTime' in readable_exif:
                    metadata['datetime'] = readable_exif['DateTime']
                
                self._set_image_geometry(metadata, image_width, image_height)
            
        except Exception as e:
            metadata['error'] = str(e)
        
        return metadata
    
    def _extract_with_exifread(self, image_path, metadata):
        """
        Extract metadata using exifread library (better for DNG files)
        
        Parameters:
        -----------
        image_path : Path
            Path to the image file
        metadata : dict
            Metadata dictionary to populate
            
        Returns:
        --------
        dict : Updated metadata dictionary
        """
        try:
            with open(image_path, 'rb') as f:
                tags = exifread.process_file(f, details=False)
            
            # Extract GPS coordinates
            if 'GPS GPSLatitude' in tags and 'GPS GPSLatitudeRef' in tags:
                lat_dms = tags['GPS GPSLatitude'].values
                lat_ref = str(tags['GPS GPSLatitudeRef'])
                lat = self._dms_to_decimal(lat_dms, lat_ref)
                metadata['latitude'] = lat
            
            if 'GPS GPSLongitude' in tags and 'GPS GPSLongitudeRef' in tags:
                lon_dms = tags['GPS GPSLongitude'].values
                lon_ref = str(tags['GPS GPSLongitudeRef'])
                lon = self._dms_to_decimal(lon_dms, lon_ref)
                metadata['longitude'] = lon
            
            if 'GPS GPSAltitude' in tags:
                alt = float(tags['GPS GPSAltitude'].values[0])
                metadata['altitude'] = alt
            
            # Convert to UTM if we have coordinates
            if metadata['latitude'] and metadata['longitude']:
                utm_x, utm_y, utm_zone, utm_letter = self.convert_to_utm(
                    metadata['latitude'], metadata['longitude']
                )
                metadata['utm_x'] = utm_x
                metadata['utm_y'] = utm_y
                metadata['utm_zone'] = f"{utm_zone}{utm_letter}"
            
            # Extract camera parameters
            if 'EXIF FocalLength' in tags:
                focal = tags['EXIF FocalLength']
                metadata['focal_length_mm'] = float(focal.values[0])

            if 'EXIF FocalLengthIn35mmFilm' in tags:
                metadata['focal_length_35mm'] = float(tags['EXIF FocalLengthIn35mmFilm'].values[0])
            
            if 'EXIF FNumber' in tags:
                aperture = tags['EXIF FNumber']
                metadata['aperture'] = float(aperture.values[0])
            
            if 'EXIF ISOSpeedRatings' in tags:
                iso = tags['EXIF ISOSpeedRatings']
                metadata['iso'] = int(iso.values[0])
            
            if 'EXIF ExposureTime' in tags:
                shutter = tags['EXIF ExposureTime']
                metadata['shutter_speed'] = float(shutter.values[0])
            
            # Camera info
            if 'Image Make' in tags:
                metadata['camera_make'] = str(tags['Image Make'])
            
            if 'Image Model' in tags:
                metadata['camera_model'] = str(tags['Image Model'])
            
            if 'EXIF LensModel' in tags:
                metadata['lens_model'] = str(tags['EXIF LensModel'])
            
            # Date/time
            if 'EXIF DateTime' in tags:
                metadata['datetime'] = str(tags['EXIF DateTime'])
            elif 'Image DateTime' in tags:
                metadata['datetime'] = str(tags['Image DateTime'])
            
        except Exception as e:
            metadata['error'] = str(e)
        
        return metadata
    
    def _dms_to_decimal(self, dms, ref):
        """
        Convert DMS (degrees, minutes, seconds) to decimal degrees
        
        Parameters:
        -----------
        dms : list
            List of [degrees, minutes, seconds] as fractions
        ref : str
            Reference direction (N, S, E, W)
            
        Returns:
        --------
        float : Decimal degrees
        """
        try:
            degrees = float(dms[0])
            minutes = float(dms[1]) / 60.0
            seconds = float(dms[2]) / 3600.0
            
            decimal = degrees + minutes + seconds
            
            if ref in ['S', 'W']:
                decimal = -decimal
                
            return decimal
        except:
            return None
    
    def process_all_images(self, progress_callback=None):
        """
        Process all DNG files in the specified directory using parallel processing
        
        Parameters:
        -----------
        progress_callback : callable, optional
            Callback function to report progress (file_count, total_files, filename)
        
        Returns:
        --------
        pd.DataFrame : Complete metadata for all images
        """
        from photo_files import find_photos

        start_time = time.time()
        print(f"Processing images in: {self.image_dir}")
        
        dng_files = find_photos(self.image_dir)
        
        if not dng_files:
            print("No image files found in directory!")
            return pd.DataFrame()
        
        print(f"Found {len(dng_files)} images")
        print(f"Using {self.max_workers} parallel workers for processing")
        if self.auto_detect_camera:
            try:
                from camera_detect import candidate_photos, detect_from_photo
                detected = detect_from_photo((candidate_photos(self.image_dir) or dng_files)[0])
                if detected.get("sensor_width_mm"):
                    self.sensor_width_mm = float(detected["sensor_width_mm"])
                if detected.get("sensor_height_mm"):
                    self.sensor_height_mm = float(detected["sensor_height_mm"])
                print(f"Camera: {detected.get('name', 'unknown')}")
            except Exception as error:
                print(f"Camera detection skipped: {error}")
        
        # Process images in parallel
        metadata_results = []
        completed_count = 0
        
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            # Submit all tasks
            future_to_file = {
                executor.submit(self.process_single_image, file_path): file_path 
                for file_path in dng_files
            }
            
            # Collect results as they complete
            for future in future_to_file:
                try:
                    metadata = future.result()
                    if metadata is None:  # already reported by process_single_image
                        continue
                    metadata_results.append(metadata)
                    completed_count += 1
                    
                    file_path = future_to_file[future]
                    print(f"✓ Processed: {file_path.name}")
                    
                    # Call progress callback if provided
                    if progress_callback:
                        progress_callback(completed_count, len(dng_files), file_path.name)
                        
                except Exception as e:
                    file_path = future_to_file[future]
        
        # Convert to DataFrame
        df = pd.DataFrame(metadata_results)
        
        # Use relative altitude from XMP data (drone-dji:RelativeAltitude) instead of calculating
        if 'relative_altitude' in df.columns and not df['relative_altitude'].isna().all():
            # Rename to altitude_agl for consistency with existing code
            df['altitude_agl'] = df['relative_altitude']
            print(f"Using DJI RelativeAltitude from XMP data")
            print(f"Relative altitude range: {df['altitude_agl'].min():.1f}m to {df['altitude_agl'].max():.1f}m AGL")
        elif 'altitude' in df.columns and not df['altitude'].isna().all():
            # Fallback: calculate from GPS altitude if XMP relative altitude not available
            ground_elevation = df['altitude'].min()
            df['altitude_agl'] = df['altitude'] - ground_elevation
            df['relative_altitude'] = df['altitude_agl']
            print(f"Calculated AGL from GPS altitude (fallback)")
            print(f"Ground elevation reference: {ground_elevation:.1f}m MSL")
            print(f"Relative altitude range: {df['altitude_agl'].min():.1f}m to {df['altitude_agl'].max():.1f}m AGL")
        
        # Calculate flight heading from GPS track (since gimbal yaw not available)
        df = self._calculate_flight_heading(df)
        
        # Filter images based on gimbal pitch for nadir-only photogrammetry
        df = self._filter_nadir_images(df)
        
        df.to_csv(self.output_csv, index=False)
        
        processing_time = time.time() - start_time
        print(f"\nMetadata saved to: {self.output_csv}")
        print(f"Processing completed in {processing_time:.1f} seconds")
        print(f"Average: {processing_time/len(dng_files):.2f} seconds per image")
        
        # Print summary statistics
        self.print_summary(df)
        
        return df
    
    def process_all_images_sequential(self):
        """
        Process all DNG files sequentially (fallback method)
        
        Returns:
        --------
        pd.DataFrame : Complete metadata for all images
        """
        from photo_files import find_photos

        print(f"Processing images in: {self.image_dir}")
        
        dng_files = find_photos(self.image_dir)
        
        if not dng_files:
            print("No image files found in directory!")
            return pd.DataFrame()
        
        print(f"Found {len(dng_files)} images")
        
        # Process each image
        for i, image_path in enumerate(dng_files, 1):
            print(f"[{i}/{len(dng_files)}] Processing {image_path.name}")
            metadata = self.process_single_image(image_path)
            self.metadata_list.append(metadata)
        
        # Convert to DataFrame
        df = pd.DataFrame(self.metadata_list)
        
        # Save to CSV
        df.to_csv(self.output_csv, index=False)
        print(f"\nMetadata saved to: {self.output_csv}")
        
        # Print summary statistics
        self.print_summary(df)
        
        return df
    
    def print_summary(self, df):
        """
        Print summary statistics of the extracted metadata
        
        Parameters:
        -----------
        df : pd.DataFrame
            Metadata DataFrame
        """
        print("\n" + "="*50)
        print("METADATA EXTRACTION SUMMARY")
        print("="*50)
        
        print(f"Total images processed: {len(df)}")
        
        if 'error' in df.columns:
            error_count = df['error'].notna().sum()
            print(f"Images with errors: {error_count}")
        
        # GPS coverage
        if 'latitude' in df.columns:
            gps_count = df['latitude'].notna().sum()
            print(f"Images with GPS data: {gps_count} ({gps_count/len(df)*100:.1f}%)")
            
            if gps_count > 0:
                lat_range = df['latitude'].max() - df['latitude'].min()
                lon_range = df['longitude'].max() - df['longitude'].min()
                print(f"GPS coverage - Lat range: {lat_range:.6f}°, Lon range: {lon_range:.6f}°")
        
        # Camera parameters
        if 'focal_length_mm' in df.columns:
            focal_lengths = df['focal_length_mm'].dropna()
            if len(focal_lengths) > 0:
                print(f"Focal length range: {focal_lengths.min():.2f} - {focal_lengths.max():.2f} mm")
        
        # Image dimensions
        if 'raw_width' in df.columns:
            print(f"Image dimensions: {df['raw_width'].iloc[0]} x {df['raw_height'].iloc[0]} pixels")
        
        print("="*50)

def main():
    """
    Command-line interface for the DroneMetadataExtractor
    """
    import argparse
    
    parser = argparse.ArgumentParser(description='Extract metadata from DJI drone DNG images')
    parser.add_argument('--image_dir', type=str, required=True,
                       help='Directory containing DNG image files')
    parser.add_argument('--output_csv', type=str, default='image_metadata_with_xmp.csv',
                       help='Output CSV filename for metadata (default: image_metadata_with_xmp.csv)')
    parser.add_argument('--max_workers', type=int, default=4,
                       help='Maximum number of worker processes for parallel processing (default: 4)')
    
    args = parser.parse_args()
    
    # Initialize extractor
    extractor = DroneMetadataExtractor(
        image_directory=args.image_dir,
        output_csv=args.output_csv
    )
    
    # Process all images
    metadata_df = extractor.process_all_images()
    
    # Optional: Save additional outputs
    if not metadata_df.empty:
        # Save GPS coordinates for visualization
        gps_data = metadata_df[['filename', 'latitude', 'longitude', 'altitude']].dropna()
        if not gps_data.empty:
            gps_coords_file = args.output_csv.replace('.csv', '_gps_coordinates.csv')
            gps_data.to_csv(gps_coords_file, index=False)
            print(f"GPS coordinates saved to: {gps_coords_file}")
        
        # Save camera parameters
        camera_cols = [col for col in metadata_df.columns if 'focal' in col or 'principal' in col]
        if camera_cols:
            camera_params_file = args.output_csv.replace('.csv', '_camera_parameters.csv')
            camera_data = metadata_df[['filename'] + camera_cols].dropna()
            camera_data.to_csv(camera_params_file, index=False)
            print(f"Camera parameters saved to: {camera_params_file}")

if __name__ == "__main__":
    main()
