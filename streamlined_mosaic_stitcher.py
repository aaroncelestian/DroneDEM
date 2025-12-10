#!/usr/bin/env python3
"""
Streamlined 4-Step Mosaic Stitcher for Drone Imagery
Simplified approach focusing on essential steps:
1. Orient all images to point north
2. Place images along flight path using GPS
3. Feature matching between consecutive and nearby images
4. Optimize overlap positions
"""

import cv2
import numpy as np
import pandas as pd
from pathlib import Path
import logging
from typing import List, Tuple, Optional, Dict, Any
from PIL import Image, ImageDraw
import json
from math import radians, cos, sin, atan2, degrees, sqrt
import matplotlib.pyplot as plt
from scipy.spatial.distance import cdist
from scipy.optimize import minimize

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class StreamlinedMosaicStitcher:
    """
    Simplified 4-step mosaic stitcher for drone imagery
    """
    
    def __init__(self, metadata_csv: str, image_directory: str, max_images: int = None):
        """Initialize streamlined stitcher"""
        self.metadata_csv = metadata_csv
        self.image_directory = Path(image_directory)
        self.max_images = max_images
        self.df = None
        self.images = {}  # Store loaded images
        self.oriented_images = {}  # Store north-oriented images
        self.flight_positions = {}  # GPS-based positions
        self.feature_matches = {}  # Feature correspondences
        self.final_positions = {}  # Optimized positions
        self.flight_segments = []  # Separate flight segments
        self.isolated_images = []  # Images without matches
        self.gsd = 0.02  # Ground sample distance (meters/pixel) - estimate
        
    def load_metadata(self) -> pd.DataFrame:
        """Load and prepare metadata"""
        logger.info("Loading metadata...")
        self.df = pd.read_csv(self.metadata_csv)
        
        # Filter for valid GPS coordinates
        self.df = self.df.dropna(subset=['latitude', 'longitude']).copy()
        
        if self.df.empty:
            raise ValueError("No valid GPS coordinates found!")
            
        # Sort by timestamp for flight path order
        if 'datetime' in self.df.columns:
            try:
                # Try different datetime formats
                self.df['datetime'] = pd.to_datetime(self.df['datetime'], format='%Y:%m:%d %H:%M:%S')
            except:
                try:
                    self.df['datetime'] = pd.to_datetime(self.df['datetime'])
                except:
                    logger.warning("Could not parse datetime, using filename order")
                    pass
            
            if 'datetime' in self.df.columns and pd.api.types.is_datetime64_any_dtype(self.df['datetime']):
                self.df = self.df.sort_values('datetime').reset_index(drop=True)
        
        # Limit images if specified
        if self.max_images:
            self.df = self.df.head(self.max_images)
            
        logger.info(f"Loaded {len(self.df)} images with GPS data")
        return self.df
    
    def step1_orient_images_north(self):
        """Step 1: Orient all images so they are pointing north"""
        logger.info("Step 1: Orienting images to point north...")
        
        for idx, row in self.df.iterrows():
            filename = row['filename']
            image_path = self.image_directory / filename
            
            if not image_path.exists():
                logger.warning(f"Image not found: {image_path}")
                continue
                
            # Load image
            image = cv2.imread(str(image_path))
            if image is None:
                logger.warning(f"Could not load image: {image_path}")
                continue
                
            self.images[filename] = image
            
            # Get flight heading (drone's orientation when photo was taken)
            flight_heading = row.get('flight_heading', 0)
            
            # Calculate rotation needed to point north
            # North is 0 degrees, so we need to rotate by negative heading
            rotation_angle = -flight_heading
            
            # Rotate image to point north
            height, width = image.shape[:2]
            center = (width // 2, height // 2)
            
            # Create rotation matrix
            rotation_matrix = cv2.getRotationMatrix2D(center, rotation_angle, 1.0)
            
            # Calculate new dimensions to fit rotated image
            cos_angle = abs(rotation_matrix[0, 0])
            sin_angle = abs(rotation_matrix[0, 1])
            new_width = int((height * sin_angle) + (width * cos_angle))
            new_height = int((height * cos_angle) + (width * sin_angle))
            
            # Adjust translation to center the rotated image
            rotation_matrix[0, 2] += (new_width / 2) - center[0]
            rotation_matrix[1, 2] += (new_height / 2) - center[1]
            
            # Apply rotation
            oriented_image = cv2.warpAffine(image, rotation_matrix, (new_width, new_height))
            self.oriented_images[filename] = oriented_image
            
            logger.debug(f"Oriented {filename}: rotated {rotation_angle:.1f}° to point north")
        
        logger.info(f"Step 1 complete: Oriented {len(self.oriented_images)} images to north")
    
    def detect_flight_segments(self):
        """Detect separate flight segments based on temporal and spatial gaps"""
        logger.info("Detecting flight segments...")
        
        if len(self.df) < 2:
            self.flight_segments = [list(self.df['filename'])]
            return
        
        segments = []
        current_segment = [self.df.iloc[0]['filename']]
        
        for i in range(1, len(self.df)):
            prev_row = self.df.iloc[i-1]
            curr_row = self.df.iloc[i]
            
            # Calculate time gap (if datetime available)
            time_gap = 0
            if 'datetime' in self.df.columns and pd.api.types.is_datetime64_any_dtype(self.df['datetime']):
                time_gap = (curr_row['datetime'] - prev_row['datetime']).total_seconds()
            
            # Calculate spatial gap
            if 'utm_x' in self.df.columns and 'utm_y' in self.df.columns:
                spatial_gap = np.sqrt(
                    (curr_row['utm_x'] - prev_row['utm_x'])**2 + 
                    (curr_row['utm_y'] - prev_row['utm_y'])**2
                )
            else:
                # Approximate from lat/lon
                lat_diff = curr_row['latitude'] - prev_row['latitude']
                lon_diff = curr_row['longitude'] - prev_row['longitude']
                spatial_gap = np.sqrt(lat_diff**2 + lon_diff**2) * 111000  # rough meters
            
            # Detect gap (30 second time gap OR 200 meter spatial gap)
            is_gap = (time_gap > 30) or (spatial_gap > 200)
            
            if is_gap:
                # Start new segment
                segments.append(current_segment)
                current_segment = [curr_row['filename']]
                logger.info(f"Flight gap detected: {time_gap:.1f}s, {spatial_gap:.1f}m")
            else:
                current_segment.append(curr_row['filename'])
        
        # Add final segment
        segments.append(current_segment)
        self.flight_segments = segments
        
        logger.info(f"Detected {len(segments)} flight segments: {[len(s) for s in segments]} images each")
    
    def step2_place_along_flight_path(self):
        """Step 2: Place images along flight path using GPS coordinates"""
        logger.info("Step 2: Placing images along flight path...")
        
        # First detect flight segments
        self.detect_flight_segments()
        
        # Convert GPS to local coordinate system (UTM-like)
        if 'utm_x' in self.df.columns and 'utm_y' in self.df.columns:
            # Use existing UTM coordinates
            utm_coords = self.df[['utm_x', 'utm_y']].values
        else:
            # Convert lat/lon to approximate local coordinates
            lat_center = self.df['latitude'].mean()
            lon_center = self.df['longitude'].mean()
            
            utm_coords = []
            for _, row in self.df.iterrows():
                # Simple conversion to meters from center point
                lat_diff = row['latitude'] - lat_center
                lon_diff = row['longitude'] - lon_center
                
                # Approximate conversion (111000 m per degree)
                x = lon_diff * 111000 * cos(radians(lat_center))
                y = lat_diff * 111000
                utm_coords.append([x, y])
            
            utm_coords = np.array(utm_coords)
        
        # Calculate image positions in pixel space
        # Estimate ground coverage per image based on altitude and sensor
        for idx, row in self.df.iterrows():
            filename = row['filename']
            if filename not in self.oriented_images:
                continue
                
            # Get UTM coordinates
            utm_x, utm_y = utm_coords[idx]
            
            # Convert to pixel coordinates (scale to reasonable mosaic size)
            pixel_x = int(utm_x / self.gsd)
            pixel_y = int(-utm_y / self.gsd)  # Negative Y for image coordinates
            
            self.flight_positions[filename] = (pixel_x, pixel_y)
            
        logger.info(f"Step 2 complete: Positioned {len(self.flight_positions)} images in {len(self.flight_segments)} flight segments")
    
    def step3_feature_matching(self):
        """Step 3: Feature matching between consecutive and nearby images"""
        logger.info("Step 3: Feature matching between consecutive and nearby images...")
        
        # Initialize SIFT detector with reduced features for performance
        sift = cv2.SIFT_create(nfeatures=500)  # Reduced from 1000
        
        # Create FLANN matcher
        FLANN_INDEX_KDTREE = 1
        index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
        search_params = dict(checks=50)
        flann = cv2.FlannBasedMatcher(index_params, search_params)
        
        filenames = list(self.oriented_images.keys())
        
        # Extract features for all images with progress tracking
        features = {}
        total_images = len(filenames)
        for i, filename in enumerate(filenames):
            logger.info(f"Extracting features from image {i+1}/{total_images}: {filename}")
            image = self.oriented_images[filename]
            
            # Resize image for faster processing if too large
            height, width = image.shape[:2]
            if max(height, width) > 2000:
                scale = 2000 / max(height, width)
                new_width = int(width * scale)
                new_height = int(height * scale)
                image = cv2.resize(image, (new_width, new_height))
                logger.debug(f"Resized {filename} from {width}x{height} to {new_width}x{new_height}")
            
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            keypoints, descriptors = sift.detectAndCompute(gray, None)
            features[filename] = (keypoints, descriptors)
            logger.info(f"Extracted {len(keypoints) if keypoints else 0} features from {filename}")
        
        # Match features within flight segments and between nearby segments
        total_pairs = 0
        processed_pairs = 0
        
        # Count total pairs for progress tracking
        for segment_idx, segment in enumerate(self.flight_segments):
            segment_filenames = [f for f in segment if f in features and features[f][1] is not None]
            for i in range(len(segment_filenames)):
                total_pairs += min(3, len(segment_filenames) - i - 1)  # Next 3 images
        
        logger.info(f"Starting feature matching for {total_pairs} image pairs...")
        
        for segment_idx, segment in enumerate(self.flight_segments):
            segment_filenames = [f for f in segment if f in features and features[f][1] is not None]
            logger.info(f"Processing segment {segment_idx + 1}/{len(self.flight_segments)} with {len(segment_filenames)} images")
            
            # Match within segment
            for i, filename1 in enumerate(segment_filenames):
                # Match with next few images in same segment (reduced from 4 to 2 for performance)
                for j in range(i + 1, min(i + 3, len(segment_filenames))):
                    filename2 = segment_filenames[j]
                    processed_pairs += 1
                    logger.info(f"Matching pair {processed_pairs}/{total_pairs}: {filename1} <-> {filename2}")
                    self._match_image_pair(filename1, filename2, features, flann)
            
            # Match with next segment (bridge gaps)
            if segment_idx < len(self.flight_segments) - 1:
                next_segment = self.flight_segments[segment_idx + 1]
                next_segment_filenames = [f for f in next_segment if f in features and features[f][1] is not None]
                
                if segment_filenames and next_segment_filenames:
                    # Try to match last images of current segment with first images of next segment
                    for filename1 in segment_filenames[-2:]:  # Last 2 images
                        for filename2 in next_segment_filenames[:2]:  # First 2 images
                            self._match_image_pair(filename1, filename2, features, flann)
        
        # Identify isolated images (no matches)
        matched_images = set()
        for match_key in self.feature_matches.keys():
            filename1, filename2 = match_key.split('|||')
            matched_images.add(filename1)
            matched_images.add(filename2)
        
        all_images = set(self.oriented_images.keys())
        self.isolated_images = list(all_images - matched_images)
        
        if self.isolated_images:
            logger.warning(f"Found {len(self.isolated_images)} isolated images without matches: {self.isolated_images}")
        
        logger.info(f"Step 3 complete: Found {len(self.feature_matches)} image pairs with good matches")
    
    def _match_image_pair(self, filename1: str, filename2: str, features: dict, flann):
        """Helper method to match a pair of images"""
        if features[filename1][1] is None or features[filename2][1] is None:
            logger.debug(f"Skipping {filename1} <-> {filename2}: missing descriptors")
            return
        
        # Check descriptor dimensions
        desc1, desc2 = features[filename1][1], features[filename2][1]
        if desc1.shape[0] < 2 or desc2.shape[0] < 2:
            logger.debug(f"Skipping {filename1} <-> {filename2}: insufficient features")
            return
        
        # Match descriptors with timeout protection
        try:
            logger.debug(f"Matching {desc1.shape[0]} vs {desc2.shape[0]} descriptors")
            matches = flann.knnMatch(desc1, desc2, k=2)
        except cv2.error as e:
            logger.warning(f"FLANN matching failed for {filename1} <-> {filename2}: {e}")
            return  # Skip if matching fails
        except Exception as e:
            logger.warning(f"Unexpected error matching {filename1} <-> {filename2}: {e}")
            return
        
        # Apply Lowe's ratio test
        good_matches = []
        for match_pair in matches:
            if len(match_pair) == 2:
                m, n = match_pair
                if m.distance < 0.7 * n.distance:
                    good_matches.append(m)
        
        if len(good_matches) > 5:  # Reduced threshold for better performance
            # Store match information
            match_key = f"{filename1}|||{filename2}"
            self.feature_matches[match_key] = {
                'matches': good_matches,
                'kp1': features[filename1][0],
                'kp2': features[filename2][0],
                'count': len(good_matches)
            }
            logger.info(f"✅ Found {len(good_matches)} good matches between {filename1} and {filename2}")
        else:
            logger.debug(f"❌ Only {len(good_matches)} matches between {filename1} and {filename2} (below threshold)")
                
    
    def step4_optimize_overlap(self):
        """Step 4: Optimize image positions for better overlap"""
        logger.info("Step 4: Optimizing image positions for overlap...")
        
        # Start with GPS positions
        self.final_positions = self.flight_positions.copy()
        
        # Handle isolated images - keep them at GPS positions
        for isolated_image in self.isolated_images:
            if isolated_image in self.flight_positions:
                logger.info(f"Isolated image {isolated_image} will use GPS position only")
        
        # Optimize positions based on feature matches
        filenames = list(self.final_positions.keys())
        
        def position_cost(positions):
            """Cost function for position optimization"""
            cost = 0
            pos_dict = {}
            
            # Reshape positions back to dictionary
            for i, filename in enumerate(filenames):
                pos_dict[filename] = (positions[i*2], positions[i*2+1])
            
            # Cost based on feature match consistency
            for match_key, match_data in self.feature_matches.items():
                filename1, filename2 = match_key.split('|||')
                if filename1 not in pos_dict or filename2 not in pos_dict:
                    continue
                
                pos1 = pos_dict[filename1]
                pos2 = pos_dict[filename2]
                
                # Calculate expected offset based on feature matches
                matches = match_data['matches']
                kp1 = match_data['kp1']
                kp2 = match_data['kp2']
                
                if len(matches) > 5:
                    # Get matched point coordinates
                    pts1 = np.float32([kp1[m.queryIdx].pt for m in matches])
                    pts2 = np.float32([kp2[m.trainIdx].pt for m in matches])
                    
                    # Calculate median offset
                    offsets = pts2 - pts1
                    median_offset = np.median(offsets, axis=0)
                    
                    # Expected position difference
                    expected_diff = (pos2[0] - pos1[0], pos2[1] - pos1[1])
                    
                    # Cost is difference between expected and actual offset
                    offset_error = np.linalg.norm(median_offset - expected_diff)
                    cost += offset_error * len(matches)  # Weight by number of matches
            
            return cost
        
        # Flatten positions for optimization
        initial_positions = []
        for filename in filenames:
            pos = self.final_positions[filename]
            initial_positions.extend([pos[0], pos[1]])
        
        # Optimize positions
        if self.feature_matches:  # Only optimize if we have matches
            result = minimize(position_cost, initial_positions, method='BFGS')
            
            if result.success:
                # Update positions with optimized values
                optimized_positions = result.x
                for i, filename in enumerate(filenames):
                    self.final_positions[filename] = (
                        optimized_positions[i*2], 
                        optimized_positions[i*2+1]
                    )
                logger.info("Position optimization successful")
            else:
                logger.warning("Position optimization failed, using GPS positions")
        
        logger.info("Step 4 complete: Image positions optimized for overlap")
    
    def create_mosaic(self, output_path: str, scale_factor: float = 0.05):  # Reduced scale for performance
        """Create the final mosaic image"""
        logger.info("Creating final mosaic...")
        
        if not self.final_positions:
            raise ValueError("No positioned images available. Run the 4-step process first.")
        
        # Calculate mosaic bounds
        min_x = min(pos[0] for pos in self.final_positions.values())
        max_x = max(pos[0] for pos in self.final_positions.values())
        min_y = min(pos[1] for pos in self.final_positions.values())
        max_y = max(pos[1] for pos in self.final_positions.values())
        
        # Add padding for image dimensions
        padding = 2000  # pixels
        min_x -= padding
        max_x += padding
        min_y -= padding
        max_y += padding
        
        # Create mosaic canvas
        mosaic_width = int((max_x - min_x) * scale_factor)
        mosaic_height = int((max_y - min_y) * scale_factor)
        mosaic = np.zeros((mosaic_height, mosaic_width, 3), dtype=np.uint8)
        
        logger.info(f"Mosaic dimensions: {mosaic_width} x {mosaic_height}")
        
        # Place images in mosaic
        for filename, (pos_x, pos_y) in self.final_positions.items():
            if filename not in self.oriented_images:
                continue
                
            image = self.oriented_images[filename]
            
            # Scale image
            scaled_height = int(image.shape[0] * scale_factor)
            scaled_width = int(image.shape[1] * scale_factor)
            scaled_image = cv2.resize(image, (scaled_width, scaled_height))
            
            # Calculate position in mosaic
            mosaic_x = int((pos_x - min_x) * scale_factor)
            mosaic_y = int((pos_y - min_y) * scale_factor)
            
            # Place image (simple overlay for now)
            end_x = min(mosaic_x + scaled_width, mosaic_width)
            end_y = min(mosaic_y + scaled_height, mosaic_height)
            
            if mosaic_x >= 0 and mosaic_y >= 0 and mosaic_x < mosaic_width and mosaic_y < mosaic_height:
                # Simple placement - later images overwrite earlier ones
                img_end_x = end_x - mosaic_x
                img_end_y = end_y - mosaic_y
                
                try:
                    mosaic[mosaic_y:end_y, mosaic_x:end_x] = scaled_image[:img_end_y, :img_end_x]
                    logger.debug(f"Placed {filename} at ({mosaic_x}, {mosaic_y})")
                except Exception as e:
                    logger.warning(f"Failed to place {filename}: {e}")
        
        # Save mosaic
        cv2.imwrite(output_path, mosaic)
        logger.info(f"Mosaic saved to {output_path}")
        
        return mosaic
    
    def run_complete_pipeline(self, output_path: str = "streamlined_mosaic.jpg"):
        """Run the complete 4-step pipeline"""
        logger.info("Starting streamlined 4-step mosaic pipeline...")
        
        # Load metadata
        self.load_metadata()
        
        # Step 1: Orient images north
        self.step1_orient_images_north()
        
        # Step 2: Place along flight path
        self.step2_place_along_flight_path()
        
        # Step 3: Feature matching
        self.step3_feature_matching()
        
        # Step 4: Optimize overlap
        self.step4_optimize_overlap()
        
        # Create final mosaic
        mosaic = self.create_mosaic(output_path)
        
        logger.info("Streamlined pipeline complete!")
        return mosaic
    
    def generate_report(self) -> Dict[str, Any]:
        """Generate processing report"""
        report = {
            'total_images': len(self.df) if self.df is not None else 0,
            'oriented_images': len(self.oriented_images),
            'positioned_images': len(self.flight_positions),
            'feature_matches': len(self.feature_matches),
            'final_positions': len(self.final_positions),
            'flight_segments': len(self.flight_segments),
            'isolated_images': len(self.isolated_images)
        }
        
        if self.feature_matches:
            match_counts = [data['count'] for data in self.feature_matches.values()]
            report['avg_matches_per_pair'] = np.mean(match_counts)
            report['total_feature_matches'] = sum(match_counts)
        
        return report

def main():
    """Test the streamlined stitcher"""
    # Configuration
    metadata_csv = "image_metadata_with_xmp_corrected.csv"
    image_directory = "/Users/aaroncelestian/Library/CloudStorage/Dropbox/Data/Drone/DJI_002"
    output_path = "streamlined_mosaic_test.jpg"
    max_images = 10  # Reduced for performance testing
    
    # Create stitcher
    stitcher = StreamlinedMosaicStitcher(
        metadata_csv=metadata_csv,
        image_directory=image_directory,
        max_images=max_images
    )
    
    try:
        # Run pipeline
        mosaic = stitcher.run_complete_pipeline(output_path)
        
        # Generate report
        report = stitcher.generate_report()
        print("\nProcessing Report:")
        for key, value in report.items():
            print(f"{key}: {value}")
        
        print(f"\nMosaic saved to: {output_path}")
        
    except Exception as e:
        logger.error(f"Pipeline failed: {e}")
        raise

if __name__ == "__main__":
    main()