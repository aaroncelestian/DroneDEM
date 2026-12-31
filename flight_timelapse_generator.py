#!/usr/bin/env python3
"""
Flight Time-lapse Video Generator

Creates time-lapse videos from drone survey flights, showing the progression
of image capture with optional flight path overlays and metadata displays.

Author: DroneDEM Processing Suite
"""

import os
import sys
import cv2
import numpy as np
import pandas as pd
from datetime import datetime
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.backends.backend_agg import FigureCanvasAgg
import argparse
from pathlib import Path
import logging
from typing import List, Tuple, Optional, Dict
import rawpy
from PIL import Image, ImageDraw, ImageFont
import tempfile
import shutil

class FlightTimelapseGenerator:
    """Generate time-lapse videos from drone survey flights."""
    
    def __init__(self, image_directory: str, metadata_csv: str, output_directory: str = None):
        """
        Initialize the time-lapse generator.
        
        Args:
            image_directory: Directory containing drone images
            metadata_csv: CSV file with image metadata including GPS coordinates
            output_directory: Directory for output files (default: same as image_directory)
        """
        self.image_directory = Path(image_directory)
        self.metadata_csv = metadata_csv
        self.output_directory = Path(output_directory) if output_directory else self.image_directory.parent
        
        # Video parameters
        self.fps = 10
        self.frame_width = 1920
        self.frame_height = 1080
        self.video_codec = 'mp4v'
        
        # Display parameters
        self.show_flight_path = True
        self.show_metadata = True
        self.show_progress = True
        self.max_images = None  # None for all images
        
        # Internal state
        self.metadata_df = None
        self.sorted_images = []
        self.flight_bounds = None
        
        # Setup logging
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)
        
    def load_metadata(self) -> bool:
        """Load and process image metadata."""
        try:
            self.metadata_df = pd.read_csv(self.metadata_csv)
            
            # Parse timestamps from filenames
            self.metadata_df['timestamp'] = self.metadata_df['filename'].apply(self._parse_timestamp)
            
            # Filter out images without valid timestamps or coordinates
            valid_mask = (
                self.metadata_df['timestamp'].notna() &
                self.metadata_df['latitude'].notna() &
                self.metadata_df['longitude'].notna()
            )
            self.metadata_df = self.metadata_df[valid_mask].copy()
            
            # Sort by timestamp
            self.metadata_df = self.metadata_df.sort_values('timestamp').reset_index(drop=True)
            
            # Calculate flight bounds for visualization
            self._calculate_flight_bounds()
            
            self.logger.info(f"Loaded metadata for {len(self.metadata_df)} images")
            return True
            
        except Exception as e:
            self.logger.error(f"Error loading metadata: {e}")
            return False
    
    def _parse_timestamp(self, filename: str) -> Optional[datetime]:
        """Parse timestamp from DJI filename format."""
        try:
            # Extract timestamp from filename like DJI_20250910080948_0021_D.DNG
            parts = filename.split('_')
            if len(parts) >= 2:
                timestamp_str = parts[1]  # 20250910080948
                return datetime.strptime(timestamp_str, '%Y%m%d%H%M%S')
        except Exception:
            pass
        return None
    
    def _calculate_flight_bounds(self):
        """Calculate geographic bounds of the flight for visualization."""
        if self.metadata_df is not None and len(self.metadata_df) > 0:
            self.flight_bounds = {
                'min_lat': self.metadata_df['latitude'].min(),
                'max_lat': self.metadata_df['latitude'].max(),
                'min_lon': self.metadata_df['longitude'].min(),
                'max_lon': self.metadata_df['longitude'].max()
            }
            
            # Add padding
            lat_range = self.flight_bounds['max_lat'] - self.flight_bounds['min_lat']
            lon_range = self.flight_bounds['max_lon'] - self.flight_bounds['min_lon']
            padding = max(lat_range, lon_range) * 0.1
            
            self.flight_bounds['min_lat'] -= padding
            self.flight_bounds['max_lat'] += padding
            self.flight_bounds['min_lon'] -= padding
            self.flight_bounds['max_lon'] += padding
    
    def _load_and_process_image(self, image_path: Path) -> Optional[np.ndarray]:
        """Load and process a drone image (DNG or JPEG)."""
        try:
            if image_path.suffix.lower() == '.dng':
                # Process DNG file
                with rawpy.imread(str(image_path)) as raw:
                    # Use auto white balance and exposure
                    rgb = raw.postprocess(
                        use_camera_wb=True,
                        half_size=True,  # Faster processing
                        no_auto_bright=False,
                        output_bps=8
                    )
                return rgb
            else:
                # Load regular image file
                image = cv2.imread(str(image_path))
                if image is not None:
                    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        except Exception as e:
            self.logger.warning(f"Could not load image {image_path}: {e}")
        return None
    
    def _create_flight_path_overlay(self, current_index: int) -> np.ndarray:
        """Create flight path visualization overlay."""
        fig, ax = plt.subplots(figsize=(6, 4), dpi=100)
        
        if self.flight_bounds is None:
            return np.zeros((400, 600, 3), dtype=np.uint8)
        
        # Plot full flight path
        ax.plot(self.metadata_df['longitude'], self.metadata_df['latitude'], 
                'b-', alpha=0.3, linewidth=1, label='Flight path')
        
        # Plot completed path
        if current_index > 0:
            completed_df = self.metadata_df.iloc[:current_index+1]
            ax.plot(completed_df['longitude'], completed_df['latitude'], 
                    'g-', linewidth=2, label='Completed')
        
        # Plot current position
        current_row = self.metadata_df.iloc[current_index]
        ax.plot(current_row['longitude'], current_row['latitude'], 
                'ro', markersize=8, label='Current position')
        
        # Set bounds and labels
        ax.set_xlim(self.flight_bounds['min_lon'], self.flight_bounds['max_lon'])
        ax.set_ylim(self.flight_bounds['min_lat'], self.flight_bounds['max_lat'])
        ax.set_xlabel('Longitude')
        ax.set_ylabel('Latitude')
        ax.set_title('Flight Progress')
        ax.legend(loc='upper right', fontsize=8)
        ax.grid(True, alpha=0.3)
        
        # Convert to numpy array
        canvas = FigureCanvasAgg(fig)
        canvas.draw()
        buf = np.frombuffer(canvas.tostring_rgb(), dtype=np.uint8)
        buf = buf.reshape(canvas.get_width_height()[::-1] + (3,))
        
        plt.close(fig)
        return buf
    
    def _add_metadata_overlay(self, frame: np.ndarray, current_index: int) -> np.ndarray:
        """Add metadata text overlay to frame."""
        current_row = self.metadata_df.iloc[current_index]
        
        # Convert to PIL for text rendering
        pil_image = Image.fromarray(frame)
        draw = ImageDraw.Draw(pil_image)
        
        try:
            # Try to load a font
            font_large = ImageFont.truetype("/System/Library/Fonts/Arial.ttf", 24)
            font_small = ImageFont.truetype("/System/Library/Fonts/Arial.ttf", 18)
        except:
            # Fallback to default font
            font_large = ImageFont.load_default()
            font_small = ImageFont.load_default()
        
        # Prepare metadata text
        timestamp = current_row['timestamp'].strftime('%Y-%m-%d %H:%M:%S')
        lat = f"{current_row['latitude']:.6f}"
        lon = f"{current_row['longitude']:.6f}"
        alt = f"{current_row['altitude']:.1f}m" if 'altitude' in current_row else "N/A"
        progress = f"{current_index + 1}/{len(self.metadata_df)}"
        
        # Text with background
        texts = [
            f"Time: {timestamp}",
            f"Position: {lat}, {lon}",
            f"Altitude: {alt}",
            f"Image: {progress}"
        ]
        
        # Draw text with background
        y_offset = 20
        for text in texts:
            # Get text size
            bbox = draw.textbbox((0, 0), text, font=font_small)
            text_width = bbox[2] - bbox[0]
            text_height = bbox[3] - bbox[1]
            
            # Draw background rectangle
            draw.rectangle([10, y_offset, 20 + text_width, y_offset + text_height + 5], 
                          fill=(0, 0, 0, 180))
            
            # Draw text
            draw.text((15, y_offset), text, fill=(255, 255, 255), font=font_small)
            y_offset += text_height + 10
        
        return np.array(pil_image)
    
    def _create_composite_frame(self, image: np.ndarray, current_index: int) -> np.ndarray:
        """Create composite frame with image, flight path, and metadata."""
        # Resize main image to fit in frame
        img_height, img_width = image.shape[:2]
        
        # Calculate scaling to fit in left portion of frame
        available_width = int(self.frame_width * 0.7)  # 70% for main image
        available_height = self.frame_height
        
        scale_w = available_width / img_width
        scale_h = available_height / img_height
        scale = min(scale_w, scale_h)
        
        new_width = int(img_width * scale)
        new_height = int(img_height * scale)
        
        resized_image = cv2.resize(image, (new_width, new_height))
        
        # Create composite frame
        composite = np.zeros((self.frame_height, self.frame_width, 3), dtype=np.uint8)
        
        # Place main image (centered vertically)
        y_offset = (self.frame_height - new_height) // 2
        composite[y_offset:y_offset + new_height, :new_width] = resized_image
        
        # Add flight path overlay if enabled
        if self.show_flight_path:
            flight_overlay = self._create_flight_path_overlay(current_index)
            overlay_height, overlay_width = flight_overlay.shape[:2]
            
            # Place in top right
            x_start = self.frame_width - overlay_width - 10
            y_start = 10
            
            if x_start > 0 and y_start + overlay_height < self.frame_height:
                composite[y_start:y_start + overlay_height, 
                         x_start:x_start + overlay_width] = flight_overlay
        
        # Add metadata overlay if enabled
        if self.show_metadata:
            composite = self._add_metadata_overlay(composite, current_index)
        
        return composite
    
    def generate_timelapse(self, 
                          fps: int = 10,
                          max_images: Optional[int] = None,
                          output_filename: str = "flight_timelapse.mp4") -> bool:
        """
        Generate time-lapse video from drone images.
        
        Args:
            fps: Frames per second for output video
            max_images: Maximum number of images to process (None for all)
            output_filename: Name of output video file
            
        Returns:
            True if successful, False otherwise
        """
        if not self.load_metadata():
            return False
        
        self.fps = fps
        self.max_images = max_images
        
        # Limit images if specified
        if max_images and max_images < len(self.metadata_df):
            self.metadata_df = self.metadata_df.iloc[:max_images].copy()
        
        output_path = self.output_directory / output_filename
        
        # Initialize video writer
        fourcc = cv2.VideoWriter_fourcc(*self.video_codec)
        video_writer = cv2.VideoWriter(
            str(output_path), fourcc, self.fps, 
            (self.frame_width, self.frame_height)
        )
        
        if not video_writer.isOpened():
            self.logger.error("Could not open movie writer")
            return False
        
        self.logger.info(f"Generating time-lapse movie with {len(self.metadata_df)} frames at {fps} FPS")
        
        try:
            for index, row in self.metadata_df.iterrows():
                image_path = self.image_directory / row['filename']
                
                if not image_path.exists():
                    self.logger.warning(f"Image not found: {image_path}")
                    continue
                
                # Load and process image
                image = self._load_and_process_image(image_path)
                if image is None:
                    continue
                
                # Create composite frame
                frame = self._create_composite_frame(image, index)
                
                # Convert RGB to BGR for OpenCV
                frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                
                # Write frame to video
                video_writer.write(frame_bgr)
                
                # Progress update
                if (index + 1) % 50 == 0:
                    self.logger.info(f"Processed {index + 1}/{len(self.metadata_df)} frames")
            
            video_writer.release()
            self.logger.info(f"Time-lapse movie saved to: {output_path}")
            
            # Generate summary report
            self._generate_report(output_path, len(self.metadata_df))
            
            return True
            
        except Exception as e:
            self.logger.error(f"Error generating time-lapse: {e}")
            video_writer.release()
            return False
    
    def _generate_report(self, video_path: Path, frame_count: int):
        """Generate a summary report of the time-lapse generation."""
        report_path = video_path.with_suffix('.txt')
        
        if self.metadata_df is not None and len(self.metadata_df) > 0:
            start_time = self.metadata_df['timestamp'].min()
            end_time = self.metadata_df['timestamp'].max()
            duration = end_time - start_time
            
            report_content = f"""Flight Time-lapse Generation Report
=====================================

Movie File: {video_path.name}
Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

Flight Details:
- Total Images Processed: {frame_count}
- Flight Start: {start_time.strftime('%Y-%m-%d %H:%M:%S')}
- Flight End: {end_time.strftime('%Y-%m-%d %H:%M:%S')}
- Flight Duration: {duration}
- Movie Duration: {frame_count / self.fps:.1f} seconds
- Movie Frame Rate: {self.fps} FPS

Geographic Coverage:
- Latitude Range: {self.flight_bounds['min_lat']:.6f} to {self.flight_bounds['max_lat']:.6f}
- Longitude Range: {self.flight_bounds['min_lon']:.6f} to {self.flight_bounds['max_lon']:.6f}

Movie Settings:
- Resolution: {self.frame_width}x{self.frame_height}
- Codec: {self.video_codec}
- Flight Path Overlay: {'Enabled' if self.show_flight_path else 'Disabled'}
- Metadata Overlay: {'Enabled' if self.show_metadata else 'Disabled'}
"""
            
            with open(report_path, 'w') as f:
                f.write(report_content)
            
            self.logger.info(f"Report saved to: {report_path}")


def main():
    """Command-line interface for the time-lapse generator."""
    parser = argparse.ArgumentParser(description='Generate time-lapse movie from drone survey flights')
    
    parser.add_argument('image_directory', help='Directory containing drone images')
    parser.add_argument('metadata_csv', help='CSV file with image metadata')
    parser.add_argument('--output-dir', help='Output directory (default: parent of image directory)')
    parser.add_argument('--fps', type=int, default=10, help='Movie frame rate (default: 10)')
    parser.add_argument('--max-images', type=int, help='Maximum number of images to process')
    parser.add_argument('--output-name', default='flight_timelapse.mp4', help='Output movie filename')
    parser.add_argument('--no-flight-path', action='store_true', help='Disable flight path overlay')
    parser.add_argument('--no-metadata', action='store_true', help='Disable metadata overlay')
    parser.add_argument('--resolution', default='1920x1080', help='Movie resolution (WIDTHxHEIGHT)')
    
    args = parser.parse_args()
    
    # Parse resolution
    try:
        width, height = map(int, args.resolution.split('x'))
    except ValueError:
        print("Invalid resolution format. Use WIDTHxHEIGHT (e.g., 1920x1080)")
        return 1
    
    # Create generator
    generator = FlightTimelapseGenerator(
        args.image_directory,
        args.metadata_csv,
        args.output_dir
    )
    
    # Configure settings
    generator.frame_width = width
    generator.frame_height = height
    generator.show_flight_path = not args.no_flight_path
    generator.show_metadata = not args.no_metadata
    
    # Generate time-lapse
    success = generator.generate_timelapse(
        fps=args.fps,
        max_images=args.max_images,
        output_filename=args.output_name
    )
    
    return 0 if success else 1


if __name__ == '__main__':
    sys.exit(main())
