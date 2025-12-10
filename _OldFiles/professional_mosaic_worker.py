#!/usr/bin/env python3
"""
Professional Mosaic Worker for GUI Integration
Background thread worker for satellite-quality mosaic generation
"""

from PySide6.QtCore import QThread, Signal
from pathlib import Path
import logging
from professional_mosaic_generator import ProfessionalMosaicGenerator

logger = logging.getLogger(__name__)

class ProfessionalMosaicWorker(QThread):
    """Worker thread for professional mosaic generation"""
    
    progress_updated = Signal(int, str)
    log_message = Signal(str)
    mosaic_completed = Signal(dict)  # Output paths dict
    mosaic_failed = Signal(str)      # Error message
    
    def __init__(self, metadata_csv, image_directory, output_dir, 
                 project_name="professional_mosaic", max_images=None):
        super().__init__()
        self.metadata_csv = metadata_csv
        self.image_directory = image_directory
        self.output_dir = output_dir
        self.project_name = project_name
        self.max_images = max_images
        self.should_stop = False
    
    def run(self):
        """Run professional mosaic generation in background thread"""
        try:
            self.log_message.emit("Initializing professional mosaic generator...")
            self.progress_updated.emit(5, "Setting up mosaic generator...")
            
            # Initialize generator
            generator = ProfessionalMosaicGenerator(
                metadata_csv=self.metadata_csv,
                image_directory=self.image_directory,
                max_images=self.max_images
            )
            
            if self.should_stop:
                return
            
            self.progress_updated.emit(15, "Loading and filtering metadata...")
            self.log_message.emit("Loading nadir images from metadata...")
            
            # Load metadata
            df = generator.load_metadata()
            self.log_message.emit(f"Loaded {len(df)} nadir images for mosaic")
            
            if self.should_stop:
                return
            
            self.progress_updated.emit(25, "Calculating mosaic bounds...")
            generator.calculate_mosaic_bounds()
            
            if self.should_stop:
                return
            
            self.progress_updated.emit(35, "Creating satellite-quality mosaic...")
            self.log_message.emit("Generating professional mosaic with advanced blending...")
            
            # Generate mosaics
            output_paths = generator.save_professional_mosaic(
                output_dir=self.output_dir,
                project_name=self.project_name
            )
            
            if self.should_stop:
                return
            
            self.progress_updated.emit(100, "Professional mosaic completed")
            self.log_message.emit("✅ Professional satellite-quality mosaic created successfully")
            
            # Add quality information to output
            output_paths['quality_info'] = {
                'images_processed': len(df),
                'features': [
                    'Advanced histogram matching',
                    'CLAHE contrast enhancement', 
                    'Feathered edge blending',
                    'Multiband pyramid blending',
                    'Bilateral noise filtering',
                    'Final sharpening enhancement'
                ]
            }
            
            self.mosaic_completed.emit(output_paths)
            
        except Exception as e:
            error_msg = f"Professional mosaic generation failed: {str(e)}"
            self.log_message.emit(f"❌ {error_msg}")
            self.mosaic_failed.emit(error_msg)
    
    def stop(self):
        """Stop the mosaic generation"""
        self.should_stop = True
