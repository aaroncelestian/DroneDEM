#!/usr/bin/env python3
"""
Flight Analysis Tab - GUI interface for flight path visualization and analysis
"""

import os
import sys
from pathlib import Path
from PySide6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QLabel, 
                               QPushButton, QLineEdit, QTextEdit, QGroupBox,
                               QProgressBar, QTableWidget, QTableWidgetItem,
                               QFileDialog, QMessageBox, QGridLayout, QFrame,
                               QCheckBox, QSpinBox, QDoubleSpinBox, QComboBox,
                               QScrollArea, QDialog)
from PySide6.QtCore import Signal, Qt, QThread, QTimer
from PySide6.QtGui import QFont, QPixmap

# Import the flight path analyzer and time-lapse generator
sys.path.append(str(Path(__file__).parent.parent))
from flight_path_plotter import FlightPathAnalyzer
from flight_timelapse_generator import FlightTimelapseGenerator
from gps_feature_mosaic_stitcher import GPSFeatureMosaicStitcher
from gps_image_overlay_visualizer import GPSImageOverlayVisualizer
from improved_sequential_stitcher import ImprovedSequentialStitcher
# Image processing modules moved to Feature Matching tab

class GPSFeatureMosaicWorker(QThread):
    """Worker thread for GPS-Feature mosaic generation"""
    
    progress_updated = Signal(int, str)
    log_message = Signal(str)
    mosaic_completed = Signal(str)  # Output mosaic path
    mosaic_failed = Signal(str)     # Error message
    
    def __init__(self, metadata_csv, image_directory, feature_matches_json, 
                 output_path, max_images=None, mosaic_size=(8000, 6000), gsd_correction_factor=1.0):
        super().__init__()
        self.metadata_csv = metadata_csv
        self.image_directory = image_directory
        self.feature_matches_json = feature_matches_json
        self.output_path = output_path
        self.max_images = max_images
        self.mosaic_size = mosaic_size
        self.gsd_correction_factor = gsd_correction_factor
        self.should_stop = False
    
    def run(self):
        """Run GPS mosaic generation in background thread"""
        try:
            self.log_message.emit("Initializing GPS mosaic generator...")
            self.progress_updated.emit(5, "Setting up mosaic generator...")
            
            # Create GPS-Feature mosaic generator
            generator = GPSFeatureMosaicStitcher(
                metadata_csv=self.metadata_csv,
                image_directory=self.image_directory,
                feature_matches_json=self.feature_matches_json,
                gsd_correction_factor=self.gsd_correction_factor
            )
            
            self.progress_updated.emit(20, "Generating mosaic...")
            
            # Generate mosaic
            output_path = generator.create_mosaic(
                output_path=self.output_path,
                max_images=self.max_images,
                target_size=self.mosaic_size
            )
            
            self.progress_updated.emit(100, "GPS mosaic completed")
            self.log_message.emit("✅ GPS mosaic generated successfully")
            self.mosaic_completed.emit(output_path)
            
        except Exception as e:
            logger.error(f"GPS mosaic generation failed: {e}")
            self.mosaic_failed.emit(str(e))
    
    def stop(self):
        """Stop the mosaic generation"""
        self.should_stop = True

class HeadingCorrectedStitchingWorker(QThread):
    """Worker thread for heading-corrected sequential stitching"""
    
    progress_updated = Signal(int, str)
    log_message = Signal(str)
    stitching_completed = Signal(str)  # Output mosaic path
    stitching_failed = Signal(str)     # Error message
    
    def __init__(self, metadata_csv, image_directory, output_dir, max_images=4):
        super().__init__()
        self.metadata_csv = metadata_csv
        self.image_directory = image_directory
        self.output_dir = output_dir
        self.max_images = max_images
        self.should_stop = False
    
    def run(self):
        """Run heading-corrected stitching in background thread"""
        try:
            self.log_message.emit("Initializing heading-corrected sequential stitcher...")
            self.progress_updated.emit(10, "Setting up stitcher...")
            
            # Create stitcher
            stitcher = ImprovedSequentialStitcher(
                metadata_csv=self.metadata_csv,
                image_directory=self.image_directory,
                output_dir=self.output_dir
            )
            
            if self.should_stop:
                return
            
            self.progress_updated.emit(30, "Processing sequential images...")
            
            # Find available images and stitch sequence
            result_path = stitcher.stitch_sequence(start_idx=0, max_images=self.max_images)
            
            if self.should_stop:
                return
            
            if result_path:
                self.progress_updated.emit(100, "Heading-corrected stitching completed")
                self.log_message.emit("✅ Heading-corrected sequential stitching completed successfully")
                self.stitching_completed.emit(result_path)
            else:
                self.stitching_failed.emit("Failed to create sequential mosaic")
                
        except Exception as e:
            self.stitching_failed.emit(f"Heading-corrected stitching failed: {str(e)}")
    
    def stop(self):
        """Stop the stitching process"""
        self.should_stop = True

class TimelapseWorker(QThread):
    """Worker thread for time-lapse generation"""
    
    progress_updated = Signal(int, str)
    log_message = Signal(str)
    timelapse_completed = Signal(str)  # Output video path
    timelapse_failed = Signal(str)     # Error message
    
    def __init__(self, image_directory, metadata_csv, output_dir, 
                 fps=10, max_images=None, show_flight_path=True, 
                 show_metadata=True, resolution=(1920, 1080)):
        super().__init__()
        self.image_directory = image_directory
        self.metadata_csv = metadata_csv
        self.output_dir = output_dir
        self.fps = fps
        self.max_images = max_images
        self.show_flight_path = show_flight_path
        self.show_metadata = show_metadata
        self.resolution = resolution
        self.should_stop = False
    
    def run(self):
        """Run time-lapse generation in background thread"""
        try:
            self.log_message.emit("Initializing time-lapse generator...")
            self.progress_updated.emit(5, "Setting up time-lapse generator...")
            
            # Create generator
            generator = FlightTimelapseGenerator(
                self.image_directory,
                self.metadata_csv,
                self.output_dir
            )
            
            # Configure settings
            generator.fps = self.fps
            generator.frame_width = self.resolution[0]
            generator.frame_height = self.resolution[1]
            generator.show_flight_path = self.show_flight_path
            generator.show_metadata = self.show_metadata
            
            if self.should_stop:
                return
            
            self.progress_updated.emit(10, "Loading metadata...")
            
            # Generate time-lapse
            output_filename = "flight_timelapse.mp4"
            success = generator.generate_timelapse(
                fps=self.fps,
                max_images=self.max_images,
                output_filename=output_filename
            )
            
            if self.should_stop:
                return
            
            if success:
                output_path = Path(self.output_dir) / output_filename
                self.progress_updated.emit(100, "Time-lapse completed")
                self.log_message.emit("✅ Time-lapse video generated successfully")
                self.timelapse_completed.emit(str(output_path))
            else:
                self.timelapse_failed.emit("Time-lapse generation failed")
            
        except Exception as e:
            self.timelapse_failed.emit(f"Time-lapse generation failed: {str(e)}")
    
    def stop(self):
        """Stop the time-lapse generation"""
        self.should_stop = True

class FlightAnalysisWorker(QThread):
    """Worker thread for flight analysis"""
    
    progress_updated = Signal(int, str)
    log_message = Signal(str)
    analysis_completed = Signal(str)  # Output directory
    analysis_failed = Signal(str)     # Error message
    
    def __init__(self, metadata_csv, output_dir, flight_gap_threshold=30, 
                 image_directory=None, create_mosaic=False):
        super().__init__()
        self.metadata_csv = metadata_csv
        self.output_dir = output_dir
        self.flight_gap_threshold = flight_gap_threshold
        self.image_directory = image_directory
        self.create_mosaic = create_mosaic
        self.should_stop = False
    
    def run(self):
        """Run flight analysis in background thread"""
        try:
            self.log_message.emit("Initializing flight path analyzer...")
            self.progress_updated.emit(10, "Loading GPS data...")
            
            # Create analyzer
            analyzer = FlightPathAnalyzer(
                metadata_csv=self.metadata_csv,
                flight_gap_threshold=self.flight_gap_threshold,
                image_directory=self.image_directory
            )
            
            # Load and process data
            self.progress_updated.emit(20, "Processing GPS coordinates...")
            analyzer.load_and_clean_data()
            
            if self.should_stop:
                return
            
            self.progress_updated.emit(40, "Identifying individual flights...")
            flights = analyzer.identify_flights()
            
            if self.should_stop:
                return
            
            self.progress_updated.emit(60, "Creating visualizations...")
            analyzer.create_comprehensive_plots(output_dir=self.output_dir, create_mosaic=self.create_mosaic)
            
            if self.should_stop:
                return
            
            self.progress_updated.emit(90, "Generating summary report...")
            analyzer.generate_summary_report(output_dir=self.output_dir)
            
            self.progress_updated.emit(100, "Flight analysis completed")
            self.log_message.emit("✅ Flight analysis completed successfully")
            
            self.analysis_completed.emit(self.output_dir)
            
        except Exception as e:
            self.analysis_failed.emit(f"Flight analysis failed: {str(e)}")
    
    def stop(self):
        """Stop the analysis"""
        self.should_stop = True

class FlightAnalysisTab(QWidget):
    """Flight analysis interface"""
    
    processing_completed = Signal(str)  # Emitted when processing completes
    log_message = Signal(str)           # Emitted for logging
    progress_updated = Signal(int, str) # Emitted for progress updates
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.main_window = parent
        self.worker_thread = None
        self.timelapse_worker = None
        self.mosaic_worker = None
        self.gps_mosaic_worker = None
        self.heading_corrected_worker = None
        self.metadata_csv_path = None
        self.image_directory_path = None
        self.gsd_correction_factor = 1.0  # Default no correction
        
        self.init_ui()
    
    def init_ui(self):
        """Initialize the user interface"""
        layout = QVBoxLayout(self)
        
        # Header
        header_label = QLabel("Flight Path Analysis")
        header_label.setFont(QFont("Arial", 16, QFont.Bold))
        layout.addWidget(header_label)
        
        # Description
        desc_label = QLabel("Analyze and visualize drone flight paths from GPS metadata. "
                           "Identifies individual flights, calculates survey patterns, and generates comprehensive reports.")
        desc_label.setWordWrap(True)
        layout.addWidget(desc_label)
        
        # Input settings group
        input_group = QGroupBox("Input Settings")
        input_layout = QGridLayout(input_group)
        
        # Metadata CSV
        input_layout.addWidget(QLabel("Metadata CSV:"), 0, 0)
        self.metadata_csv_edit = QLineEdit()
        self.metadata_csv_edit.setPlaceholderText("CSV file from metadata extraction...")
        input_layout.addWidget(self.metadata_csv_edit, 0, 1)
        
        browse_csv_btn = QPushButton("Browse...")
        browse_csv_btn.clicked.connect(self.browse_metadata_csv)
        input_layout.addWidget(browse_csv_btn, 0, 2)
        
        # Output directory
        input_layout.addWidget(QLabel("Output Directory:"), 1, 0)
        self.output_dir_edit = QLineEdit()
        self.output_dir_edit.setText("flight_analysis")
        input_layout.addWidget(self.output_dir_edit, 1, 1)
        
        browse_out_btn = QPushButton("Browse...")
        browse_out_btn.clicked.connect(self.browse_output_directory)
        input_layout.addWidget(browse_out_btn, 1, 2)
        
        layout.addWidget(input_group)
        
        # Analysis settings group
        settings_group = QGroupBox("Analysis Settings")
        settings_layout = QGridLayout(settings_group)
        
        # Flight gap threshold
        settings_layout.addWidget(QLabel("Flight Gap Threshold (seconds):"), 0, 0)
        self.flight_gap_spin = QSpinBox()
        self.flight_gap_spin.setRange(10, 300)
        self.flight_gap_spin.setValue(30)
        self.flight_gap_spin.setToolTip("Time gap to separate individual flights")
        settings_layout.addWidget(self.flight_gap_spin, 0, 1)
        
        # Image directory for mosaic
        settings_layout.addWidget(QLabel("Image Directory:"), 1, 0)
        self.image_dir_edit = QLineEdit()
        self.image_dir_edit.setPlaceholderText("Select image directory...")
        self.image_dir_edit.textChanged.connect(self.on_image_directory_changed)
        settings_layout.addWidget(self.image_dir_edit, 1, 1)
        
        browse_img_btn = QPushButton("Browse...")
        browse_img_btn.clicked.connect(self.browse_image_directory)
        settings_layout.addWidget(browse_img_btn, 1, 2)
        
        
        layout.addWidget(settings_group)
        
        # Time-lapse settings group
        timelapse_group = QGroupBox("Time-lapse Video Settings")
        timelapse_layout = QGridLayout(timelapse_group)
        
        # Enable time-lapse generation
        self.create_timelapse_check = QCheckBox("Generate Time-lapse Video")
        self.create_timelapse_check.setToolTip("Create time-lapse video from drone images")
        self.create_timelapse_check.stateChanged.connect(self.check_inputs)
        timelapse_layout.addWidget(self.create_timelapse_check, 0, 0, 1, 3)
        
        # FPS setting
        timelapse_layout.addWidget(QLabel("Frame Rate (FPS):"), 1, 0)
        self.fps_spin = QSpinBox()
        self.fps_spin.setRange(1, 60)
        self.fps_spin.setValue(10)
        self.fps_spin.setToolTip("Video frame rate (frames per second)")
        timelapse_layout.addWidget(self.fps_spin, 1, 1)
        
        # Max images setting
        timelapse_layout.addWidget(QLabel("Max Images:"), 2, 0)
        self.max_images_spin = QSpinBox()
        self.max_images_spin.setRange(0, 10000)
        self.max_images_spin.setValue(0)
        self.max_images_spin.setSpecialValueText("All images")
        self.max_images_spin.setToolTip("Maximum number of images to process (0 = all)")
        timelapse_layout.addWidget(self.max_images_spin, 2, 1)
        
        # Resolution setting
        timelapse_layout.addWidget(QLabel("Resolution:"), 3, 0)
        self.resolution_combo = QComboBox()
        self.resolution_combo.addItems([
            "1920x1080 (Full HD)",
            "1280x720 (HD)",
            "3840x2160 (4K)",
            "2560x1440 (2K)"
        ])
        self.resolution_combo.setCurrentText("1920x1080 (Full HD)")
        timelapse_layout.addWidget(self.resolution_combo, 3, 1)
        
        # Overlay options
        self.show_flight_path_check = QCheckBox("Show Flight Path")
        self.show_flight_path_check.setChecked(True)
        self.show_flight_path_check.setToolTip("Show flight path overlay on video")
        timelapse_layout.addWidget(self.show_flight_path_check, 4, 0)
        
        self.show_metadata_check = QCheckBox("Show Metadata")
        self.show_metadata_check.setChecked(True)
        self.show_metadata_check.setToolTip("Show timestamp and GPS metadata on video")
        timelapse_layout.addWidget(self.show_metadata_check, 4, 1)
        
        layout.addWidget(timelapse_group)
        
        # GPS-Feature Mosaic settings group
        gps_mosaic_group = QGroupBox("GPS-Feature Mosaic Settings")
        gps_mosaic_layout = QGridLayout(gps_mosaic_group)
        
        # Enable GPS-Feature mosaic
        self.create_gps_mosaic_check = QCheckBox("Generate GPS-Feature Mosaic")
        self.create_gps_mosaic_check.setToolTip("Create professional mosaic using GPS positioning and feature matching")
        self.create_gps_mosaic_check.stateChanged.connect(self.check_inputs)
        gps_mosaic_layout.addWidget(self.create_gps_mosaic_check, 0, 0, 1, 3)
        
        # Max images setting
        gps_mosaic_layout.addWidget(QLabel("Max Images:"), 1, 0)
        self.mosaic_max_images_spin = QSpinBox()
        self.mosaic_max_images_spin.setRange(0, 1000)
        self.mosaic_max_images_spin.setValue(100)
        self.mosaic_max_images_spin.setSpecialValueText("All images")
        self.mosaic_max_images_spin.setToolTip("Maximum number of images to process (0 = all)")
        gps_mosaic_layout.addWidget(self.mosaic_max_images_spin, 1, 1)
        
        # Mosaic resolution setting
        gps_mosaic_layout.addWidget(QLabel("Mosaic Size:"), 2, 0)
        self.mosaic_size_combo = QComboBox()
        self.mosaic_size_combo.addItems([
            "8000x6000 (Standard)",
            "12000x9000 (High Resolution)",
            "16000x12000 (Ultra High)",
            "4000x3000 (Preview)"
        ])
        self.mosaic_size_combo.setCurrentText("8000x6000 (Standard)")
        gps_mosaic_layout.addWidget(self.mosaic_size_combo, 2, 1)
        
        # Feature matches file
        gps_mosaic_layout.addWidget(QLabel("Feature Matches:"), 3, 0)
        self.feature_matches_edit = QLineEdit()
        self.feature_matches_edit.setPlaceholderText("Optional: feature_matching/feature_matches.json")
        self.feature_matches_edit.setText("feature_matching/feature_matches.json")
        gps_mosaic_layout.addWidget(self.feature_matches_edit, 3, 1)
        
        browse_features_btn = QPushButton("Browse...")
        browse_features_btn.clicked.connect(self.browse_feature_matches)
        gps_mosaic_layout.addWidget(browse_features_btn, 3, 2)
        
        # Bucket calibration image
        gps_mosaic_layout.addWidget(QLabel("Bucket Calibration Image:"), 4, 0)
        self.bucket_calibration_edit = QLineEdit()
        self.bucket_calibration_edit.setPlaceholderText("Optional: DJI_20250910081136_0057_D.DNG")
        self.bucket_calibration_edit.setToolTip("Image filename containing Home Depot buckets for GSD calibration")
        gps_mosaic_layout.addWidget(self.bucket_calibration_edit, 4, 1)
        
        # Calibrate GSD button
        self.calibrate_gsd_btn = QPushButton(" Calibrate GSD")
        self.calibrate_gsd_btn.setToolTip("Use Home Depot buckets to calibrate Ground Sample Distance")
        self.calibrate_gsd_btn.clicked.connect(self.calibrate_gsd_with_buckets)
        gps_mosaic_layout.addWidget(self.calibrate_gsd_btn, 4, 2)
        
        # Heading-Corrected Sequential Stitching settings
        gps_mosaic_layout.addWidget(QLabel("Sequential Images:"), 5, 0)
        self.sequential_images_spin = QSpinBox()
        self.sequential_images_spin.setRange(2, 20)
        self.sequential_images_spin.setValue(4)
        self.sequential_images_spin.setToolTip("Number of sequential images to stitch")
        gps_mosaic_layout.addWidget(self.sequential_images_spin, 5, 1)
        
        # Heading-Corrected Sequential Stitching button
        self.heading_corrected_btn = QPushButton("🧭 Heading-Corrected Sequential Stitching")
        self.heading_corrected_btn.setToolTip("Advanced sequential stitching with drone heading correction")
        self.heading_corrected_btn.clicked.connect(self.start_heading_corrected_stitching)
        gps_mosaic_layout.addWidget(self.heading_corrected_btn, 6, 0, 1, 3)
        
        layout.addWidget(gps_mosaic_group)
        
        # Processing controls - organized in two rows
        controls_group = QGroupBox("Processing Controls")
        controls_main_layout = QVBoxLayout(controls_group)
        
        # First row: Primary analysis controls
        first_row_layout = QHBoxLayout()
        
        self.analyze_btn = QPushButton("✈️ Analyze Flight Path")
        self.analyze_btn.setMinimumHeight(32)
        self.analyze_btn.clicked.connect(self.start_analysis)
        self.analyze_btn.setEnabled(False)
        first_row_layout.addWidget(self.analyze_btn)
        
        self.stop_btn = QPushButton("⏹️ Stop")
        self.stop_btn.setMinimumHeight(32)
        self.stop_btn.clicked.connect(self.stop_analysis)
        self.stop_btn.setEnabled(False)
        first_row_layout.addWidget(self.stop_btn)
        
        self.view_results_btn = QPushButton("📊 View Results")
        self.view_results_btn.setMinimumHeight(32)
        self.view_results_btn.clicked.connect(self.view_results)
        self.view_results_btn.setEnabled(False)
        first_row_layout.addWidget(self.view_results_btn)
        
        controls_main_layout.addLayout(first_row_layout)
        
        # Second row: Additional processing controls
        second_row_layout = QHBoxLayout()
        
        self.generate_timelapse_btn = QPushButton("🎬 Time-lapse")
        self.generate_timelapse_btn.setMinimumHeight(32)
        self.generate_timelapse_btn.clicked.connect(self.start_timelapse_generation)
        self.generate_timelapse_btn.setEnabled(False)
        second_row_layout.addWidget(self.generate_timelapse_btn)
        
        self.create_overlay_btn = QPushButton("🗺️ Image Overlay Map")
        self.create_overlay_btn.setMinimumHeight(32)
        self.create_overlay_btn.clicked.connect(self.create_image_overlay_map)
        self.create_overlay_btn.setEnabled(False)
        second_row_layout.addWidget(self.create_overlay_btn)
        
        self.generate_gps_mosaic_btn = QPushButton("🗺️ GPS Mosaic")
        self.generate_gps_mosaic_btn.setMinimumHeight(32)
        self.generate_gps_mosaic_btn.clicked.connect(self.start_gps_mosaic_generation)
        self.generate_gps_mosaic_btn.setEnabled(False)
        second_row_layout.addWidget(self.generate_gps_mosaic_btn)
        
        controls_main_layout.addLayout(second_row_layout)
        
        # Note: Image processing controls moved to Feature Matching tab
        
        layout.addWidget(controls_group)
        
        # Progress bar
        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        layout.addWidget(self.progress_bar)
        
        # Status display
        self.status_label = QLabel("Ready - waiting for metadata")
        self.status_label.setStyleSheet("QLabel { color: #666; font-style: italic; }")
        layout.addWidget(self.status_label)
        
        # Preview area
        preview_group = QGroupBox("Analysis Preview")
        preview_layout = QVBoxLayout(preview_group)
        
        # Create scroll area for images
        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setMinimumHeight(200)
        
        self.preview_widget = QWidget()
        self.preview_layout = QVBoxLayout(self.preview_widget)
        self.preview_layout.addWidget(QLabel("Analysis results will appear here after processing"))
        
        scroll_area.setWidget(self.preview_widget)
        preview_layout.addWidget(scroll_area)
        
        layout.addWidget(preview_group)
    
    def browse_metadata_csv(self):
        """Browse for metadata CSV file"""
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Select Metadata CSV", "",
            "CSV Files (*.csv)"
        )
        if file_path:
            self.metadata_csv_edit.setText(file_path)
            self.check_inputs()
    
    def browse_output_directory(self):
        """Browse for output directory"""
        directory = QFileDialog.getExistingDirectory(
            self, "Select Output Directory"
        )
        if directory:
            self.output_dir_edit.setText(directory)
    
    def on_image_directory_changed(self, text):
        """Handle image directory text field changes"""
        self.image_directory_path = text.strip() if text.strip() else None
        self.check_inputs()

    def browse_feature_matches(self):
        """Browse for feature matches JSON file"""
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Select Feature Matches JSON", "",
            "JSON Files (*.json)"
        )
        if file_path:
            self.feature_matches_edit.setText(file_path)
    
    def browse_image_directory(self):
        """Browse for image directory"""
        # Get starting directory (try project directory first, then home)
        start_dir = str(Path.home())
        if self.main_window and hasattr(self.main_window, 'project_tab'):
            project_image_dir = self.main_window.project_tab.get_image_directory()
            if project_image_dir and Path(project_image_dir).exists():
                start_dir = str(project_image_dir)
        
        # Always show browse dialog
        directory = QFileDialog.getExistingDirectory(
            self, "Select Image Directory", start_dir
        )
        if directory:
            self.image_dir_edit.setText(directory)
            self.image_directory_path = directory
            self.check_inputs()  # Update button states
    
    def on_metadata_available(self, csv_path):
        """Called when metadata extraction is completed"""
        self.metadata_csv_path = csv_path
        self.metadata_csv_edit.setText(csv_path)
        
        # Load project settings
        self.load_project_settings()
        
        self.status_label.setText("Ready - metadata available")
        self.check_inputs()
        
        self.log_message.emit("Metadata available for flight analysis")
    
    def load_project_settings(self):
        """Load settings from current project"""
        if self.main_window and hasattr(self.main_window, 'project_tab'):
            project_path = self.main_window.project_tab.get_current_project_path()
            if project_path:
                output_path = Path(project_path) / "flight_analysis"
                self.output_dir_edit.setText(str(output_path))
                
                # Check for existing metadata CSV in project
                metadata_path = Path(project_path) / "metadata" / "image_metadata.csv"
                if metadata_path.exists():
                    self.metadata_csv_edit.setText(str(metadata_path))
                    self.metadata_csv_path = str(metadata_path)
                    self.log_message.emit(f"Found existing metadata: {metadata_path}")
                
                # Get image directory from project configuration
                image_directory = self.main_window.project_tab.get_image_directory()
                if image_directory:
                    self.image_dir_edit.setText(str(image_directory))
                    self.image_directory_path = str(image_directory)
                    self.log_message.emit(f"Using project image directory: {image_directory}")
                else:
                    # Fallback: Try to auto-detect image directory from project
                    image_path = Path(project_path) / "images"
                    if image_path.exists():
                        self.image_dir_edit.setText(str(image_path))
                        self.image_directory_path = str(image_path)
                
                # Update button states after loading project settings
                self.check_inputs()
    
    def check_inputs(self):
        """Check if all required inputs are available"""
        metadata_csv = self.metadata_csv_edit.text().strip()
        image_directory = self.image_dir_edit.text().strip()
        
        # Update metadata_csv_path if not set but text field has content
        if metadata_csv and not self.metadata_csv_path:
            self.metadata_csv_path = metadata_csv
            
        # Update image_directory_path if not set but text field has content
        if image_directory and not self.image_directory_path:
            self.image_directory_path = image_directory
        
        # Enable buttons based on data availability
        has_metadata = self.metadata_csv_path is not None and Path(self.metadata_csv_path).exists()
        has_images = self.image_directory_path and Path(self.image_directory_path).exists()
        
        self.analyze_btn.setEnabled(has_metadata)
        
        # Check if UI elements exist before accessing them
        if hasattr(self, 'generate_timelapse_btn') and hasattr(self, 'create_timelapse_check'):
            timelapse_enabled = bool(has_metadata and has_images and self.create_timelapse_check.isChecked())
            self.generate_timelapse_btn.setEnabled(timelapse_enabled)
        
        if hasattr(self, 'generate_gps_mosaic_btn') and hasattr(self, 'create_gps_mosaic_check'):
            gps_mosaic_enabled = bool(has_metadata and has_images and self.create_gps_mosaic_check.isChecked())
            self.generate_gps_mosaic_btn.setEnabled(gps_mosaic_enabled)
        
        # Enable heading-corrected stitching when both metadata and images are available
        if hasattr(self, 'heading_corrected_btn'):
            self.heading_corrected_btn.setEnabled(has_metadata and has_images)
        
        # Enable Create Image Overlay Map button when metadata is available
        if hasattr(self, 'create_overlay_btn'):
            self.create_overlay_btn.setEnabled(has_metadata)
        
        if not has_metadata:
            self.status_label.setText("Please select metadata CSV file")
        elif not has_images:
            self.status_label.setText("Please select image directory")
        else:
            self.status_label.setText("Ready to analyze flight paths")
    
    def start_analysis(self):
        """Start flight analysis process"""
        # Validate inputs
        metadata_csv = self.metadata_csv_edit.text().strip()
        output_dir = self.output_dir_edit.text().strip()
        
        if not metadata_csv:
            QMessageBox.warning(self, "Input Error", "Please select metadata CSV file")
            return
        
        if not Path(metadata_csv).exists():
            QMessageBox.warning(self, "Input Error", "Metadata CSV file does not exist")
            return
        
        # Create output directory
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        
        # Update UI
        self.analyze_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(0)
        
        # Get image directory
        image_directory = self.image_dir_edit.text().strip() or None
        
        # Start worker thread
        self.worker_thread = FlightAnalysisWorker(
            metadata_csv, output_dir, self.flight_gap_spin.value(),
            image_directory, False  # No mosaic creation in flight analysis
        )
        
        # Connect signals
        self.worker_thread.progress_updated.connect(self.on_progress_updated)
        self.worker_thread.log_message.connect(self.log_message.emit)
        self.worker_thread.analysis_completed.connect(self.on_analysis_completed)
        self.worker_thread.analysis_failed.connect(self.on_analysis_failed)
        
        # Start processing
        self.worker_thread.start()
        self.log_message.emit("Started flight path analysis...")
    
    
    def on_progress_updated(self, value, message):
        """Handle progress updates"""
        self.progress_bar.setValue(value)
        self.progress_updated.emit(value, message)
    
    def on_analysis_completed(self, output_dir):
        """Handle successful analysis completion"""
        self.log_message.emit("✅ Flight analysis completed successfully")
        
        # Update UI
        self.analyze_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.progress_bar.setVisible(False)
        self.view_results_btn.setEnabled(True)
        self.status_label.setText("Flight analysis completed")
        
        # Load preview images
        self.load_preview_images(output_dir)
        
        # Update project status
        if self.main_window and hasattr(self.main_window, 'project_tab'):
            self.main_window.project_tab.update_processing_status('flight_analyzed', True)
        
        # Emit completion signal
        self.processing_completed.emit(output_dir)
    
    def on_analysis_failed(self, error_message):
        """Handle analysis failure"""
        self.log_message.emit(f"❌ Flight analysis failed: {error_message}")
        QMessageBox.critical(self, "Analysis Failed", error_message)
        
        # Update UI
        self.analyze_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.progress_bar.setVisible(False)
        self.status_label.setText("Analysis failed")
    
    def on_analysis_stopped(self):
        """Handle analysis stop"""
        self.log_message.emit("⏹️ Flight analysis stopped")
        
        # Update UI
        self.analyze_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.progress_bar.setVisible(False)
        self.status_label.setText("Analysis stopped")
    
    def load_preview_images(self, output_dir):
        """Load preview images from analysis results"""
        # Clear existing preview
        for i in reversed(range(self.preview_layout.count())):
            self.preview_layout.itemAt(i).widget().setParent(None)
        
        # Look for generated plots
        output_path = Path(output_dir)
        image_files = [
            "flight_overview.png",
            "temporal_analysis.png",
            "survey_patterns.png",
            "gps_quality.png",
            "flight_mosaic_overlay.png",
            "coverage_heatmap.png"
        ]
        
        images_found = 0
        for img_file in image_files:
            img_path = output_path / img_file
            if img_path.exists():
                try:
                    # Create image label
                    img_label = QLabel()
                    pixmap = QPixmap(str(img_path))
                    
                    # Scale image to fit
                    scaled_pixmap = pixmap.scaled(400, 300, Qt.KeepAspectRatio, Qt.SmoothTransformation)
                    img_label.setPixmap(scaled_pixmap)
                    img_label.setAlignment(Qt.AlignCenter)
                    
                    # Add title
                    title_label = QLabel(img_file.replace('.png', '').replace('_', ' ').title())
                    title_label.setFont(QFont("Arial", 10, QFont.Bold))
                    title_label.setAlignment(Qt.AlignCenter)
                    
                    self.preview_layout.addWidget(title_label)
                    self.preview_layout.addWidget(img_label)
                    
                    images_found += 1
                    
                except Exception as e:
                    self.log_message.emit(f"Error loading preview image {img_file}: {str(e)}")
        
        if images_found == 0:
            self.preview_layout.addWidget(QLabel("No preview images available"))
        
        self.preview_layout.addStretch()
    
    def view_results(self):
        """Open results viewer"""
        output_dir = self.output_dir_edit.text().strip()
        if output_dir and Path(output_dir).exists():
            # Open the output directory in file manager
            import subprocess
            import platform
            
            try:
                if platform.system() == "Darwin":  # macOS
                    subprocess.run(["open", output_dir])
                elif platform.system() == "Windows":
                    subprocess.run(["explorer", output_dir])
                else:  # Linux
                    subprocess.run(["xdg-open", output_dir])
                    
                self.log_message.emit(f"Opened results directory: {output_dir}")
            except Exception as e:
                QMessageBox.information(self, "Results Location", 
                                      f"Results saved to:\n{output_dir}")
        else:
            QMessageBox.information(self, "No Results", "No results to display")
    
    def start_timelapse_generation(self):
        """Start time-lapse video generation"""
        # Validate inputs
        metadata_csv = self.metadata_csv_edit.text().strip()
        image_directory = self.image_dir_edit.text().strip()
        output_dir = self.output_dir_edit.text().strip()
        
        if not metadata_csv or not Path(metadata_csv).exists():
            QMessageBox.warning(self, "Input Error", "Please select a valid metadata CSV file")
            return
        
        if not image_directory or not Path(image_directory).exists():
            QMessageBox.warning(self, "Input Error", "Please select a valid image directory")
            return
        
        # Create output directory
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        
        # Get settings
        fps = self.fps_spin.value()
        max_images = self.max_images_spin.value() if self.max_images_spin.value() > 0 else None
        show_flight_path = self.show_flight_path_check.isChecked()
        show_metadata = self.show_metadata_check.isChecked()
        
        # Parse resolution
        resolution_text = self.resolution_combo.currentText()
        if "1920x1080" in resolution_text:
            resolution = (1920, 1080)
        elif "1280x720" in resolution_text:
            resolution = (1280, 720)
        elif "3840x2160" in resolution_text:
            resolution = (3840, 2160)
        elif "2560x1440" in resolution_text:
            resolution = (2560, 1440)
        else:
            resolution = (1920, 1080)
        
        # Update UI
        self.generate_timelapse_btn.setEnabled(False)
        self.analyze_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(0)
        
        # Start worker thread
        self.timelapse_worker = TimelapseWorker(
            image_directory, metadata_csv, output_dir,
            fps, max_images, show_flight_path, show_metadata, resolution
        )
        
        # Connect signals
        self.timelapse_worker.progress_updated.connect(self.on_progress_updated)
        self.timelapse_worker.log_message.connect(self.log_message.emit)
        self.timelapse_worker.timelapse_completed.connect(self.on_timelapse_completed)
        self.timelapse_worker.timelapse_failed.connect(self.on_timelapse_failed)
        
        # Start processing
        self.timelapse_worker.start()
        self.log_message.emit("Started time-lapse video generation...")
    
    def on_timelapse_completed(self, video_path):
        """Handle successful time-lapse completion"""
        self.log_message.emit(f"✅ Time-lapse video generated: {video_path}")
        
        # Update UI
        self.generate_timelapse_btn.setEnabled(True)
        self.analyze_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.progress_bar.setVisible(False)
        self.status_label.setText("Time-lapse video completed")
        
        # Show success message with option to open video
        reply = QMessageBox.question(
            self, "Time-lapse Complete", 
            f"Time-lapse video generated successfully!\n\nLocation: {video_path}\n\nWould you like to open the video?",
            QMessageBox.Yes | QMessageBox.No
        )
        
        if reply == QMessageBox.Yes:
            self.open_video_file(video_path)
    
    def on_timelapse_failed(self, error_message):
        """Handle time-lapse generation failure"""
        self.log_message.emit(f"❌ Time-lapse generation failed: {error_message}")
        QMessageBox.critical(self, "Time-lapse Failed", error_message)
        
        # Update UI
        self.generate_timelapse_btn.setEnabled(True)
        self.analyze_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.progress_bar.setVisible(False)
        self.status_label.setText("Time-lapse generation failed")
    
    def open_video_file(self, video_path):
        """Open video file with default application"""
        import subprocess
        import platform
        
        try:
            if platform.system() == "Darwin":  # macOS
                subprocess.run(["open", video_path])
            elif platform.system() == "Windows":
                subprocess.run(["start", video_path], shell=True)
            else:  # Linux
                subprocess.run(["xdg-open", video_path])
                
            self.log_message.emit(f"Opened video: {video_path}")
        except Exception as e:
            self.log_message.emit(f"Could not open video: {str(e)}")
            QMessageBox.information(self, "Video Location", 
                                  f"Video saved to:\n{video_path}")
    
    # Raw mosaic functionality moved to Feature Matching tab

    # Sequential stitching functionality moved to Feature Matching tab

    # GPS-guided stitching functionality moved to Feature Matching tab

    # Professional mosaic functionality moved to Feature Matching tab
    
    # Professional mosaic completion handler moved to Feature Matching tab
    
    # Professional mosaic failure handler moved to Feature Matching tab
    
    def calibrate_gsd_with_buckets(self):
        """Calibrate GSD using Home Depot buckets as reference objects"""
        try:
            # Get bucket calibration image filename
            bucket_image = self.bucket_calibration_edit.text().strip()
            if not bucket_image:
                QMessageBox.information(self, "Bucket Calibration", 
                                      "Please enter the filename of an image containing Home Depot buckets.\n\n"
                                      "Example: DJI_20250910081136_0057_D.DNG")
                return
            
            # Get image directory and metadata
            image_directory = self.image_dir_edit.text().strip()
            metadata_csv = self.metadata_csv_edit.text().strip()
            
            if not image_directory or not Path(image_directory).exists():
                QMessageBox.warning(self, "Input Error", "Please select a valid image directory")
                return
            
            if not metadata_csv or not Path(metadata_csv).exists():
                QMessageBox.warning(self, "Input Error", "Please select a valid metadata CSV file")
                return
            
            # Check if bucket image exists
            bucket_image_path = Path(image_directory) / bucket_image
            if not bucket_image_path.exists():
                QMessageBox.warning(self, "Image Not Found", 
                                  f"Bucket calibration image not found:\n{bucket_image_path}\n\n"
                                  f"Please ensure the image file exists in the selected directory.")
                return
            
            self.log_message.emit(f"Starting bucket GSD calibration with image: {bucket_image}")
            
            # Import and initialize bucket validator
            from bucket_scale_validator import BucketScaleValidator
            import pandas as pd
            import utm
            
            validator = BucketScaleValidator()
            
            # Load metadata to get image info
            df = pd.read_csv(metadata_csv)
            image_row = df[df['filename'] == bucket_image]
            
            if image_row.empty:
                QMessageBox.warning(self, "Metadata Error", 
                                  f"Image {bucket_image} not found in metadata CSV")
                return
            
            metadata = image_row.iloc[0]
            
            # Get altitude information
            altitude_msl = metadata.get('altitude', 0)
            if 'relative_altitude' in metadata:
                altitude_agl = metadata['relative_altitude']
            else:
                # Estimate ground level
                ground_level_estimate = df['altitude'].min() if 'altitude' in df.columns else 1197.2
                altitude_agl = altitude_msl - ground_level_estimate
            
            self.log_message.emit(f"Image altitude: {altitude_agl:.1f}m AGL")
            
            # Calculate theoretical GSD
            focal_length_mm = 6.72  # DJI Mini 4 Pro
            sensor_width_mm = 9.6
            image_width_px = 4000
            theoretical_gsd = (altitude_agl * sensor_width_mm) / (focal_length_mm * image_width_px)
            
            self.log_message.emit(f"Theoretical GSD: {theoretical_gsd:.4f} m/px")
            
            # Perform bucket validation
            validation_result = validator.validate_existing_gsd(
                str(bucket_image_path), 
                theoretical_gsd, 
                altitude_agl
            )
            
            if validation_result['validation_successful']:
                bucket_count = validation_result['bucket_count']
                bucket_gsd = validation_result['bucket_gsd']
                error_percent = validation_result['gsd_error_percent']
                correction_factor = validation_result['gsd_ratio']
                
                self.log_message.emit(f"✅ Bucket calibration successful!")
                self.log_message.emit(f"   Detected {bucket_count} buckets")
                self.log_message.emit(f"   Bucket GSD: {bucket_gsd:.4f} m/px")
                self.log_message.emit(f"   Error: {error_percent:.1f}%")
                self.log_message.emit(f"   Correction factor: {correction_factor:.3f}")
                
                # Show results dialog
                if error_percent > 10:
                    message = (f"Bucket Calibration Results:\n\n"
                             f"Detected {bucket_count} Home Depot buckets\n"
                             f"Theoretical GSD: {theoretical_gsd:.4f} m/px\n"
                             f"Bucket-measured GSD: {bucket_gsd:.4f} m/px\n"
                             f"Error: {error_percent:.1f}%\n"
                             f"Correction factor: {correction_factor:.3f}\n\n"
                             f"⚠️ Significant error detected!\n"
                             f"Consider using bucket-corrected GSD for improved accuracy.\n\n"
                             f"Would you like to apply the correction factor to future mosaics?")
                    
                    reply = QMessageBox.question(self, "GSD Calibration Results", message,
                                               QMessageBox.Yes | QMessageBox.No)
                    
                    if reply == QMessageBox.Yes:
                        # Store correction factor for use in mosaic generation
                        self.gsd_correction_factor = correction_factor
                        self.log_message.emit(f"GSD correction factor ({correction_factor:.3f}) will be applied to mosaics")
                else:
                    QMessageBox.information(self, "GSD Calibration Results",
                                          f"Bucket Calibration Successful!\n\n"
                                          f"Detected {bucket_count} Home Depot buckets\n"
                                          f"GSD error: {error_percent:.1f}% (within acceptable range)\n"
                                          f"Current GSD calculations appear accurate.")
                
            else:
                error_msg = validation_result.get('error', 'Unknown error')
                bucket_count = validation_result.get('bucket_count', 0)
                
                self.log_message.emit(f"❌ Bucket calibration failed: {error_msg}")
                
                if bucket_count == 0:
                    # Offer manual bucket selection when automatic detection fails
                    reply = QMessageBox.question(self, "Bucket Detection Failed",
                                               f"No Home Depot buckets detected in image {bucket_image}.\n\n"
                                               f"This could be due to:\n"
                                               f"• Buckets not visible or too small in the image\n"
                                               f"• Color detection parameters need adjustment\n"
                                               f"• Image quality or lighting issues\n\n"
                                               f"Would you like to manually select bucket locations in the image?",
                                               QMessageBox.Yes | QMessageBox.No)
                    
                    if reply == QMessageBox.Yes:
                        self.manual_bucket_selection(bucket_image_path, metadata, theoretical_gsd, altitude_agl)
                        return  # Exit early since manual selection handles the rest
                else:
                    QMessageBox.warning(self, "GSD Calculation Failed",
                                      f"Detected {bucket_count} potential buckets but could not calculate GSD.\n"
                                      f"Error: {error_msg}")
                
        except Exception as e:
            self.log_message.emit(f"❌ Bucket calibration error: {str(e)}")
            QMessageBox.critical(self, "Calibration Error", 
                               f"An error occurred during bucket calibration:\n{str(e)}")
    
    def manual_bucket_selection(self, bucket_image_path, metadata, theoretical_gsd, altitude_agl):
        """Handle manual bucket selection when automatic detection fails"""
        try:
            from gui_dialogs.bucket_selection_dialog import BucketSelectionDialog
            
            self.log_message.emit("Opening interactive bucket selection dialog...")
            
            # Create and show the bucket selection dialog
            dialog = BucketSelectionDialog(bucket_image_path, self)
            
            if dialog.exec() == QDialog.Accepted:
                # Get the manual selection results
                gsd_result = dialog.calculate_gsd_from_selections()
                
                if gsd_result and gsd_result['validation_successful']:
                    bucket_count = gsd_result['bucket_count']
                    bucket_gsd = gsd_result['median_gsd']
                    
                    # Calculate error compared to theoretical GSD
                    error_percent = abs(bucket_gsd - theoretical_gsd) / theoretical_gsd * 100
                    correction_factor = theoretical_gsd / bucket_gsd
                    
                    self.log_message.emit(f"✅ Manual bucket selection successful!")
                    self.log_message.emit(f"   Selected {bucket_count} buckets manually")
                    self.log_message.emit(f"   Manual GSD: {bucket_gsd:.4f} m/px")
                    self.log_message.emit(f"   Theoretical GSD: {theoretical_gsd:.4f} m/px")
                    self.log_message.emit(f"   Error: {error_percent:.1f}%")
                    self.log_message.emit(f"   Correction factor: {correction_factor:.3f}")
                    
                    # Show results dialog
                    if error_percent > 10:
                        message = (f"Manual Bucket Selection Results:\n\n"
                                 f"Selected {bucket_count} buckets manually\n"
                                 f"Theoretical GSD: {theoretical_gsd:.4f} m/px\n"
                                 f"Manual GSD: {bucket_gsd:.4f} m/px\n"
                                 f"Error: {error_percent:.1f}%\n"
                                 f"Correction factor: {correction_factor:.3f}\n\n"
                                 f"⚠️ Significant error detected!\n"
                                 f"Consider using bucket-corrected GSD for improved accuracy.\n\n"
                                 f"Would you like to apply the correction factor to future mosaics?")
                        
                        reply = QMessageBox.question(self, "Manual GSD Calibration Results", message,
                                                   QMessageBox.Yes | QMessageBox.No)
                        
                        if reply == QMessageBox.Yes:
                            # Store correction factor for use in mosaic generation
                            self.gsd_correction_factor = correction_factor
                            self.log_message.emit(f"GSD correction factor ({correction_factor:.3f}) will be applied to mosaics")
                    else:
                        QMessageBox.information(self, "Manual GSD Calibration Results",
                                              f"Manual Bucket Selection Successful!\n\n"
                                              f"Selected {bucket_count} buckets manually\n"
                                              f"GSD error: {error_percent:.1f}% (within acceptable range)\n"
                                              f"Current GSD calculations appear accurate.")
                else:
                    QMessageBox.warning(self, "Manual Selection Failed",
                                      "Could not calculate GSD from manual bucket selections.\n"
                                      "Please ensure you selected valid bucket locations.")
            else:
                self.log_message.emit("Manual bucket selection cancelled by user")
                
        except ImportError:
            QMessageBox.critical(self, "Feature Not Available",
                               "Interactive bucket selection requires additional dependencies.\n"
                               "Please ensure PIL/Pillow and OpenCV are installed.")
        except Exception as e:
            self.log_message.emit(f"❌ Manual bucket selection error: {str(e)}")
            QMessageBox.critical(self, "Manual Selection Error",
                               f"An error occurred during manual bucket selection:\n{str(e)}")
    
    def open_directory(self, directory_path):
        """Open directory with default file manager"""
        import subprocess
        import platform
        
        try:
            if platform.system() == "Darwin":  # macOS
                subprocess.run(["open", directory_path])
            elif platform.system() == "Windows":
                subprocess.run(["explorer", directory_path])
            else:  # Linux
                subprocess.run(["xdg-open", directory_path])
                
            self.log_message.emit(f"Opened directory: {directory_path}")
        except Exception as e:
            self.log_message.emit(f"Could not open directory: {str(e)}")
            QMessageBox.information(self, "Directory Location", 
                                  f"Files saved to:\n{directory_path}")
    
    def start_gps_mosaic_generation(self):
        """Start GPS-Feature mosaic generation"""
        # Validate inputs
        metadata_csv = self.metadata_csv_edit.text().strip()
        image_directory = self.image_dir_edit.text().strip()
        output_dir = self.output_dir_edit.text().strip()
        
        if not metadata_csv or not Path(metadata_csv).exists():
            QMessageBox.warning(self, "Input Error", "Please select a valid metadata CSV file")
            return
        
        if not image_directory or not Path(image_directory).exists():
            QMessageBox.warning(self, "Input Error", "Please select a valid image directory")
            return
        
        # Create output directory
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        
        # Get settings
        max_images = self.mosaic_max_images_spin.value() if self.mosaic_max_images_spin.value() > 0 else None
        feature_matches_file = self.feature_matches_edit.text().strip()
        
        # Parse mosaic size
        size_text = self.mosaic_size_combo.currentText()
        if "8000x6000" in size_text:
            mosaic_size = (8000, 6000)
        elif "12000x9000" in size_text:
            mosaic_size = (12000, 9000)
        elif "16000x12000" in size_text:
            mosaic_size = (16000, 12000)
        elif "4000x3000" in size_text:
            mosaic_size = (4000, 3000)
        else:
            mosaic_size = (8000, 6000)
        
        # Check if feature matches file exists
        if feature_matches_file and not Path(feature_matches_file).exists():
            reply = QMessageBox.question(
                self, "Feature Matches Not Found", 
                f"Feature matches file not found: {feature_matches_file}\n\n"
                "Continue with GPS positioning only?",
                QMessageBox.Yes | QMessageBox.No
            )
            if reply == QMessageBox.No:
                return
            feature_matches_file = None
        
        # Generate output filename
        output_filename = f"gps_feature_mosaic_{max_images if max_images else 'all'}images.tiff"
        output_path = Path(output_dir) / output_filename
        
        # Update UI
        self.generate_gps_mosaic_btn.setEnabled(False)
        self.generate_timelapse_btn.setEnabled(False)
        self.analyze_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(0)
        
        # Start worker thread
        self.gps_mosaic_worker = GPSFeatureMosaicWorker(
            metadata_csv, image_directory, feature_matches_file,
            str(output_path), max_images, mosaic_size, self.gsd_correction_factor
        )
        
        # Connect signals
        self.gps_mosaic_worker.progress_updated.connect(self.on_progress_updated)
        self.gps_mosaic_worker.log_message.connect(self.log_message.emit)
        self.gps_mosaic_worker.mosaic_completed.connect(self.on_gps_mosaic_completed)
        self.gps_mosaic_worker.mosaic_failed.connect(self.on_gps_mosaic_failed)
        
        # Start processing
        self.gps_mosaic_worker.start()
        self.log_message.emit("Started GPS-Feature mosaic generation...")
    
    def on_gps_mosaic_completed(self, mosaic_path):
        """Handle successful GPS-Feature mosaic completion"""
        self.log_message.emit(f"✅ GPS-Feature mosaic generated: {mosaic_path}")
        
        # Update UI
        self.generate_gps_mosaic_btn.setEnabled(True)
        self.generate_timelapse_btn.setEnabled(True)
        self.analyze_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.progress_bar.setVisible(False)
        self.status_label.setText("GPS-Feature mosaic completed")
        
        # Get file size
        file_size_mb = Path(mosaic_path).stat().st_size / (1024 * 1024)
        
        # Show success message with option to open mosaic
        reply = QMessageBox.question(
            self, "GPS-Feature Mosaic Complete", 
            f"GPS-Feature mosaic generated successfully!\n\n"
            f"Location: {mosaic_path}\n"
            f"File size: {file_size_mb:.1f} MB\n\n"
            "Would you like to open the mosaic directory?",
            QMessageBox.Yes | QMessageBox.No
        )
        
        if reply == QMessageBox.Yes:
            self.open_directory(str(Path(mosaic_path).parent))
    
    
    

    
    def run_fast_iterative_alignment(self):
        """Run fast iterative GPS-guided alignment with rotation support"""
        try:
            # Validate inputs
            metadata_csv = self.metadata_csv_edit.text().strip()
            image_dir = self.image_dir_edit.text().strip()
            
            if not metadata_csv or not Path(metadata_csv).exists():
                QMessageBox.warning(self, "Input Error", "Please select a valid metadata CSV file.")
                return
                
            if not image_dir or not Path(image_dir).exists():
                QMessageBox.warning(self, "Input Error", "Please select a valid image directory.")
                return
            
            # Import the fast iterative aligner
            import sys
            sys.path.append(str(Path(__file__).parent.parent))
            from fast_iterative_aligner import FastIterativeAligner
            
            # Create output directory
            output_dir = Path(self.output_dir_edit.text().strip() or "fast_iterative_alignment")
            output_dir.mkdir(exist_ok=True)
            
            self.log_message.emit("⚡ Starting fast iterative alignment with rotation support...")
            self.log_message.emit("Features: Homography transforms, parallel processing, rotation correction")
            
            # Create fast iterative aligner
            aligner = FastIterativeAligner(
                metadata_csv=metadata_csv,
                image_directory=image_dir
            )
            
            # Run fast iterative alignment
            final_mosaic = aligner.run_fast_iterative_alignment(
                output_dir=str(output_dir),
                convergence_threshold=2.0  # Faster convergence
            )
            
            self.log_message.emit(f"✅ Fast iterative alignment completed: {final_mosaic}")
            self.log_message.emit(f"Optimizations: Homography transforms, parallel features, rotation support")
            
            # Show success message
            reply = QMessageBox.question(
                self, "Fast Iterative Alignment Complete", 
                f"Fast iterative alignment with rotation completed!\n\n"
                f"Speed optimizations:\n"
                f"• Homography transforms (translation + rotation + scale)\n"
                f"• Parallel feature extraction\n"
                f"• Spatial indexing for pair finding\n"
                f"• Feature caching\n"
                f"• Only 3 iterations for fast convergence\n\n"
                f"Final result: {final_mosaic}\n\n"
                "This approach handles rotation and scale corrections\n"
                "while being much faster than the basic version.\n\n"
                "Would you like to open the results directory?",
                QMessageBox.Yes | QMessageBox.No
            )
            
            if reply == QMessageBox.Yes:
                self.open_directory(str(output_dir))
                
        except Exception as e:
            error_msg = f"Failed to run fast iterative alignment: {str(e)}"
            self.log_message.emit(f"❌ {error_msg}")
            QMessageBox.critical(self, "Fast Iterative Alignment Error", error_msg)
    
    def on_gps_mosaic_failed(self, error_message):
        """Handle GPS-Feature mosaic generation failure"""
        self.log_message.emit(f"❌ GPS-Feature mosaic generation failed: {error_message}")
        QMessageBox.critical(self, "GPS-Feature Mosaic Failed", error_message)
        self.generate_gps_mosaic_btn.setEnabled(True)
        self.generate_timelapse_btn.setEnabled(True)
        self.analyze_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.progress_bar.setVisible(False)
        self.status_label.setText("GPS-Feature mosaic generation failed")
    

    def start_heading_corrected_stitching(self):
        """Start heading-corrected sequential stitching"""
        # Validate inputs
        metadata_csv = self.metadata_csv_edit.text().strip()
        image_directory = self.image_dir_edit.text().strip()
        output_dir = self.output_dir_edit.text().strip()
        
        if not metadata_csv or not Path(metadata_csv).exists():
            QMessageBox.warning(self, "Input Error", "Please select a valid metadata CSV file")
            return
        
        if not image_directory or not Path(image_directory).exists():
            QMessageBox.warning(self, "Input Error", "Please select a valid image directory")
            return
        
        # Create output directory
        output_dir = Path(output_dir) / "heading_corrected_stitching"
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Get number of images to process
        max_images = self.sequential_images_spin.value()
        
        # Update UI
        self.heading_corrected_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(0)
        
        # Start worker thread
        self.heading_corrected_worker = HeadingCorrectedStitchingWorker(
            metadata_csv=metadata_csv,
            image_directory=image_directory,
            output_dir=str(output_dir),
            max_images=max_images
        )
        
        # Connect signals
        self.heading_corrected_worker.progress_updated.connect(self.on_progress_updated)
        self.heading_corrected_worker.log_message.connect(self.log_message.emit)
        self.heading_corrected_worker.stitching_completed.connect(self.on_heading_corrected_completed)
        self.heading_corrected_worker.stitching_failed.connect(self.on_heading_corrected_failed)
        
        # Start processing
        self.heading_corrected_worker.start()
        self.log_message.emit("Started heading-corrected sequential stitching...")

    def on_heading_corrected_completed(self, result_path):
        """Handle successful heading-corrected stitching completion"""
        self.log_message.emit(f"✅ Heading-corrected stitching completed: {result_path}")
        
        # Update UI
        self.heading_corrected_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.progress_bar.setVisible(False)
        self.status_label.setText("Heading-corrected stitching completed")
        
        # Get file size
        file_size_mb = Path(result_path).stat().st_size / (1024 * 1024)
        
        # Show success message with option to open result
        reply = QMessageBox.question(
            self, "Heading-Corrected Stitching Complete", 
            f"Sequential stitching with heading correction completed successfully!\n\n"
            f"Location: {result_path}\n"
            f"File size: {file_size_mb:.1f} MB\n\n"
            "Would you like to open the result directory?",
            QMessageBox.Yes | QMessageBox.No
        )
        
        if reply == QMessageBox.Yes:
            import subprocess
            import platform
            result_dir = Path(result_path).parent
            if platform.system() == "Darwin":  # macOS
                subprocess.run(["open", str(result_dir)])
            elif platform.system() == "Windows":
                subprocess.run(["explorer", str(result_dir)])
            else:  # Linux
                subprocess.run(["xdg-open", str(result_dir)])

    def on_heading_corrected_failed(self, error_message):
        """Handle heading-corrected stitching failure"""
        self.log_message.emit(f"❌ Heading-corrected stitching failed: {error_message}")
        QMessageBox.critical(self, "Heading-Corrected Stitching Failed", error_message)
        
        # Update UI
        self.heading_corrected_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.progress_bar.setVisible(False)
        self.status_label.setText("Stitching failed")
        
        # Update UI
        self.generate_gps_mosaic_btn.setEnabled(True)
        self.generate_timelapse_btn.setEnabled(True)
        self.analyze_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.progress_bar.setVisible(False)
        self.status_label.setText("GPS-Feature mosaic generation failed")
    
    def stop_analysis(self):
        """Stop current processing"""
        if self.worker_thread and self.worker_thread.isRunning():
            self.worker_thread.stop()
            self.worker_thread.wait()
            self.on_analysis_stopped()
        
        if self.timelapse_worker and self.timelapse_worker.isRunning():
            self.timelapse_worker.stop()
            self.timelapse_worker.wait()
            self.log_message.emit("⏹️ Time-lapse generation stopped")
        
        if self.gps_mosaic_worker and self.gps_mosaic_worker.isRunning():
            self.gps_mosaic_worker.stop()
            self.gps_mosaic_worker.wait()
            self.log_message.emit("⏹️ GPS-Feature mosaic generation stopped")
        
        if self.heading_corrected_worker and self.heading_corrected_worker.isRunning():
            self.heading_corrected_worker.stop()
            self.heading_corrected_worker.wait()
            self.log_message.emit("⏹️ Heading-corrected stitching stopped")
    
    def create_image_overlay_map(self):
        """Create GPS image overlay map using current project settings"""
        try:
            # Get current project image directory
            if not self.main_window or not hasattr(self.main_window, 'project_tab'):
                QMessageBox.warning(self, "No Project", "Please select a project first.")
                return
            
            image_directory = self.main_window.project_tab.get_image_directory()
            if not image_directory or not Path(image_directory).exists():
                QMessageBox.warning(self, "Image Directory", 
                                  "Please set the image directory in the project settings.")
                return
            
            # Check for metadata CSV
            metadata_csv = self.metadata_csv_edit.text().strip()
            if not metadata_csv or not Path(metadata_csv).exists():
                QMessageBox.warning(self, "Metadata CSV", 
                                  "Please select a valid metadata CSV file.")
                return
            
            # Create GPS image overlay visualizer
            visualizer = GPSImageOverlayVisualizer(
                metadata_csv=metadata_csv,
                image_directory=image_directory
            )
            
            # Create output directory
            output_dir = Path(self.output_dir_edit.text().strip() or "flight_analysis")
            output_dir.mkdir(exist_ok=True)
            
            self.log_message.emit("Creating coordinate system comparison maps...")
            
            # Create both geographic and UTM coordinate system maps for comparison
            comparison_results = visualizer.create_coordinate_comparison_maps(
                output_dir=str(output_dir),
                max_images=50,  # Reasonable number for GUI performance
                image_size=(60, 60),
                figsize=(20, 16)
            )
            
            # Create detailed coverage map
            coverage_path = visualizer.create_detailed_coverage_map(
                output_path=str(output_dir / "flight_coverage_analysis.png"),
                coverage_radius_m=50,
                figsize=(16, 12)
            )
            
            self.log_message.emit(f"✅ Coordinate system comparison maps created:")
            self.log_message.emit(f"  - Geographic overlay: {comparison_results['geographic_map']}")
            self.log_message.emit(f"  - UTM overlay: {comparison_results['utm_map']}")
            self.log_message.emit(f"  - Coverage analysis: {coverage_path}")
            self.log_message.emit(f"  - Comparison report: {comparison_results['comparison_report']}")
            
            # Log key findings for feature matching analysis
            analysis = comparison_results['precision_analysis']
            self.log_message.emit(f"🔍 Coordinate precision analysis:")
            self.log_message.emit(f"  - UTM X precision: {analysis['utm_precision']['x_min_diff']:.3f} meters")
            self.log_message.emit(f"  - UTM Y precision: {analysis['utm_precision']['y_min_diff']:.3f} meters")
            self.log_message.emit(f"  - Distance correlation: {analysis['spacing_analysis']['distance_correlation']:.4f}")
            self.log_message.emit(f"  - UTM provides better precision for feature matching algorithms")
            
            # Show success message
            reply = QMessageBox.question(
                self, "Coordinate System Comparison Complete", 
                f"Coordinate system comparison maps created successfully!\n\n"
                f"Geographic Overlay: {comparison_results['geographic_map']}\n"
                f"UTM Overlay: {comparison_results['utm_map']}\n"
                f"Coverage Analysis: {coverage_path}\n"
                f"Comparison Report: {comparison_results['comparison_report']}\n\n"
                "Would you like to open the output directory?",
                QMessageBox.Yes | QMessageBox.No
            )
            
            if reply == QMessageBox.Yes:
                self.open_directory(str(output_dir))
                
        except Exception as e:
            error_msg = f"Failed to create image overlay map: {str(e)}"
            self.log_message.emit(f"❌ {error_msg}")
            QMessageBox.critical(self, "Image Overlay Error", error_msg)
        
        self.on_analysis_stopped()
    
    def get_output_directory(self):
        """Get the output directory path"""
        return self.output_dir_edit.text().strip() if self.view_results_btn.isEnabled() else None
