#!/usr/bin/env python3
"""
Feature Matching Tab - GUI interface for feature detection and matching
"""

import os
import sys
from pathlib import Path
from PySide6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QLabel, 
                               QPushButton, QLineEdit, QTextEdit, QGroupBox,
                               QProgressBar, QTableWidget, QTableWidgetItem,
                               QFileDialog, QMessageBox, QGridLayout, QFrame,
                               QCheckBox, QSpinBox, QDoubleSpinBox, QComboBox,
                               QSlider, QTabWidget)
from PySide6.QtCore import Signal, Qt, QThread, QTimer
from PySide6.QtGui import QFont, QPixmap

# Import the feature matching pipeline and image processing modules
sys.path.append(str(Path(__file__).parent.parent))
from feature_matching_pipeline import FeatureMatchingPipeline
# from professional_mosaic_generator import ProfessionalMosaicGenerator  # Moved to _OldFiles
# Commented out imports for modules moved to _OldFiles
# from professional_mosaic_worker import ProfessionalMosaicWorker
# from simple_raw_mosaic import SimpleRawMosaic
# from sequential_feature_stitcher import SequentialFeatureStitcher
# from gps_guided_stitcher import GPSGuidedStitcher
# from robust_image_stitcher import RobustImageStitcher
# from advanced_gps_stitcher import AdvancedGPSStitcher
# from spatial_mosaic_stitcher import SpatialMosaicStitcher

class FeatureMatchingWorker(QThread):
    """Worker thread for feature matching"""
    
    progress_updated = Signal(int, str)
    log_message = Signal(str)
    processing_completed = Signal(str)  # Output directory
    processing_failed = Signal(str)     # Error message
    
    def __init__(self, image_directory, metadata_csv, output_dir, params):
        super().__init__()
        self.image_directory = image_directory
        self.metadata_csv = metadata_csv
        self.output_dir = output_dir
        self.params = params
        self.should_stop = False
        self.pipeline = None
    
    def run(self):
        """Run feature matching in background thread"""
        try:
            self.log_message.emit("Initializing feature matching pipeline...")
            self.progress_updated.emit(5, "Setting up pipeline...")
            
            # Create pipeline
            self.pipeline = FeatureMatchingPipeline(
                image_directory=self.image_directory,
                metadata_csv=self.metadata_csv,
                output_dir=self.output_dir
            )
            
            # Apply parameters
            self.pipeline.feature_params.update(self.params['feature_params'])
            self.pipeline.matching_params.update(self.params['matching_params'])
            self.pipeline.processing_params.update(self.params['processing_params'])
            
            self.progress_updated.emit(10, "Starting feature detection...")
            
            # Run the complete pipeline
            self.pipeline.run_complete_pipeline(force_recompute=self.params.get('force_recompute', False))
            
            if self.should_stop:
                self.log_message.emit("Processing cancelled by user")
                return
            
            self.progress_updated.emit(100, "Feature matching completed")
            self.log_message.emit("✅ Feature matching pipeline completed successfully")
            
            self.processing_completed.emit(self.output_dir)
            
        except Exception as e:
            self.processing_failed.emit(f"Feature matching failed: {str(e)}")
    
    def stop(self):
        """Stop the processing"""
        self.should_stop = True

class FeatureMatchingTab(QWidget):
    """Feature matching interface"""
    
    processing_completed = Signal(str)  # Emitted when processing completes
    log_message = Signal(str)           # Emitted for logging
    progress_updated = Signal(int, str) # Emitted for progress updates
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.main_window = parent
        self.worker_thread = None
        self.mosaic_worker = None
        self.metadata_csv_path = None
        self.image_directory_path = None
        
        self.init_ui()
    
    def init_ui(self):
        """Initialize the user interface"""
        layout = QVBoxLayout(self)
        
        # Header
        header_label = QLabel("Feature Matching & Image Processing")
        header_label.setFont(QFont("Arial", 16, QFont.Bold))
        layout.addWidget(header_label)
        
        # Description
        desc_label = QLabel("Detect keypoints, match features, and create high-quality mosaics from overlapping drone images using advanced computer vision algorithms")
        desc_label.setWordWrap(True)
        layout.addWidget(desc_label)
        
        # Create tab widget for parameters
        tab_widget = QTabWidget()
        
        # Input/Output tab
        io_tab = self.create_io_tab()
        tab_widget.addTab(io_tab, "Input/Output")
        
        # Feature Detection tab
        feature_tab = self.create_feature_tab()
        tab_widget.addTab(feature_tab, "Feature Detection")
        
        # Matching tab
        matching_tab = self.create_matching_tab()
        tab_widget.addTab(matching_tab, "Matching")
        
        # Processing tab
        processing_tab = self.create_processing_tab()
        tab_widget.addTab(processing_tab, "Processing")
        
        # Image Processing tab
        image_processing_tab = self.create_image_processing_tab()
        tab_widget.addTab(image_processing_tab, "Image Processing")
        
        layout.addWidget(tab_widget)
        
        # Processing controls - organized in multiple rows
        controls_group = QGroupBox("Processing Controls")
        controls_main_layout = QVBoxLayout(controls_group)
        
        # First row: Feature matching controls
        first_row_layout = QHBoxLayout()
        
        self.process_btn = QPushButton("🔍 Start Feature Matching")
        self.process_btn.setMinimumHeight(40)
        self.process_btn.clicked.connect(self.start_processing)
        self.process_btn.setEnabled(False)
        first_row_layout.addWidget(self.process_btn)
        
        self.stop_btn = QPushButton("⏹️ Stop")
        self.stop_btn.setMinimumHeight(40)
        self.stop_btn.clicked.connect(self.stop_processing)
        self.stop_btn.setEnabled(False)
        first_row_layout.addWidget(self.stop_btn)
        
        self.view_results_btn = QPushButton("📊 View Results")
        self.view_results_btn.setMinimumHeight(40)
        self.view_results_btn.clicked.connect(self.view_results)
        self.view_results_btn.setEnabled(False)
        first_row_layout.addWidget(self.view_results_btn)
        
        first_row_layout.addStretch()
        controls_main_layout.addLayout(first_row_layout)
        
        # Mosaic buttons removed - functionality moved to Flight Analysis tab
        
        layout.addWidget(controls_group)
        
        # Progress bar
        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        layout.addWidget(self.progress_bar)
        
        # Status display
        self.status_label = QLabel("Ready - waiting for metadata")
        self.status_label.setStyleSheet("QLabel { color: #666; font-style: italic; }")
        layout.addWidget(self.status_label)
    
    def create_io_tab(self):
        """Create input/output settings tab"""
        widget = QWidget()
        layout = QVBoxLayout(widget)
        
        # Input group
        input_group = QGroupBox("Input Settings")
        input_layout = QGridLayout(input_group)
        
        # Image directory
        input_layout.addWidget(QLabel("Image Directory:"), 0, 0)
        self.image_dir_edit = QLineEdit()
        self.image_dir_edit.setPlaceholderText("Directory containing DNG files...")
        self.image_dir_edit.textChanged.connect(self.on_image_directory_changed)
        input_layout.addWidget(self.image_dir_edit, 0, 1)
        
        browse_btn = QPushButton("Browse...")
        browse_btn.clicked.connect(self.browse_image_directory)
        input_layout.addWidget(browse_btn, 0, 2)
        
        # Metadata CSV
        input_layout.addWidget(QLabel("Metadata CSV:"), 1, 0)
        self.metadata_csv_edit = QLineEdit()
        self.metadata_csv_edit.setPlaceholderText("CSV file from metadata extraction...")
        input_layout.addWidget(self.metadata_csv_edit, 1, 1)
        
        browse_csv_btn = QPushButton("Browse...")
        browse_csv_btn.clicked.connect(self.browse_metadata_csv)
        input_layout.addWidget(browse_csv_btn, 1, 2)
        
        layout.addWidget(input_group)
        
        # Output group
        output_group = QGroupBox("Output Settings")
        output_layout = QGridLayout(output_group)
        
        # Output directory
        output_layout.addWidget(QLabel("Output Directory:"), 0, 0)
        self.output_dir_edit = QLineEdit()
        self.output_dir_edit.setText("feature_matching")
        output_layout.addWidget(self.output_dir_edit, 0, 1)
        
        browse_out_btn = QPushButton("Browse...")
        browse_out_btn.clicked.connect(self.browse_output_directory)
        output_layout.addWidget(browse_out_btn, 0, 2)
        
        layout.addWidget(output_group)
        
        layout.addStretch()
        return widget
    
    def create_feature_tab(self):
        """Create feature detection settings tab"""
        widget = QWidget()
        layout = QVBoxLayout(widget)
        
        # Algorithm group
        algo_group = QGroupBox("Feature Detection Algorithm")
        algo_layout = QGridLayout(algo_group)
        
        # Algorithm selection
        algo_layout.addWidget(QLabel("Algorithm:"), 0, 0)
        self.algorithm_combo = QComboBox()
        self.algorithm_combo.addItems(["SIFT", "ORB", "AKAZE"])
        self.algorithm_combo.setCurrentText("SIFT")
        algo_layout.addWidget(self.algorithm_combo, 0, 1)
        
        # Max features
        algo_layout.addWidget(QLabel("Max Features:"), 1, 0)
        self.max_features_spin = QSpinBox()
        self.max_features_spin.setRange(500, 10000)
        self.max_features_spin.setValue(2000)
        algo_layout.addWidget(self.max_features_spin, 1, 1)
        
        layout.addWidget(algo_group)
        
        # SIFT-specific parameters
        sift_group = QGroupBox("SIFT Parameters")
        sift_layout = QGridLayout(sift_group)
        
        # Contrast threshold
        sift_layout.addWidget(QLabel("Contrast Threshold:"), 0, 0)
        self.contrast_threshold_spin = QDoubleSpinBox()
        self.contrast_threshold_spin.setRange(0.01, 0.2)
        self.contrast_threshold_spin.setValue(0.04)
        self.contrast_threshold_spin.setDecimals(3)
        sift_layout.addWidget(self.contrast_threshold_spin, 0, 1)
        
        # Edge threshold
        sift_layout.addWidget(QLabel("Edge Threshold:"), 1, 0)
        self.edge_threshold_spin = QSpinBox()
        self.edge_threshold_spin.setRange(5, 50)
        self.edge_threshold_spin.setValue(10)
        sift_layout.addWidget(self.edge_threshold_spin, 1, 1)
        
        # Sigma
        sift_layout.addWidget(QLabel("Sigma:"), 2, 0)
        self.sigma_spin = QDoubleSpinBox()
        self.sigma_spin.setRange(0.5, 5.0)
        self.sigma_spin.setValue(1.6)
        self.sigma_spin.setDecimals(2)
        sift_layout.addWidget(self.sigma_spin, 2, 1)
        
        layout.addWidget(sift_group)
        
        layout.addStretch()
        return widget
    
    def create_matching_tab(self):
        """Create matching settings tab"""
        widget = QWidget()
        layout = QVBoxLayout(widget)
        
        # Matcher group
        matcher_group = QGroupBox("Feature Matching")
        matcher_layout = QGridLayout(matcher_group)
        
        # Matcher type
        matcher_layout.addWidget(QLabel("Matcher Type:"), 0, 0)
        self.matcher_combo = QComboBox()
        self.matcher_combo.addItems(["FLANN", "BF"])
        self.matcher_combo.setCurrentText("FLANN")
        matcher_layout.addWidget(self.matcher_combo, 0, 1)
        
        # Ratio threshold
        matcher_layout.addWidget(QLabel("Ratio Threshold:"), 1, 0)
        self.ratio_threshold_spin = QDoubleSpinBox()
        self.ratio_threshold_spin.setRange(0.5, 0.9)
        self.ratio_threshold_spin.setValue(0.7)
        self.ratio_threshold_spin.setDecimals(2)
        matcher_layout.addWidget(self.ratio_threshold_spin, 1, 1)
        
        # Min matches
        matcher_layout.addWidget(QLabel("Min Matches:"), 2, 0)
        self.min_matches_spin = QSpinBox()
        self.min_matches_spin.setRange(10, 200)
        self.min_matches_spin.setValue(50)
        matcher_layout.addWidget(self.min_matches_spin, 2, 1)
        
        layout.addWidget(matcher_group)
        
        # RANSAC group
        ransac_group = QGroupBox("RANSAC Parameters")
        ransac_layout = QGridLayout(ransac_group)
        
        # RANSAC threshold
        ransac_layout.addWidget(QLabel("Threshold (pixels):"), 0, 0)
        self.ransac_threshold_spin = QDoubleSpinBox()
        self.ransac_threshold_spin.setRange(1.0, 20.0)
        self.ransac_threshold_spin.setValue(5.0)
        self.ransac_threshold_spin.setDecimals(1)
        ransac_layout.addWidget(self.ransac_threshold_spin, 0, 1)
        
        # RANSAC confidence
        ransac_layout.addWidget(QLabel("Confidence:"), 1, 0)
        self.ransac_confidence_spin = QDoubleSpinBox()
        self.ransac_confidence_spin.setRange(0.9, 0.999)
        self.ransac_confidence_spin.setValue(0.99)
        self.ransac_confidence_spin.setDecimals(3)
        ransac_layout.addWidget(self.ransac_confidence_spin, 1, 1)
        
        layout.addWidget(ransac_group)
        
        layout.addStretch()
        return widget
    
    def create_processing_tab(self):
        """Create processing settings tab"""
        widget = QWidget()
        layout = QVBoxLayout(widget)
        
        # Processing group
        proc_group = QGroupBox("Processing Options")
        proc_layout = QGridLayout(proc_group)
        
        # Image scale
        proc_layout.addWidget(QLabel("Image Scale:"), 0, 0)
        self.image_scale_spin = QDoubleSpinBox()
        self.image_scale_spin.setRange(0.1, 1.0)
        self.image_scale_spin.setValue(0.5)
        self.image_scale_spin.setDecimals(2)
        proc_layout.addWidget(self.image_scale_spin, 0, 1)
        
        # Overlap threshold
        proc_layout.addWidget(QLabel("Overlap Threshold:"), 1, 0)
        self.overlap_threshold_spin = QDoubleSpinBox()
        self.overlap_threshold_spin.setRange(0.3, 0.9)
        self.overlap_threshold_spin.setValue(0.6)
        self.overlap_threshold_spin.setDecimals(2)
        proc_layout.addWidget(self.overlap_threshold_spin, 1, 1)
        
        # Max distance
        proc_layout.addWidget(QLabel("Max Distance (km):"), 2, 0)
        self.max_distance_spin = QDoubleSpinBox()
        self.max_distance_spin.setRange(0.05, 2.0)
        self.max_distance_spin.setValue(0.2)
        self.max_distance_spin.setDecimals(2)
        proc_layout.addWidget(self.max_distance_spin, 2, 1)
        
        layout.addWidget(proc_group)
        
        # Advanced options
        advanced_group = QGroupBox("Advanced Options")
        advanced_layout = QVBoxLayout(advanced_group)
        
        # Multiprocessing
        self.use_multiprocessing_check = QCheckBox("Use Multiprocessing")
        self.use_multiprocessing_check.setChecked(True)
        advanced_layout.addWidget(self.use_multiprocessing_check)
        
        # Force recompute
        self.force_recompute_check = QCheckBox("Force Recompute (ignore existing results)")
        self.force_recompute_check.setChecked(False)
        advanced_layout.addWidget(self.force_recompute_check)
        
        layout.addWidget(advanced_group)
        
        layout.addStretch()
        return widget
    
    def create_image_processing_tab(self):
        """Create image processing settings tab"""
        widget = QWidget()
        layout = QVBoxLayout(widget)
        
        # Mosaic settings group
        mosaic_group = QGroupBox("Mosaic Generation Settings")
        mosaic_layout = QGridLayout(mosaic_group)
        
        # Max images
        mosaic_layout.addWidget(QLabel("Max Images:"), 0, 0)
        self.max_images_spin = QSpinBox()
        self.max_images_spin.setRange(0, 10000)
        self.max_images_spin.setValue(0)
        self.max_images_spin.setSpecialValueText("All images")
        self.max_images_spin.setToolTip("Maximum number of images to process (0 = all)")
        mosaic_layout.addWidget(self.max_images_spin, 0, 1)
        
        # Output resolution
        mosaic_layout.addWidget(QLabel("Output Resolution:"), 1, 0)
        self.resolution_combo = QComboBox()
        self.resolution_combo.addItems([
            "6000x4000 (Standard)",
            "8000x6000 (High)", 
            "10000x8000 (Very High)",
            "12000x9000 (Ultra)"
        ])
        self.resolution_combo.setCurrentText("8000x6000 (High)")
        mosaic_layout.addWidget(self.resolution_combo, 1, 1)
        
        layout.addWidget(mosaic_group)
        
        # Advanced stitching settings
        advanced_group = QGroupBox("Advanced Stitching Settings")
        advanced_layout = QGridLayout(advanced_group)
        
        # Overlap threshold for spatial stitching
        advanced_layout.addWidget(QLabel("Spatial Overlap Threshold:"), 0, 0)
        self.spatial_overlap_spin = QDoubleSpinBox()
        self.spatial_overlap_spin.setRange(0.1, 0.9)
        self.spatial_overlap_spin.setValue(0.2)
        self.spatial_overlap_spin.setDecimals(2)
        self.spatial_overlap_spin.setToolTip("Minimum overlap required for spatial stitching")
        advanced_layout.addWidget(self.spatial_overlap_spin, 0, 1)
        
        # Feature detector preference
        advanced_layout.addWidget(QLabel("Preferred Detector:"), 1, 0)
        self.detector_preference_combo = QComboBox()
        self.detector_preference_combo.addItems(["SIFT", "ORB", "AKAZE", "Auto"])
        self.detector_preference_combo.setCurrentText("Auto")
        self.detector_preference_combo.setToolTip("Preferred feature detector for advanced stitching")
        advanced_layout.addWidget(self.detector_preference_combo, 1, 1)
        
        # RANSAC confidence
        advanced_layout.addWidget(QLabel("RANSAC Confidence:"), 2, 0)
        self.stitching_ransac_spin = QDoubleSpinBox()
        self.stitching_ransac_spin.setRange(0.9, 0.999)
        self.stitching_ransac_spin.setValue(0.999)
        self.stitching_ransac_spin.setDecimals(3)
        self.stitching_ransac_spin.setToolTip("RANSAC confidence for geometric verification")
        advanced_layout.addWidget(self.stitching_ransac_spin, 2, 1)
        
        layout.addWidget(advanced_group)
        
        # Quality settings
        quality_group = QGroupBox("Quality Settings")
        quality_layout = QVBoxLayout(quality_group)
        
        # Enable optimization
        self.enable_optimization_check = QCheckBox("Enable Non-linear Optimization")
        self.enable_optimization_check.setChecked(True)
        self.enable_optimization_check.setToolTip("Use Levenberg-Marquardt optimization for sub-pixel accuracy")
        quality_layout.addWidget(self.enable_optimization_check)
        
        # Enable multi-scale
        self.enable_multiscale_check = QCheckBox("Enable Multi-scale Processing")
        self.enable_multiscale_check.setChecked(True)
        self.enable_multiscale_check.setToolTip("Process images at multiple scales for better feature detection")
        quality_layout.addWidget(self.enable_multiscale_check)
        
        # Enable weighted blending
        self.enable_blending_check = QCheckBox("Enable Advanced Blending")
        self.enable_blending_check.setChecked(True)
        self.enable_blending_check.setToolTip("Use distance-based weighted blending for seamless mosaics")
        quality_layout.addWidget(self.enable_blending_check)
        
        layout.addWidget(quality_group)
        
        layout.addStretch()
        return widget
    
    def on_image_directory_changed(self, text):
        """Handle image directory text field changes"""
        self.image_directory_path = text.strip() if text.strip() else None
        self.check_inputs()
    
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
    
    def on_metadata_available(self, csv_path):
        """Called when metadata extraction is completed"""
        self.metadata_csv_path = csv_path
        self.metadata_csv_edit.setText(csv_path)
        
        # Load project settings (this should set image directory)
        self.load_project_settings()
        
        # Also set image_directory_path if it's not already set
        if not self.image_directory_path and self.image_dir_edit.text().strip():
            self.image_directory_path = self.image_dir_edit.text().strip()
        
        self.status_label.setText("Ready - metadata available")
        self.check_inputs()
        
        self.log_message.emit("Metadata available for feature matching")
    
    def load_project_settings(self):
        """Load settings from current project"""
        if self.main_window and hasattr(self.main_window, 'project_tab'):
            project_config = self.main_window.project_tab.get_project_config()
            if project_config and 'image_directory' in project_config:
                image_dir = project_config['image_directory']
                self.image_dir_edit.setText(image_dir)
                self.image_directory_path = image_dir  # Set the path variable
                
                # Set output path relative to project
                project_path = self.main_window.project_tab.get_current_project_path()
                if project_path:
                    output_path = Path(project_path) / "feature_matching"
                    self.output_dir_edit.setText(str(output_path))
    
    def check_inputs(self):
        """Check if all required inputs are available"""
        image_dir = self.image_dir_edit.text().strip()
        metadata_csv = self.metadata_csv_edit.text().strip()
        
        # Check if both inputs are valid
        has_valid_inputs = bool(image_dir and metadata_csv and 
                               Path(image_dir).exists() and Path(metadata_csv).exists())
        
        # Enable/disable feature matching button
        self.process_btn.setEnabled(has_valid_inputs)
        
        # Mosaic buttons have been removed - no longer needed
        
        # Update status message
        if has_valid_inputs:
            self.status_label.setText("Ready to start feature matching and image processing")
        else:
            if not image_dir:
                self.status_label.setText("Please select image directory")
            elif not metadata_csv:
                self.status_label.setText("Please select metadata CSV file")
            else:
                self.status_label.setText("Please check input paths")
    
    def get_parameters(self):
        """Get current parameter settings"""
        return {
            'feature_params': {
                'algorithm': self.algorithm_combo.currentText(),
                'max_features': self.max_features_spin.value(),
                'contrast_threshold': self.contrast_threshold_spin.value(),
                'edge_threshold': self.edge_threshold_spin.value(),
                'sigma': self.sigma_spin.value()
            },
            'matching_params': {
                'matcher_type': self.matcher_combo.currentText(),
                'ratio_threshold': self.ratio_threshold_spin.value(),
                'min_matches': self.min_matches_spin.value(),
                'ransac_threshold': self.ransac_threshold_spin.value(),
                'ransac_confidence': self.ransac_confidence_spin.value()
            },
            'processing_params': {
                'image_scale': self.image_scale_spin.value(),
                'overlap_threshold': self.overlap_threshold_spin.value(),
                'max_distance_km': self.max_distance_spin.value(),
                'use_multiprocessing': self.use_multiprocessing_check.isChecked()
            },
            'force_recompute': self.force_recompute_check.isChecked()
        }
    
    def start_processing(self):
        """Start feature matching process"""
        # Validate inputs
        image_dir = self.image_dir_edit.text().strip()
        metadata_csv = self.metadata_csv_edit.text().strip()
        output_dir = self.output_dir_edit.text().strip()
        
        if not all([image_dir, metadata_csv, output_dir]):
            QMessageBox.warning(self, "Input Error", "Please fill in all required fields")
            return
        
        # Create output directory
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        
        # Update UI
        self.process_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(0)
        
        # Get parameters
        params = self.get_parameters()
        
        # Start worker thread
        self.worker_thread = FeatureMatchingWorker(
            image_dir, metadata_csv, output_dir, params
        )
        
        # Connect signals
        self.worker_thread.progress_updated.connect(self.on_progress_updated)
        self.worker_thread.log_message.connect(self.log_message.emit)
        self.worker_thread.processing_completed.connect(self.on_processing_completed)
        self.worker_thread.processing_failed.connect(self.on_processing_failed)
        
        # Start processing
        self.worker_thread.start()
        self.log_message.emit("Started feature matching pipeline...")
    
    def stop_processing(self):
        """Stop the processing"""
        if self.worker_thread and self.worker_thread.isRunning():
            self.worker_thread.stop()
            self.worker_thread.wait(3000)
            
            if self.worker_thread.isRunning():
                self.worker_thread.terminate()
            
            self.on_processing_stopped()
    
    def on_progress_updated(self, value, message):
        """Handle progress updates"""
        self.progress_bar.setValue(value)
        self.progress_updated.emit(value, message)
    
    def on_processing_completed(self, output_dir):
        """Handle successful processing completion"""
        self.log_message.emit("✅ Feature matching completed successfully")
        
        # Update UI
        self.process_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.progress_bar.setVisible(False)
        self.view_results_btn.setEnabled(True)
        self.status_label.setText("Feature matching completed")
        
        # Update project status
        if self.main_window and hasattr(self.main_window, 'project_tab'):
            self.main_window.project_tab.update_processing_status('features_matched', True)
        
        # Emit completion signal
        self.processing_completed.emit(output_dir)
    
    def on_processing_failed(self, error_message):
        """Handle processing failure"""
        self.log_message.emit(f"❌ Feature matching failed: {error_message}")
        QMessageBox.critical(self, "Processing Failed", error_message)
        
        # Update UI
        self.process_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.progress_bar.setVisible(False)
        self.status_label.setText("Processing failed")
    
    def on_processing_stopped(self):
        """Handle processing stop"""
        self.log_message.emit("⏹️ Feature matching stopped")
        
        # Update UI
        self.process_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.progress_bar.setVisible(False)
        self.status_label.setText("Processing stopped")
    
    def view_results(self):
        """Open results viewer"""
        output_dir = self.output_dir_edit.text().strip()
        if output_dir and Path(output_dir).exists():
            from gui_dialogs.feature_results_dialog import FeatureResultsDialog
            dialog = FeatureResultsDialog(output_dir, self)
            dialog.exec()
        else:
            QMessageBox.information(self, "No Results", "No results to display")
    
    def get_output_directory(self):
        """Get the output directory path"""
        return self.output_dir_edit.text().strip() if self.view_results_btn.isEnabled() else None
    
    def get_mosaic_resolution(self):
        """Parse resolution from combo box"""
        resolution_text = self.resolution_combo.currentText()
        if "6000x4000" in resolution_text:
            return (6000, 4000)
        elif "8000x6000" in resolution_text:
            return (8000, 6000)
        elif "10000x8000" in resolution_text:
            return (10000, 8000)
        elif "12000x9000" in resolution_text:
            return (12000, 9000)
        else:
            return (8000, 6000)  # Default
    
    def start_professional_mosaic(self):
        """Start professional mosaic generation"""
        if not self.metadata_csv_path:
            QMessageBox.warning(self, "No Metadata", "Please select a metadata CSV file first.")
            return
        
        if not self.image_directory_path:
            QMessageBox.warning(self, "No Images", "Please select an image directory first.")
            return
        
        # Get output directory from main window
        output_dir = None
        if hasattr(self.main_window, 'current_project_dir') and self.main_window.current_project_dir:
            output_dir = str(Path(self.main_window.current_project_dir) / "professional_mosaic")
        else:
            output_dir = str(Path.cwd() / "professional_mosaic")
        
        # Create output directory
        Path(output_dir).mkdir(exist_ok=True)
        
        # Get max images setting
        max_images = self.max_images_spin.value() if self.max_images_spin.value() > 0 else None
        
        # Initialize worker
        self.mosaic_worker = ProfessionalMosaicWorker(
            metadata_csv=self.metadata_csv_path,
            image_directory=self.image_directory_path,
            output_dir=output_dir,
            project_name="satellite_quality",
            max_images=max_images
        )
        
        # Connect signals
        self.mosaic_worker.progress_updated.connect(self.on_progress_updated)
        self.mosaic_worker.log_message.connect(self.log_message.emit)
        self.mosaic_worker.mosaic_completed.connect(self.on_professional_mosaic_completed)
        self.mosaic_worker.mosaic_failed.connect(self.on_professional_mosaic_failed)
        
        # Update UI
        self.professional_mosaic_btn.setEnabled(False)
        self.process_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(0)
        self.status_label.setText("Creating satellite-quality mosaic...")
        
        # Start worker
        self.mosaic_worker.start()
        self.log_message.emit("🛰️ Starting professional mosaic generation...")
    
    def on_professional_mosaic_completed(self, output_paths):
        """Handle professional mosaic completion"""
        self.log_message.emit("✅ Professional satellite-quality mosaic created successfully!")
        
        # Update UI
        self.professional_mosaic_btn.setEnabled(True)
        self.process_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.progress_bar.setVisible(False)
        self.status_label.setText("Professional mosaic completed")
        
        # Show completion dialog
        quality_info = output_paths.get('quality_info', {})
        images_processed = quality_info.get('images_processed', 'Unknown')
        features = quality_info.get('features', [])
        
        message = f"Professional satellite-quality mosaic created successfully!\n\n"
        message += f"Images processed: {images_processed}\n\n"
        message += "Advanced features applied:\n"
        for feature in features:
            message += f"• {feature}\n"
        message += f"\nFiles created:\n"
        message += f"• High-res TIFF: {Path(output_paths['high_res']).name}\n"
        message += f"• Preview PNG: {Path(output_paths['preview']).name}\n"
        message += f"• Web JPEG: {Path(output_paths['web']).name}\n\n"
        message += "Open the output directory to view the results?"
        
        reply = QMessageBox.question(self, "Professional Mosaic Complete", message,
                                   QMessageBox.Yes | QMessageBox.No)
        
        if reply == QMessageBox.Yes:
            self.open_directory(str(Path(output_paths['high_res']).parent))
    
    def on_professional_mosaic_failed(self, error_message):
        """Handle professional mosaic failure"""
        self.log_message.emit(f"❌ Professional mosaic failed: {error_message}")
        QMessageBox.critical(self, "Professional Mosaic Failed", error_message)
        
        # Update UI
        self.professional_mosaic_btn.setEnabled(True)
        self.process_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.progress_bar.setVisible(False)
        self.status_label.setText("Professional mosaic failed")
    
    def start_raw_mosaic(self):
        """Start raw mosaic generation with zero processing"""
        if not self.metadata_csv_path:
            QMessageBox.warning(self, "No Metadata", "Please select a metadata CSV file first.")
            return
        
        if not self.image_directory_path:
            QMessageBox.warning(self, "No Images", "Please select an image directory first.")
            return
        
        try:
            # Create raw mosaic generator
            generator = SimpleRawMosaic(
                metadata_csv=self.metadata_csv_path,
                image_directory=self.image_directory_path,
                max_images=self.max_images_spin.value() if self.max_images_spin.value() > 0 else None
            )
            
            # Generate raw mosaic
            output_path = generator.save_raw_mosaic()
            
            # Show success message
            QMessageBox.information(
                self, 
                "Raw Mosaic Complete", 
                f"Raw quality mosaic saved to:\n{output_path}\n\n"
                "This preserves original image quality with zero processing."
            )
            
            # Update status
            self.status_label.setText("Raw mosaic generation completed")
            
        except Exception as e:
            QMessageBox.critical(self, "Raw Mosaic Error", f"Failed to generate raw mosaic:\n{str(e)}")
            self.status_label.setText("Raw mosaic generation failed")
    
    def start_sequential_stitching(self):
        """Start sequential feature-based stitching"""
        if not self.metadata_csv_path:
            QMessageBox.warning(self, "No Metadata", "Please select a metadata CSV file first.")
            return
        
        if not self.image_directory_path:
            QMessageBox.warning(self, "No Images", "Please select an image directory first.")
            return
        
        try:
            # Update UI
            self.sequential_stitch_btn.setEnabled(False)
            self.status_label.setText("Creating sequential feature-based mosaic...")
            
            # Create sequential stitcher
            stitcher = SequentialFeatureStitcher(
                metadata_csv=self.metadata_csv_path,
                image_directory=self.image_directory_path,
                max_images=self.max_images_spin.value() if self.max_images_spin.value() > 0 else None
            )
            
            # Generate output path
            output_dir = Path(self.output_dir_edit.text().strip())
            output_dir.mkdir(parents=True, exist_ok=True)
            output_path = output_dir / "sequential_stitched_mosaic.png"
            
            # Create mosaic
            self.log_message.emit("Starting sequential feature-based stitching...")
            result_path = stitcher.save_mosaic(str(output_path), self.get_mosaic_resolution())
            
            # Generate report
            stitcher.generate_stitching_report(str(output_dir))
            
            # Show success message
            QMessageBox.information(
                self, 
                "Sequential Stitching Complete", 
                f"Feature-based mosaic created successfully!\n\n"
                f"Location: {result_path}\n\n"
                "This mosaic uses computer vision to precisely align overlapping images."
            )
            
            # Update status
            self.status_label.setText("Sequential stitching completed")
            self.log_message.emit(f"✅ Sequential feature-based mosaic saved: {result_path}")
            
        except Exception as e:
            QMessageBox.critical(self, "Sequential Stitching Error", 
                               f"Failed to create sequential mosaic:\n{str(e)}")
            self.status_label.setText("Sequential stitching failed")
            self.log_message.emit(f"❌ Sequential stitching failed: {str(e)}")
        
        finally:
            self.sequential_stitch_btn.setEnabled(True)
    
    def start_gps_guided_stitching(self):
        """Start GPS-guided stitching with edge enhancement"""
        if not self.metadata_csv_path:
            QMessageBox.warning(self, "No Metadata", "Please select a metadata CSV file first.")
            return
        
        if not self.image_directory_path:
            QMessageBox.warning(self, "No Images", "Please select an image directory first.")
            return
        
        try:
            # Update UI
            self.gps_guided_btn.setEnabled(False)
            self.status_label.setText("Creating GPS-guided mosaic with edge enhancement...")
            
            # Create GPS-guided stitcher
            stitcher = GPSGuidedStitcher(
                metadata_csv=self.metadata_csv_path,
                image_directory=self.image_directory_path,
                max_images=self.max_images_spin.value() if self.max_images_spin.value() > 0 else None
            )
            
            # Generate output path
            output_dir = Path(self.output_dir_edit.text().strip())
            output_dir.mkdir(parents=True, exist_ok=True)
            output_path = output_dir / "gps_guided_mosaic.png"
            
            # Create mosaic
            self.log_message.emit("Starting GPS-guided stitching with edge enhancement...")
            result_path = stitcher.save_mosaic(str(output_path), self.get_mosaic_resolution())
            
            # Generate report
            stitcher.generate_registration_report(str(output_dir))
            
            # Show success message
            QMessageBox.information(
                self, 
                "GPS-Guided Stitching Complete", 
                f"Advanced mosaic created successfully!\n\n"
                f"Location: {result_path}\n\n"
                "This mosaic uses GPS constraints with edge enhancement and multiple registration methods:\n"
                "• Phase correlation for sub-pixel accuracy\n"
                "• Template matching with edge enhancement\n"
                "• GPS-constrained feature matching\n"
                "• Automatic fallback to GPS positioning"
            )
            
            # Update status
            self.status_label.setText("GPS-guided stitching completed")
            self.log_message.emit(f"✅ GPS-guided mosaic saved: {result_path}")
            
        except Exception as e:
            QMessageBox.critical(self, "GPS-Guided Stitching Error", 
                               f"Failed to create GPS-guided mosaic:\n{str(e)}")
            self.status_label.setText("GPS-guided stitching failed")
            self.log_message.emit(f"❌ GPS-guided stitching failed: {str(e)}")
        
        finally:
            self.gps_guided_btn.setEnabled(True)
    
    def start_robust_stitching(self):
        """Start robust multi-scale stitching"""
        if not self.metadata_csv_path:
            QMessageBox.warning(self, "No Metadata", "Please select a metadata CSV file first.")
            return
        
        if not self.image_directory_path:
            QMessageBox.warning(self, "No Images", "Please select an image directory first.")
            return
        
        try:
            # Update UI
            self.robust_stitch_btn.setEnabled(False)
            self.status_label.setText("Creating robust multi-scale mosaic...")
            
            # Create robust stitcher
            stitcher = RobustImageStitcher(
                metadata_csv=self.metadata_csv_path,
                image_directory=self.image_directory_path,
                max_images=self.max_images_spin.value() if self.max_images_spin.value() > 0 else None
            )
            
            # Generate output path
            output_dir = Path(self.output_dir_edit.text().strip())
            output_dir.mkdir(parents=True, exist_ok=True)
            output_path = output_dir / "robust_stitched_mosaic.png"
            
            # Create mosaic
            self.log_message.emit("Starting robust multi-scale stitching...")
            result_path = stitcher.save_mosaic(str(output_path), self.get_mosaic_resolution())
            
            # Generate report
            stitcher.generate_registration_report(str(output_dir))
            
            # Show success message
            QMessageBox.information(
                self, 
                "Robust Stitching Complete", 
                f"Multi-scale mosaic created successfully!\n\n"
                f"Location: {result_path}\n\n"
                "This mosaic uses advanced techniques:\n"
                "• Multi-detector feature matching (SIFT, ORB, AKAZE)\n"
                "• RANSAC geometric verification\n"
                "• Non-linear optimization\n"
                "• Multi-resolution pyramid processing"
            )
            
            # Update status
            self.status_label.setText("Robust stitching completed")
            self.log_message.emit(f"✅ Robust multi-scale mosaic saved: {result_path}")
            
        except Exception as e:
            QMessageBox.critical(self, "Robust Stitching Error", 
                               f"Failed to create robust mosaic:\n{str(e)}")
            self.status_label.setText("Robust stitching failed")
            self.log_message.emit(f"❌ Robust stitching failed: {str(e)}")
        
        finally:
            self.robust_stitch_btn.setEnabled(True)
    
    def start_spatial_stitching(self):
        """Start spatial mosaic stitching"""
        if not self.metadata_csv_path:
            QMessageBox.warning(self, "No Metadata", "Please select a metadata CSV file first.")
            return
        
        if not self.image_directory_path:
            QMessageBox.warning(self, "No Images", "Please select an image directory first.")
            return
        
        try:
            # Update UI
            self.spatial_stitch_btn.setEnabled(False)
            self.status_label.setText("Creating spatial mosaic with non-sequential stitching...")
            
            # Create spatial stitcher
            stitcher = SpatialMosaicStitcher(
                metadata_csv=self.metadata_csv_path,
                image_directory=self.image_directory_path,
                max_images=self.max_images_spin.value() if self.max_images_spin.value() > 0 else None
            )
            
            # Set overlap threshold from UI
            stitcher.overlap_threshold = self.spatial_overlap_spin.value()
            
            # Generate output path
            output_dir = Path(self.output_dir_edit.text().strip())
            output_dir.mkdir(parents=True, exist_ok=True)
            output_path = output_dir / "spatial_stitched_mosaic.png"
            
            # Create mosaic
            self.log_message.emit("Starting spatial mosaic stitching...")
            result_path = stitcher.save_mosaic(str(output_path), self.get_mosaic_resolution())
            
            # Generate report
            stitcher.generate_registration_report(str(output_dir))
            
            # Show success message
            QMessageBox.information(
                self, 
                "Spatial Stitching Complete", 
                f"Spatial mosaic created successfully!\n\n"
                f"Location: {result_path}\n\n"
                "This mosaic uses advanced spatial techniques:\n"
                "• KD-tree spatial indexing\n"
                "• Non-sequential image processing\n"
                "• Image footprint overlap calculation\n"
                "• Optimized for drone survey patterns"
            )
            
            # Update status
            self.status_label.setText("Spatial stitching completed")
            self.log_message.emit(f"✅ Spatial mosaic saved: {result_path}")
            
        except Exception as e:
            QMessageBox.critical(self, "Spatial Stitching Error", 
                               f"Failed to create spatial mosaic:\n{str(e)}")
            self.status_label.setText("Spatial stitching failed")
            self.log_message.emit(f"❌ Spatial stitching failed: {str(e)}")
        
        finally:
            self.spatial_stitch_btn.setEnabled(True)
    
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
