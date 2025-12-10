#!/usr/bin/env python3
"""
Dense Reconstruction Tab - GUI interface for dense point cloud generation
"""

import os
import sys
from pathlib import Path
from PySide6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QLabel, 
                               QPushButton, QLineEdit, QTextEdit, QGroupBox,
                               QProgressBar, QTableWidget, QTableWidgetItem,
                               QFileDialog, QMessageBox, QGridLayout, QFrame,
                               QCheckBox, QSpinBox, QDoubleSpinBox, QComboBox,
                               QTabWidget)
from PySide6.QtCore import Signal, Qt, QThread, QTimer
from PySide6.QtGui import QFont, QPixmap

# Import the dense reconstruction pipeline
sys.path.append(str(Path(__file__).parent.parent))
from dense_reconstruction_pipeline import DenseReconstructionPipeline

class DenseReconstructionWorker(QThread):
    """Worker thread for dense reconstruction"""
    
    progress_updated = Signal(int, str)
    log_message = Signal(str)
    processing_completed = Signal(str)  # Output directory
    processing_failed = Signal(str)     # Error message
    
    def __init__(self, bundle_adjustment_dir, image_dir, output_dir, params):
        super().__init__()
        self.bundle_adjustment_dir = bundle_adjustment_dir
        self.image_dir = image_dir
        self.output_dir = output_dir
        self.params = params
        self.should_stop = False
        self.pipeline = None
    
    def run(self):
        """Run dense reconstruction in background thread"""
        try:
            self.log_message.emit("Initializing dense reconstruction pipeline...")
            self.progress_updated.emit(5, "Setting up pipeline...")
            
            # Create pipeline
            self.pipeline = DenseReconstructionPipeline(
                bundle_adjustment_dir=self.bundle_adjustment_dir,
                image_dir=self.image_dir,
                output_dir=self.output_dir
            )
            
            # Apply parameters
            self.pipeline.stereo_params.update(self.params['stereo_params'])
            self.pipeline.filtering_params.update(self.params['filtering_params'])
            self.pipeline.dem_params.update(self.params['dem_params'])
            
            self.progress_updated.emit(10, "Loading bundle adjustment results...")
            
            # Run the complete pipeline
            stats = self.pipeline.run_complete_pipeline()
            
            if self.should_stop:
                self.log_message.emit("Processing cancelled by user")
                return
            
            self.progress_updated.emit(100, "Dense reconstruction completed")
            self.log_message.emit("✅ Dense reconstruction completed successfully")
            
            # Log statistics
            self.log_message.emit(f"Dense points generated: {stats['dense_points']:,}")
            self.log_message.emit(f"Filtered points: {stats['filtered_points']:,}")
            self.log_message.emit(f"DEM resolution: {stats['dem_resolution']:.2f} m/pixel")
            
            self.processing_completed.emit(self.output_dir)
            
        except Exception as e:
            self.processing_failed.emit(f"Dense reconstruction failed: {str(e)}")
    
    def stop(self):
        """Stop the processing"""
        self.should_stop = True

class DenseReconstructionTab(QWidget):
    """Dense reconstruction interface"""
    
    processing_completed = Signal(str)  # Emitted when processing completes
    log_message = Signal(str)           # Emitted for logging
    progress_updated = Signal(int, str) # Emitted for progress updates
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.main_window = parent
        self.worker_thread = None
        self.bundle_adjustment_dir = None
        
        self.init_ui()
    
    def init_ui(self):
        """Initialize the user interface"""
        layout = QVBoxLayout(self)
        
        # Header
        header_label = QLabel("Dense Reconstruction")
        header_label.setFont(QFont("Arial", 16, QFont.Bold))
        layout.addWidget(header_label)
        
        # Description
        desc_label = QLabel("Generate dense point clouds using multi-view stereo (MVS) reconstruction. "
                           "Creates detailed 3D models and Digital Elevation Models (DEMs) from optimized camera poses.")
        desc_label.setWordWrap(True)
        layout.addWidget(desc_label)
        
        # Create tab widget for parameters
        tab_widget = QTabWidget()
        
        # Input/Output tab
        io_tab = self.create_io_tab()
        tab_widget.addTab(io_tab, "Input/Output")
        
        # Stereo tab
        stereo_tab = self.create_stereo_tab()
        tab_widget.addTab(stereo_tab, "Stereo Matching")
        
        # Filtering tab
        filtering_tab = self.create_filtering_tab()
        tab_widget.addTab(filtering_tab, "Point Filtering")
        
        # DEM tab
        dem_tab = self.create_dem_tab()
        tab_widget.addTab(dem_tab, "DEM Generation")
        
        layout.addWidget(tab_widget)
        
        # Processing controls
        controls_layout = QHBoxLayout()
        
        self.process_btn = QPushButton("🏔️ Start Dense Reconstruction")
        self.process_btn.setMinimumHeight(40)
        self.process_btn.clicked.connect(self.start_processing)
        self.process_btn.setEnabled(False)
        controls_layout.addWidget(self.process_btn)
        
        self.stop_btn = QPushButton("⏹️ Stop")
        self.stop_btn.setMinimumHeight(40)
        self.stop_btn.clicked.connect(self.stop_processing)
        self.stop_btn.setEnabled(False)
        controls_layout.addWidget(self.stop_btn)
        
        self.view_results_btn = QPushButton("📊 View Results")
        self.view_results_btn.setMinimumHeight(40)
        self.view_results_btn.clicked.connect(self.view_results)
        self.view_results_btn.setEnabled(False)
        controls_layout.addWidget(self.view_results_btn)
        
        controls_layout.addStretch()
        layout.addLayout(controls_layout)
        
        # Progress bar
        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        layout.addWidget(self.progress_bar)
        
        # Status display
        self.status_label = QLabel("Ready - waiting for bundle adjustment results")
        self.status_label.setStyleSheet("QLabel { color: #666; font-style: italic; }")
        layout.addWidget(self.status_label)
    
    def create_io_tab(self):
        """Create input/output settings tab"""
        widget = QWidget()
        layout = QVBoxLayout(widget)
        
        # Input group
        input_group = QGroupBox("Input Settings")
        input_layout = QGridLayout(input_group)
        
        # Bundle adjustment directory
        input_layout.addWidget(QLabel("Bundle Adjustment Dir:"), 0, 0)
        self.bundle_dir_edit = QLineEdit()
        self.bundle_dir_edit.setPlaceholderText("Directory containing bundle adjustment results...")
        input_layout.addWidget(self.bundle_dir_edit, 0, 1)
        
        browse_bundle_btn = QPushButton("Browse...")
        browse_bundle_btn.clicked.connect(self.browse_bundle_directory)
        input_layout.addWidget(browse_bundle_btn, 0, 2)
        
        # Image directory
        input_layout.addWidget(QLabel("Image Directory:"), 1, 0)
        self.image_dir_edit = QLineEdit()
        self.image_dir_edit.setPlaceholderText("Directory containing original images...")
        input_layout.addWidget(self.image_dir_edit, 1, 1)
        
        browse_img_btn = QPushButton("Browse...")
        browse_img_btn.clicked.connect(self.browse_image_directory)
        input_layout.addWidget(browse_img_btn, 1, 2)
        
        layout.addWidget(input_group)
        
        # Output group
        output_group = QGroupBox("Output Settings")
        output_layout = QGridLayout(output_group)
        
        # Output directory
        output_layout.addWidget(QLabel("Output Directory:"), 0, 0)
        self.output_dir_edit = QLineEdit()
        self.output_dir_edit.setText("dense_reconstruction")
        output_layout.addWidget(self.output_dir_edit, 0, 1)
        
        browse_out_btn = QPushButton("Browse...")
        browse_out_btn.clicked.connect(self.browse_output_directory)
        output_layout.addWidget(browse_out_btn, 0, 2)
        
        layout.addWidget(output_group)
        
        layout.addStretch()
        return widget
    
    def create_stereo_tab(self):
        """Create stereo matching settings tab"""
        widget = QWidget()
        layout = QVBoxLayout(widget)
        
        # Stereo parameters
        stereo_group = QGroupBox("Stereo Matching Parameters")
        stereo_layout = QGridLayout(stereo_group)
        
        # Window size
        stereo_layout.addWidget(QLabel("Window Size:"), 0, 0)
        self.window_size_spin = QSpinBox()
        self.window_size_spin.setRange(3, 21)
        self.window_size_spin.setValue(7)
        self.window_size_spin.setSingleStep(2)
        stereo_layout.addWidget(self.window_size_spin, 0, 1)
        
        # Min disparity
        stereo_layout.addWidget(QLabel("Min Disparity:"), 1, 0)
        self.min_disparity_spin = QSpinBox()
        self.min_disparity_spin.setRange(-100, 100)
        self.min_disparity_spin.setValue(0)
        stereo_layout.addWidget(self.min_disparity_spin, 1, 1)
        
        # Num disparities
        stereo_layout.addWidget(QLabel("Num Disparities:"), 2, 0)
        self.num_disparities_spin = QSpinBox()
        self.num_disparities_spin.setRange(16, 256)
        self.num_disparities_spin.setValue(64)
        self.num_disparities_spin.setSingleStep(16)
        stereo_layout.addWidget(self.num_disparities_spin, 2, 1)
        
        # Uniqueness ratio
        stereo_layout.addWidget(QLabel("Uniqueness Ratio:"), 3, 0)
        self.uniqueness_ratio_spin = QSpinBox()
        self.uniqueness_ratio_spin.setRange(5, 50)
        self.uniqueness_ratio_spin.setValue(15)
        stereo_layout.addWidget(self.uniqueness_ratio_spin, 3, 1)
        
        # Speckle window size
        stereo_layout.addWidget(QLabel("Speckle Window Size:"), 4, 0)
        self.speckle_window_spin = QSpinBox()
        self.speckle_window_spin.setRange(50, 500)
        self.speckle_window_spin.setValue(100)
        stereo_layout.addWidget(self.speckle_window_spin, 4, 1)
        
        # Speckle range
        stereo_layout.addWidget(QLabel("Speckle Range:"), 5, 0)
        self.speckle_range_spin = QSpinBox()
        self.speckle_range_spin.setRange(1, 10)
        self.speckle_range_spin.setValue(2)
        stereo_layout.addWidget(self.speckle_range_spin, 5, 1)
        
        layout.addWidget(stereo_group)
        
        # Algorithm selection
        algo_group = QGroupBox("Algorithm Options")
        algo_layout = QVBoxLayout(algo_group)
        
        # Use SGBM
        self.use_sgbm_check = QCheckBox("Use Semi-Global Block Matching (SGBM)")
        self.use_sgbm_check.setChecked(True)
        self.use_sgbm_check.setToolTip("More accurate but slower than basic block matching")
        algo_layout.addWidget(self.use_sgbm_check)
        
        # Use WLS filter
        self.use_wls_check = QCheckBox("Use Weighted Least Squares (WLS) Filter")
        self.use_wls_check.setChecked(True)
        self.use_wls_check.setToolTip("Post-process disparity maps for better quality")
        algo_layout.addWidget(self.use_wls_check)
        
        layout.addWidget(algo_group)
        
        layout.addStretch()
        return widget
    
    def create_filtering_tab(self):
        """Create point filtering settings tab"""
        widget = QWidget()
        layout = QVBoxLayout(widget)
        
        # Statistical filtering
        stat_group = QGroupBox("Statistical Filtering")
        stat_layout = QGridLayout(stat_group)
        
        # Enable statistical filtering
        self.enable_stat_filter_check = QCheckBox("Enable Statistical Outlier Removal")
        self.enable_stat_filter_check.setChecked(True)
        stat_layout.addWidget(self.enable_stat_filter_check, 0, 0, 1, 2)
        
        # Neighbors
        stat_layout.addWidget(QLabel("Neighbors:"), 1, 0)
        self.stat_neighbors_spin = QSpinBox()
        self.stat_neighbors_spin.setRange(10, 100)
        self.stat_neighbors_spin.setValue(50)
        stat_layout.addWidget(self.stat_neighbors_spin, 1, 1)
        
        # Std ratio
        stat_layout.addWidget(QLabel("Std Ratio:"), 2, 0)
        self.stat_std_ratio_spin = QDoubleSpinBox()
        self.stat_std_ratio_spin.setRange(0.5, 5.0)
        self.stat_std_ratio_spin.setValue(2.0)
        self.stat_std_ratio_spin.setDecimals(1)
        stat_layout.addWidget(self.stat_std_ratio_spin, 2, 1)
        
        layout.addWidget(stat_group)
        
        # Radius filtering
        radius_group = QGroupBox("Radius Filtering")
        radius_layout = QGridLayout(radius_group)
        
        # Enable radius filtering
        self.enable_radius_filter_check = QCheckBox("Enable Radius Outlier Removal")
        self.enable_radius_filter_check.setChecked(True)
        radius_layout.addWidget(self.enable_radius_filter_check, 0, 0, 1, 2)
        
        # Radius
        radius_layout.addWidget(QLabel("Search Radius (m):"), 1, 0)
        self.radius_spin = QDoubleSpinBox()
        self.radius_spin.setRange(0.1, 10.0)
        self.radius_spin.setValue(1.0)
        self.radius_spin.setDecimals(1)
        radius_layout.addWidget(self.radius_spin, 1, 1)
        
        # Min neighbors
        radius_layout.addWidget(QLabel("Min Neighbors:"), 2, 0)
        self.min_neighbors_spin = QSpinBox()
        self.min_neighbors_spin.setRange(1, 20)
        self.min_neighbors_spin.setValue(5)
        radius_layout.addWidget(self.min_neighbors_spin, 2, 1)
        
        layout.addWidget(radius_group)
        
        # Height filtering
        height_group = QGroupBox("Height Filtering")
        height_layout = QGridLayout(height_group)
        
        # Enable height filtering
        self.enable_height_filter_check = QCheckBox("Enable Height Range Filtering")
        self.enable_height_filter_check.setChecked(False)
        height_layout.addWidget(self.enable_height_filter_check, 0, 0, 1, 2)
        
        # Min height
        height_layout.addWidget(QLabel("Min Height (m):"), 1, 0)
        self.min_height_spin = QDoubleSpinBox()
        self.min_height_spin.setRange(-1000, 1000)
        self.min_height_spin.setValue(0)
        height_layout.addWidget(self.min_height_spin, 1, 1)
        
        # Max height
        height_layout.addWidget(QLabel("Max Height (m):"), 2, 0)
        self.max_height_spin = QDoubleSpinBox()
        self.max_height_spin.setRange(-1000, 1000)
        self.max_height_spin.setValue(100)
        height_layout.addWidget(self.max_height_spin, 2, 1)
        
        layout.addWidget(height_group)
        
        layout.addStretch()
        return widget
    
    def create_dem_tab(self):
        """Create DEM generation settings tab"""
        widget = QWidget()
        layout = QVBoxLayout(widget)
        
        # DEM parameters
        dem_group = QGroupBox("DEM Generation Parameters")
        dem_layout = QGridLayout(dem_group)
        
        # Grid resolution
        dem_layout.addWidget(QLabel("Grid Resolution (m):"), 0, 0)
        self.grid_resolution_spin = QDoubleSpinBox()
        self.grid_resolution_spin.setRange(0.01, 10.0)
        self.grid_resolution_spin.setValue(0.1)
        self.grid_resolution_spin.setDecimals(2)
        dem_layout.addWidget(self.grid_resolution_spin, 0, 1)
        
        # Interpolation method
        dem_layout.addWidget(QLabel("Interpolation Method:"), 1, 0)
        self.interpolation_combo = QComboBox()
        self.interpolation_combo.addItems(["linear", "nearest", "cubic"])
        self.interpolation_combo.setCurrentText("linear")
        dem_layout.addWidget(self.interpolation_combo, 1, 1)
        
        # Fill holes
        self.fill_holes_check = QCheckBox("Fill Holes in DEM")
        self.fill_holes_check.setChecked(True)
        dem_layout.addWidget(self.fill_holes_check, 2, 0, 1, 2)
        
        # Smooth DEM
        self.smooth_dem_check = QCheckBox("Apply Gaussian Smoothing")
        self.smooth_dem_check.setChecked(False)
        dem_layout.addWidget(self.smooth_dem_check, 3, 0, 1, 2)
        
        # Smoothing sigma
        dem_layout.addWidget(QLabel("Smoothing Sigma:"), 4, 0)
        self.smoothing_sigma_spin = QDoubleSpinBox()
        self.smoothing_sigma_spin.setRange(0.1, 5.0)
        self.smoothing_sigma_spin.setValue(1.0)
        self.smoothing_sigma_spin.setDecimals(1)
        dem_layout.addWidget(self.smoothing_sigma_spin, 4, 1)
        
        layout.addWidget(dem_group)
        
        # Output formats
        format_group = QGroupBox("Output Formats")
        format_layout = QVBoxLayout(format_group)
        
        # Generate point cloud
        self.generate_ply_check = QCheckBox("Generate Point Cloud (PLY)")
        self.generate_ply_check.setChecked(True)
        format_layout.addWidget(self.generate_ply_check)
        
        # Generate DEM
        self.generate_dem_check = QCheckBox("Generate DEM (GeoTIFF)")
        self.generate_dem_check.setChecked(True)
        format_layout.addWidget(self.generate_dem_check)
        
        # Generate orthomosaic
        self.generate_ortho_check = QCheckBox("Generate Orthomosaic")
        self.generate_ortho_check.setChecked(False)
        format_layout.addWidget(self.generate_ortho_check)
        
        layout.addWidget(format_group)
        
        layout.addStretch()
        return widget
    
    def browse_bundle_directory(self):
        """Browse for bundle adjustment directory"""
        directory = QFileDialog.getExistingDirectory(
            self, "Select Bundle Adjustment Directory"
        )
        if directory:
            self.bundle_dir_edit.setText(directory)
            self.check_inputs()
    
    def browse_image_directory(self):
        """Browse for image directory"""
        # First try to use project image directory
        if self.main_window and hasattr(self.main_window, 'project_tab'):
            project_image_dir = self.main_window.project_tab.get_image_directory()
            if project_image_dir and Path(project_image_dir).exists():
                self.image_dir_edit.setText(project_image_dir)
                self.check_inputs()
                return
        
        # Fallback to browse dialog
        directory = QFileDialog.getExistingDirectory(
            self, "Select Image Directory"
        )
        if directory:
            self.image_dir_edit.setText(directory)
            self.check_inputs()
    
    def browse_output_directory(self):
        """Browse for output directory"""
        directory = QFileDialog.getExistingDirectory(
            self, "Select Output Directory"
        )
        if directory:
            self.output_dir_edit.setText(directory)
    
    def on_bundle_adjustment_available(self, bundle_dir):
        """Called when bundle adjustment is completed"""
        self.bundle_adjustment_dir = bundle_dir
        self.bundle_dir_edit.setText(bundle_dir)
        
        # Load project settings
        self.load_project_settings()
        
        self.status_label.setText("Ready - bundle adjustment results available")
        self.check_inputs()
        
        self.log_message.emit("Bundle adjustment results available for dense reconstruction")
    
    def load_project_settings(self):
        """Load settings from current project"""
        if self.main_window and hasattr(self.main_window, 'project_tab'):
            project_path = self.main_window.project_tab.get_current_project_path()
            if project_path:
                output_path = Path(project_path) / "dense_reconstruction"
                self.output_dir_edit.setText(str(output_path))
                
                # Try to get image directory from project
                image_dir = self.main_window.project_tab.get_image_directory()
                if image_dir:
                    self.image_dir_edit.setText(image_dir)
    
    def check_inputs(self):
        """Check if all required inputs are available"""
        bundle_dir = self.bundle_dir_edit.text().strip()
        image_dir = self.image_dir_edit.text().strip()
        
        if (bundle_dir and image_dir and 
            Path(bundle_dir).exists() and Path(image_dir).exists()):
            
            # Check for required files in bundle directory
            required_files = ["cameras.json", "points.json"]
            files_exist = all((Path(bundle_dir) / f).exists() for f in required_files)
            
            if files_exist:
                self.process_btn.setEnabled(True)
                self.status_label.setText("Ready to start dense reconstruction")
            else:
                self.process_btn.setEnabled(False)
                self.status_label.setText("Missing required files in bundle adjustment directory")
        else:
            self.process_btn.setEnabled(False)
            if not bundle_dir:
                self.status_label.setText("Please select bundle adjustment directory")
            elif not image_dir:
                self.status_label.setText("Please select image directory")
            else:
                self.status_label.setText("Please check input paths")
    
    def get_parameters(self):
        """Get current parameter settings"""
        return {
            'stereo_params': {
                'window_size': self.window_size_spin.value(),
                'min_disparity': self.min_disparity_spin.value(),
                'num_disparities': self.num_disparities_spin.value(),
                'uniqueness_ratio': self.uniqueness_ratio_spin.value(),
                'speckle_window_size': self.speckle_window_spin.value(),
                'speckle_range': self.speckle_range_spin.value(),
                'use_sgbm': self.use_sgbm_check.isChecked(),
                'use_wls_filter': self.use_wls_check.isChecked()
            },
            'filtering_params': {
                'enable_statistical_filter': self.enable_stat_filter_check.isChecked(),
                'statistical_neighbors': self.stat_neighbors_spin.value(),
                'statistical_std_ratio': self.stat_std_ratio_spin.value(),
                'enable_radius_filter': self.enable_radius_filter_check.isChecked(),
                'radius_search': self.radius_spin.value(),
                'radius_min_neighbors': self.min_neighbors_spin.value(),
                'enable_height_filter': self.enable_height_filter_check.isChecked(),
                'height_min': self.min_height_spin.value(),
                'height_max': self.max_height_spin.value()
            },
            'dem_params': {
                'grid_resolution': self.grid_resolution_spin.value(),
                'interpolation_method': self.interpolation_combo.currentText(),
                'fill_holes': self.fill_holes_check.isChecked(),
                'smooth_dem': self.smooth_dem_check.isChecked(),
                'smoothing_sigma': self.smoothing_sigma_spin.value(),
                'generate_ply': self.generate_ply_check.isChecked(),
                'generate_dem': self.generate_dem_check.isChecked(),
                'generate_orthomosaic': self.generate_ortho_check.isChecked()
            }
        }
    
    def start_processing(self):
        """Start dense reconstruction process"""
        # Validate inputs
        bundle_dir = self.bundle_dir_edit.text().strip()
        image_dir = self.image_dir_edit.text().strip()
        output_dir = self.output_dir_edit.text().strip()
        
        if not all([bundle_dir, image_dir, output_dir]):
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
        self.worker_thread = DenseReconstructionWorker(
            bundle_dir, image_dir, output_dir, params
        )
        
        # Connect signals
        self.worker_thread.progress_updated.connect(self.on_progress_updated)
        self.worker_thread.log_message.connect(self.log_message.emit)
        self.worker_thread.processing_completed.connect(self.on_processing_completed)
        self.worker_thread.processing_failed.connect(self.on_processing_failed)
        
        # Start processing
        self.worker_thread.start()
        self.log_message.emit("Started dense reconstruction...")
    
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
        self.log_message.emit("✅ Dense reconstruction completed successfully")
        
        # Update UI
        self.process_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.progress_bar.setVisible(False)
        self.view_results_btn.setEnabled(True)
        self.status_label.setText("Dense reconstruction completed")
        
        # Update project status
        if self.main_window and hasattr(self.main_window, 'project_tab'):
            self.main_window.project_tab.update_processing_status('dense_reconstructed', True)
        
        # Emit completion signal
        self.processing_completed.emit(output_dir)
    
    def on_processing_failed(self, error_message):
        """Handle processing failure"""
        self.log_message.emit(f"❌ Dense reconstruction failed: {error_message}")
        QMessageBox.critical(self, "Processing Failed", error_message)
        
        # Update UI
        self.process_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.progress_bar.setVisible(False)
        self.status_label.setText("Processing failed")
    
    def on_processing_stopped(self):
        """Handle processing stop"""
        self.log_message.emit("⏹️ Dense reconstruction stopped")
        
        # Update UI
        self.process_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.progress_bar.setVisible(False)
        self.status_label.setText("Processing stopped")
    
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
    
    def get_output_directory(self):
        """Get the output directory path"""
        return self.output_dir_edit.text().strip() if self.view_results_btn.isEnabled() else None
