#!/usr/bin/env python3
"""
Bundle Adjustment Tab - GUI interface for bundle adjustment optimization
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

# Import the bundle adjustment pipeline
sys.path.append(str(Path(__file__).parent.parent))
from bundle_adjustment_pipeline import BundleAdjustmentPipeline

class BundleAdjustmentWorker(QThread):
    """Worker thread for bundle adjustment"""
    
    progress_updated = Signal(int, str)
    log_message = Signal(str)
    processing_completed = Signal(str)  # Output directory
    processing_failed = Signal(str)     # Error message
    
    def __init__(self, feature_matching_dir, metadata_csv, output_dir, params):
        super().__init__()
        self.feature_matching_dir = feature_matching_dir
        self.metadata_csv = metadata_csv
        self.output_dir = output_dir
        self.params = params
        self.should_stop = False
        self.pipeline = None
    
    def run(self):
        """Run bundle adjustment in background thread"""
        try:
            self.log_message.emit("Initializing bundle adjustment pipeline...")
            self.progress_updated.emit(5, "Setting up pipeline...")
            
            # Create pipeline
            self.pipeline = BundleAdjustmentPipeline(
                feature_matching_dir=self.feature_matching_dir,
                metadata_csv=self.metadata_csv,
                output_dir=self.output_dir
            )
            
            # Apply parameters
            self.pipeline.ba_params.update(self.params['ba_params'])
            self.pipeline.quality_params.update(self.params['quality_params'])
            
            self.progress_updated.emit(10, "Loading input data...")
            
            # Run the complete pipeline
            stats = self.pipeline.run_complete_pipeline()
            
            if self.should_stop:
                self.log_message.emit("Processing cancelled by user")
                return
            
            self.progress_updated.emit(100, "Bundle adjustment completed")
            self.log_message.emit("✅ Bundle adjustment completed successfully")
            
            # Log statistics
            self.log_message.emit(f"Final cameras: {stats['final_cameras']}")
            self.log_message.emit(f"Final 3D points: {stats['final_points']}")
            self.log_message.emit(f"Final reprojection error: {stats['final_reprojection_error']:.3f} pixels")
            
            self.processing_completed.emit(self.output_dir)
            
        except Exception as e:
            self.processing_failed.emit(f"Bundle adjustment failed: {str(e)}")
    
    def stop(self):
        """Stop the processing"""
        self.should_stop = True

class BundleAdjustmentTab(QWidget):
    """Bundle adjustment interface"""
    
    processing_completed = Signal(str)  # Emitted when processing completes
    log_message = Signal(str)           # Emitted for logging
    progress_updated = Signal(int, str) # Emitted for progress updates
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.main_window = parent
        self.worker_thread = None
        self.feature_matching_dir = None
        
        self.init_ui()
    
    def init_ui(self):
        """Initialize the user interface"""
        layout = QVBoxLayout(self)
        
        # Header
        header_label = QLabel("Bundle Adjustment")
        header_label.setFont(QFont("Arial", 16, QFont.Bold))
        layout.addWidget(header_label)
        
        # Description
        desc_label = QLabel("Simultaneously optimize camera poses and 3D point positions using non-linear least squares. "
                           "This refines the initial camera estimates and improves reconstruction accuracy.")
        desc_label.setWordWrap(True)
        layout.addWidget(desc_label)
        
        # Create tab widget for parameters
        tab_widget = QTabWidget()
        
        # Input/Output tab
        io_tab = self.create_io_tab()
        tab_widget.addTab(io_tab, "Input/Output")
        
        # Optimization tab
        optimization_tab = self.create_optimization_tab()
        tab_widget.addTab(optimization_tab, "Optimization")
        
        # Quality tab
        quality_tab = self.create_quality_tab()
        tab_widget.addTab(quality_tab, "Quality")
        
        layout.addWidget(tab_widget)
        
        # Processing controls
        controls_layout = QHBoxLayout()
        
        self.process_btn = QPushButton("📐 Start Bundle Adjustment")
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
        self.status_label = QLabel("Ready - waiting for feature matching results")
        self.status_label.setStyleSheet("QLabel { color: #666; font-style: italic; }")
        layout.addWidget(self.status_label)
    
    def create_io_tab(self):
        """Create input/output settings tab"""
        widget = QWidget()
        layout = QVBoxLayout(widget)
        
        # Input group
        input_group = QGroupBox("Input Settings")
        input_layout = QGridLayout(input_group)
        
        # Feature matching directory
        input_layout.addWidget(QLabel("Feature Matching Dir:"), 0, 0)
        self.feature_dir_edit = QLineEdit()
        self.feature_dir_edit.setPlaceholderText("Directory containing feature matching results...")
        input_layout.addWidget(self.feature_dir_edit, 0, 1)
        
        browse_feature_btn = QPushButton("Browse...")
        browse_feature_btn.clicked.connect(self.browse_feature_directory)
        input_layout.addWidget(browse_feature_btn, 0, 2)
        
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
        self.output_dir_edit.setText("bundle_adjustment")
        output_layout.addWidget(self.output_dir_edit, 0, 1)
        
        browse_out_btn = QPushButton("Browse...")
        browse_out_btn.clicked.connect(self.browse_output_directory)
        output_layout.addWidget(browse_out_btn, 0, 2)
        
        layout.addWidget(output_group)
        
        layout.addStretch()
        return widget
    
    def create_optimization_tab(self):
        """Create optimization settings tab"""
        widget = QWidget()
        layout = QVBoxLayout(widget)
        
        # Optimization parameters
        opt_group = QGroupBox("Optimization Parameters")
        opt_layout = QGridLayout(opt_group)
        
        # Max iterations
        opt_layout.addWidget(QLabel("Max Iterations:"), 0, 0)
        self.max_iterations_spin = QSpinBox()
        self.max_iterations_spin.setRange(10, 500)
        self.max_iterations_spin.setValue(100)
        opt_layout.addWidget(self.max_iterations_spin, 0, 1)
        
        # Convergence threshold
        opt_layout.addWidget(QLabel("Convergence Threshold:"), 1, 0)
        self.convergence_threshold_spin = QDoubleSpinBox()
        self.convergence_threshold_spin.setRange(1e-8, 1e-3)
        self.convergence_threshold_spin.setValue(1e-6)
        self.convergence_threshold_spin.setDecimals(8)
        self.convergence_threshold_spin.setStepType(QDoubleSpinBox.AdaptiveDecimalStepType)
        opt_layout.addWidget(self.convergence_threshold_spin, 1, 1)
        
        # Robust kernel
        opt_layout.addWidget(QLabel("Robust Kernel:"), 2, 0)
        self.robust_kernel_combo = QComboBox()
        self.robust_kernel_combo.addItems(["None", "huber", "cauchy"])
        self.robust_kernel_combo.setCurrentText("huber")
        opt_layout.addWidget(self.robust_kernel_combo, 2, 1)
        
        # Robust threshold
        opt_layout.addWidget(QLabel("Robust Threshold:"), 3, 0)
        self.robust_threshold_spin = QDoubleSpinBox()
        self.robust_threshold_spin.setRange(0.5, 10.0)
        self.robust_threshold_spin.setValue(2.0)
        self.robust_threshold_spin.setDecimals(1)
        opt_layout.addWidget(self.robust_threshold_spin, 3, 1)
        
        layout.addWidget(opt_group)
        
        # Advanced options
        advanced_group = QGroupBox("Advanced Options")
        advanced_layout = QVBoxLayout(advanced_group)
        
        # Fix first camera
        self.fix_first_camera_check = QCheckBox("Fix First Camera as Origin")
        self.fix_first_camera_check.setChecked(True)
        self.fix_first_camera_check.setToolTip("Keep the first camera fixed to define coordinate system")
        advanced_layout.addWidget(self.fix_first_camera_check)
        
        # Optimize intrinsics
        self.optimize_intrinsics_check = QCheckBox("Optimize Camera Intrinsics")
        self.optimize_intrinsics_check.setChecked(False)
        self.optimize_intrinsics_check.setToolTip("Optimize focal length and principal point")
        advanced_layout.addWidget(self.optimize_intrinsics_check)
        
        # Verbose output
        self.verbose_check = QCheckBox("Verbose Output")
        self.verbose_check.setChecked(True)
        advanced_layout.addWidget(self.verbose_check)
        
        layout.addWidget(advanced_group)
        
        layout.addStretch()
        return widget
    
    def create_quality_tab(self):
        """Create quality settings tab"""
        widget = QWidget()
        layout = QVBoxLayout(widget)
        
        # Quality thresholds
        quality_group = QGroupBox("Quality Thresholds")
        quality_layout = QGridLayout(quality_group)
        
        # Min track length
        quality_layout.addWidget(QLabel("Min Track Length:"), 0, 0)
        self.min_track_length_spin = QSpinBox()
        self.min_track_length_spin.setRange(2, 10)
        self.min_track_length_spin.setValue(3)
        self.min_track_length_spin.setToolTip("Minimum observations per 3D point")
        quality_layout.addWidget(self.min_track_length_spin, 0, 1)
        
        # Max reprojection error
        quality_layout.addWidget(QLabel("Max Reprojection Error (px):"), 1, 0)
        self.max_reproj_error_spin = QDoubleSpinBox()
        self.max_reproj_error_spin.setRange(1.0, 50.0)
        self.max_reproj_error_spin.setValue(10.0)
        self.max_reproj_error_spin.setDecimals(1)
        quality_layout.addWidget(self.max_reproj_error_spin, 1, 1)
        
        # Min triangulation angle
        quality_layout.addWidget(QLabel("Min Triangulation Angle (°):"), 2, 0)
        self.min_triangulation_angle_spin = QDoubleSpinBox()
        self.min_triangulation_angle_spin.setRange(0.5, 10.0)
        self.min_triangulation_angle_spin.setValue(2.0)
        self.min_triangulation_angle_spin.setDecimals(1)
        quality_layout.addWidget(self.min_triangulation_angle_spin, 2, 1)
        
        # Max depth ratio
        quality_layout.addWidget(QLabel("Max Depth Ratio:"), 3, 0)
        self.max_depth_ratio_spin = QDoubleSpinBox()
        self.max_depth_ratio_spin.setRange(10.0, 1000.0)
        self.max_depth_ratio_spin.setValue(100.0)
        self.max_depth_ratio_spin.setDecimals(1)
        quality_layout.addWidget(self.max_depth_ratio_spin, 3, 1)
        
        layout.addWidget(quality_group)
        
        layout.addStretch()
        return widget
    
    def browse_feature_directory(self):
        """Browse for feature matching directory"""
        directory = QFileDialog.getExistingDirectory(
            self, "Select Feature Matching Directory"
        )
        if directory:
            self.feature_dir_edit.setText(directory)
            self.check_inputs()
    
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
    
    def on_features_available(self, feature_dir):
        """Called when feature matching is completed"""
        self.feature_matching_dir = feature_dir
        self.feature_dir_edit.setText(feature_dir)
        
        # Load project settings
        self.load_project_settings()
        
        self.status_label.setText("Ready - feature matching results available")
        self.check_inputs()
        
        self.log_message.emit("Feature matching results available for bundle adjustment")
    
    def load_project_settings(self):
        """Load settings from current project"""
        if self.main_window and hasattr(self.main_window, 'project_tab'):
            project_path = self.main_window.project_tab.get_current_project_path()
            if project_path:
                output_path = Path(project_path) / "bundle_adjustment"
                self.output_dir_edit.setText(str(output_path))
                
                # Check if results already exist
                if output_path.exists() and (output_path / "bundle_adjustment_stats.json").exists():
                    self.view_results_btn.setEnabled(True)
                    self.status_label.setText("Bundle adjustment results available")
                
                # Try to get metadata CSV from metadata tab
                if hasattr(self.main_window, 'metadata_tab'):
                    metadata_csv = self.main_window.metadata_tab.get_metadata_csv_path()
                    if metadata_csv:
                        self.metadata_csv_edit.setText(metadata_csv)
                    else:
                        # Try to find metadata CSV in project metadata folder
                        metadata_csv_path = Path(project_path) / "metadata" / "image_metadata.csv"
                        if metadata_csv_path.exists():
                            self.metadata_csv_edit.setText(str(metadata_csv_path))
    
    def check_inputs(self):
        """Check if all required inputs are available"""
        feature_dir = self.feature_dir_edit.text().strip()
        metadata_csv = self.metadata_csv_edit.text().strip()
        
        if (feature_dir and metadata_csv and 
            Path(feature_dir).exists() and Path(metadata_csv).exists()):
            
            # Check for required files in feature directory
            required_files = ["keypoints.json", "feature_matches.json"]
            files_exist = all((Path(feature_dir) / f).exists() for f in required_files)
            
            if files_exist:
                self.process_btn.setEnabled(True)
                self.status_label.setText("Ready to start bundle adjustment")
            else:
                self.process_btn.setEnabled(False)
                self.status_label.setText("Missing required files in feature directory")
        else:
            self.process_btn.setEnabled(False)
            if not feature_dir:
                self.status_label.setText("Please select feature matching directory")
            elif not metadata_csv:
                self.status_label.setText("Please select metadata CSV file")
            else:
                self.status_label.setText("Please check input paths")
    
    def get_parameters(self):
        """Get current parameter settings"""
        robust_kernel = self.robust_kernel_combo.currentText()
        if robust_kernel == "None":
            robust_kernel = None
        
        return {
            'ba_params': {
                'max_iterations': self.max_iterations_spin.value(),
                'convergence_threshold': self.convergence_threshold_spin.value(),
                'robust_kernel': robust_kernel,
                'robust_threshold': self.robust_threshold_spin.value(),
                'fix_first_camera': self.fix_first_camera_check.isChecked(),
                'optimize_intrinsics': self.optimize_intrinsics_check.isChecked(),
                'verbose': self.verbose_check.isChecked()
            },
            'quality_params': {
                'min_track_length': self.min_track_length_spin.value(),
                'max_reprojection_error': self.max_reproj_error_spin.value(),
                'min_triangulation_angle': self.min_triangulation_angle_spin.value(),
                'max_depth_ratio': self.max_depth_ratio_spin.value()
            }
        }
    
    def start_processing(self):
        """Start bundle adjustment process"""
        # Validate inputs
        feature_dir = self.feature_dir_edit.text().strip()
        metadata_csv = self.metadata_csv_edit.text().strip()
        output_dir = self.output_dir_edit.text().strip()
        
        if not all([feature_dir, metadata_csv, output_dir]):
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
        self.worker_thread = BundleAdjustmentWorker(
            feature_dir, metadata_csv, output_dir, params
        )
        
        # Connect signals
        self.worker_thread.progress_updated.connect(self.on_progress_updated)
        self.worker_thread.log_message.connect(self.log_message.emit)
        self.worker_thread.processing_completed.connect(self.on_processing_completed)
        self.worker_thread.processing_failed.connect(self.on_processing_failed)
        
        # Start processing
        self.worker_thread.start()
        self.log_message.emit("Started bundle adjustment optimization...")
    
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
        self.log_message.emit("✅ Bundle adjustment completed successfully")
        
        # Update UI
        self.process_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.progress_bar.setVisible(False)
        self.view_results_btn.setEnabled(True)
        self.status_label.setText("Bundle adjustment completed")
        
        # Update project status
        if self.main_window and hasattr(self.main_window, 'project_tab'):
            self.main_window.project_tab.update_processing_status('bundle_adjusted', True)
        
        # Emit completion signal
        self.processing_completed.emit(output_dir)
    
    def on_processing_failed(self, error_message):
        """Handle processing failure"""
        self.log_message.emit(f"❌ Bundle adjustment failed: {error_message}")
        QMessageBox.critical(self, "Processing Failed", error_message)
        
        # Update UI
        self.process_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.progress_bar.setVisible(False)
        self.status_label.setText("Processing failed")
    
    def on_processing_stopped(self):
        """Handle processing stop"""
        self.log_message.emit("⏹️ Bundle adjustment stopped")
        
        # Update UI
        self.process_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.progress_bar.setVisible(False)
        self.status_label.setText("Processing stopped")
    
    def view_results(self):
        """Open results viewer"""
        output_dir = self.output_dir_edit.text().strip()
        if output_dir and Path(output_dir).exists():
            from gui_dialogs.bundle_results_dialog import BundleResultsDialog
            dialog = BundleResultsDialog(output_dir, self)
            dialog.exec()
        else:
            QMessageBox.information(self, "No Results", "No results to display")
    
    def get_output_directory(self):
        """Get the output directory path"""
        return self.output_dir_edit.text().strip() if self.view_results_btn.isEnabled() else None
