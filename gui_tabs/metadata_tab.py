#!/usr/bin/env python3
"""
Metadata Extraction Tab - GUI interface for DNG metadata extraction
"""

import os
import sys
from pathlib import Path
from PySide6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QLabel, 
                               QPushButton, QLineEdit, QTextEdit, QGroupBox,
                               QProgressBar, QTableWidget, QTableWidgetItem,
                               QFileDialog, QMessageBox, QGridLayout, QFrame,
                               QCheckBox, QSpinBox, QDoubleSpinBox, QComboBox)
from PySide6.QtCore import Signal, Qt, QThread, QTimer
from PySide6.QtGui import QFont
import pandas as pd

# Import the metadata extractor
sys.path.append(str(Path(__file__).parent.parent))
from dng_metadata_extractor import DroneMetadataExtractor

class MetadataExtractionWorker(QThread):
    """Worker thread for metadata extraction"""
    
    progress_updated = Signal(int, str)
    log_message = Signal(str)
    extraction_completed = Signal(str)  # CSV file path
    extraction_failed = Signal(str)     # Error message
    
    def __init__(self, image_directory, output_csv, sensor_width=9.7, sensor_height=7.3):
        super().__init__()
        self.image_directory = image_directory
        self.output_csv = output_csv
        self.sensor_width = sensor_width
        self.sensor_height = sensor_height
        self.should_stop = False
    
    def run(self):
        """Run metadata extraction in background thread"""
        try:
            self.log_message.emit("Starting metadata extraction...")
            self.progress_updated.emit(10, "Initializing metadata extractor...")
            
            # Create extractor with sensor parameters and parallel processing
            max_workers = min(8, os.cpu_count() or 4)  # Use up to 8 workers
            extractor = DroneMetadataExtractor(
                self.image_directory, 
                self.output_csv,
                max_workers=max_workers
            )
            
            # Apply sensor parameters
            extractor.sensor_width_mm = self.sensor_width
            extractor.sensor_height_mm = self.sensor_height
            extractor.auto_detect_camera = False
            
            self.log_message.emit(f"Using {max_workers} parallel workers for faster processing")
            self.progress_updated.emit(10, "Starting parallel metadata extraction...")
            
            # Define progress callback
            def progress_callback(completed, total, filename):
                if self.should_stop:
                    return
                progress = 10 + int((completed / total) * 80)
                self.progress_updated.emit(progress, f"Processed {completed}/{total}: {filename}")
            
            # Process all images in parallel
            df = extractor.process_all_images(progress_callback=progress_callback)
            
            if self.should_stop:
                return
            
            self.progress_updated.emit(100, "Metadata extraction completed")
            self.log_message.emit("✅ Metadata extraction completed successfully")
            
            # Print summary
            extractor.print_summary(df)
            
            self.extraction_completed.emit(self.output_csv)
            
        except Exception as e:
            self.extraction_failed.emit(f"Extraction failed: {str(e)}")
    
    def stop(self):
        """Stop the extraction process"""
        self.should_stop = True

class MetadataExtractionTab(QWidget):
    """Metadata extraction interface"""
    
    processing_completed = Signal(str)  # Emitted when processing completes
    log_message = Signal(str)           # Emitted for logging
    progress_updated = Signal(int, str) # Emitted for progress updates
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.main_window = parent
        self.worker_thread = None
        self.metadata_df = None
        
        self.init_ui()
    
    def init_ui(self):
        """Initialize the user interface"""
        layout = QVBoxLayout(self)
        
        # Header
        header_label = QLabel("Photos")
        header_label.setFont(QFont("Arial", 16, QFont.Bold))
        layout.addWidget(header_label)
        
        # Description
        desc_label = QLabel("Extract GPS, height and camera data from drone photos. "
                            "JPG, DNG and other RAW files are accepted, in any folder layout. "
                            "The Build tab uses this table to place every photo.")
        desc_label.setWordWrap(True)
        layout.addWidget(desc_label)
        
        # Input settings group
        input_group = QGroupBox("Input Settings")
        input_layout = QGridLayout(input_group)
        
        # Image directory
        input_layout.addWidget(QLabel("Image Directory:"), 0, 0)
        self.image_dir_edit = QLineEdit()
        self.image_dir_edit.setPlaceholderText("Select directory containing drone photos...")
        input_layout.addWidget(self.image_dir_edit, 0, 1)
        
        browse_btn = QPushButton("Browse...")
        browse_btn.clicked.connect(self.browse_image_directory)
        input_layout.addWidget(browse_btn, 0, 2)
        
        # Output CSV
        input_layout.addWidget(QLabel("Output CSV:"), 1, 0)
        self.output_csv_edit = QLineEdit()
        self.output_csv_edit.setText("image_metadata.csv")
        input_layout.addWidget(self.output_csv_edit, 1, 1)
        
        browse_csv_btn = QPushButton("Browse...")
        browse_csv_btn.clicked.connect(self.browse_output_csv)
        input_layout.addWidget(browse_csv_btn, 1, 2)
        
        layout.addWidget(input_group)
        
        camera_group = QGroupBox("Camera")
        camera_layout = QGridLayout(camera_group)
        self.camera_label = QLabel("Camera: choose a photo folder to detect it.")
        self.camera_label.setWordWrap(True)
        camera_layout.addWidget(self.camera_label, 0, 0, 1, 4)
        camera_layout.addWidget(QLabel("Sensor Width (mm):"), 1, 0)
        self.sensor_width_spin = QDoubleSpinBox()
        self.sensor_width_spin.setRange(1.0, 50.0)
        self.sensor_width_spin.setValue(9.7)
        self.sensor_width_spin.setDecimals(2)
        camera_layout.addWidget(self.sensor_width_spin, 1, 1)
        camera_layout.addWidget(QLabel("Sensor Height (mm):"), 1, 2)
        self.sensor_height_spin = QDoubleSpinBox()
        self.sensor_height_spin.setRange(1.0, 50.0)
        self.sensor_height_spin.setValue(7.3)
        self.sensor_height_spin.setDecimals(2)
        camera_layout.addWidget(self.sensor_height_spin, 1, 3)
        detect_btn = QPushButton("Detect from photos")
        detect_btn.clicked.connect(self.detect_camera)
        camera_layout.addWidget(detect_btn, 2, 0, 1, 2)
        layout.addWidget(camera_group)
        
        # Processing controls
        controls_layout = QHBoxLayout()
        
        self.extract_btn = QPushButton("🚀 Extract Metadata")
        self.extract_btn.setMinimumHeight(40)
        self.extract_btn.clicked.connect(self.start_extraction)
        controls_layout.addWidget(self.extract_btn)
        
        self.stop_btn = QPushButton("⏹️ Stop")
        self.stop_btn.setMinimumHeight(40)
        self.stop_btn.clicked.connect(self.stop_extraction)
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
        
        # Results preview
        results_group = QGroupBox("Results Preview")
        results_layout = QVBoxLayout(results_group)
        
        self.results_table = QTableWidget()
        self.results_table.setMaximumHeight(200)
        results_layout.addWidget(self.results_table)
        
        layout.addWidget(results_group)
        
        # Load project settings if available
        self.load_project_settings()
    
    def apply_detected_camera(self, detected):
        if not detected:
            self.camera_label.setText("Camera: not found in these photos. Enter the sensor size.")
            return
        if detected.get("sensor_width_mm"):
            self.sensor_width_spin.setValue(float(detected["sensor_width_mm"]))
        if detected.get("sensor_height_mm"):
            self.sensor_height_spin.setValue(float(detected["sensor_height_mm"]))
        focal = detected.get("focal_length_mm")
        extra = f", {focal:.2f} mm" if focal else ""
        self.camera_label.setText(f"Camera: {detected['name']}{extra}")
        self.log_message.emit(self.camera_label.text())

    def detect_camera(self):
        folder = self.image_dir_edit.text().strip()
        if not folder or not Path(folder).exists():
            return
        from camera_detect import detect_from_folder
        try:
            self.apply_detected_camera(detect_from_folder(folder))
        except Exception as error:
            self.camera_label.setText(f"Camera: detection failed ({error})")
    
    def browse_image_directory(self):
        """Browse for image directory"""
        # First try to use project image directory
        if self.main_window and hasattr(self.main_window, 'project_tab'):
            project_image_dir = self.main_window.project_tab.get_image_directory()
            if project_image_dir and Path(project_image_dir).exists():
                self.image_dir_edit.setText(project_image_dir)
                from photo_files import find_photos
                photos = find_photos(project_image_dir)
                self.log_message.emit(f"Using project image directory with {len(photos)} photos")
                self.detect_camera()
                return
        
        # Fallback to browse dialog
        directory = QFileDialog.getExistingDirectory(
            self, "Select Image Directory"
        )
        if directory:
            self.image_dir_edit.setText(directory)
            
            # Count DNG files
            from photo_files import find_photos
            photos = find_photos(directory)
            self.log_message.emit(f"Selected directory with {len(photos)} photos")
            self.detect_camera()
    
    def browse_output_csv(self):
        """Browse for output CSV file"""
        file_path, _ = QFileDialog.getSaveFileName(
            self, "Save Metadata CSV", self.output_csv_edit.text(),
            "CSV Files (*.csv)"
        )
        if file_path:
            self.output_csv_edit.setText(file_path)
    
    def load_project_settings(self):
        """Load settings from current project"""
        if self.main_window and hasattr(self.main_window, 'project_tab'):
            project_config = self.main_window.project_tab.get_project_config()
            if project_config and 'image_directory' in project_config:
                self.image_dir_edit.setText(project_config['image_directory'])
                
                # Set output path relative to project
                project_path = self.main_window.project_tab.get_current_project_path()
                if project_path:
                    output_path = Path(project_path) / "metadata" / "image_metadata.csv"
                    self.output_csv_edit.setText(str(output_path))
                self.detect_camera()
    
    def start_extraction(self):
        """Start metadata extraction process"""
        # Validate inputs
        image_dir = self.image_dir_edit.text().strip()
        output_csv = self.output_csv_edit.text().strip()
        
        if not image_dir:
            QMessageBox.warning(self, "Input Error", "Please select an image directory")
            return
        
        if not Path(image_dir).exists():
            QMessageBox.warning(self, "Input Error", "Image directory does not exist")
            return
        
        if not output_csv:
            QMessageBox.warning(self, "Input Error", "Please specify output CSV file")
            return
        
        # Create output directory if needed
        Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
        
        # Update UI
        self.extract_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(0)
        
        # Start worker thread
        self.worker_thread = MetadataExtractionWorker(
            image_dir, output_csv,
            self.sensor_width_spin.value(),
            self.sensor_height_spin.value()
        )
        
        # Connect signals
        self.worker_thread.progress_updated.connect(self.on_progress_updated)
        self.worker_thread.log_message.connect(self.log_message.emit)
        self.worker_thread.extraction_completed.connect(self.on_extraction_completed)
        self.worker_thread.extraction_failed.connect(self.on_extraction_failed)
        
        # Start processing
        self.worker_thread.start()
        self.log_message.emit("Started metadata extraction...")
    
    def stop_extraction(self):
        """Stop the extraction process"""
        if self.worker_thread and self.worker_thread.isRunning():
            self.worker_thread.stop()
            self.worker_thread.wait(3000)  # Wait up to 3 seconds
            
            if self.worker_thread.isRunning():
                self.worker_thread.terminate()
            
            self.on_extraction_stopped()
    
    def on_progress_updated(self, value, message):
        """Handle progress updates"""
        self.progress_bar.setValue(value)
        self.progress_updated.emit(value, message)
    
    def on_extraction_completed(self, csv_path):
        """Handle successful extraction completion"""
        self.log_message.emit("✅ Metadata extraction completed successfully")
        
        # Load and preview results
        self.load_results(csv_path)
        
        # Update UI
        self.extract_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.progress_bar.setVisible(False)
        self.view_results_btn.setEnabled(True)
        
        # Update project status
        if self.main_window and hasattr(self.main_window, 'project_tab'):
            self.main_window.project_tab.update_processing_status('metadata_extracted', True)
        
        # Emit completion signal
        self.processing_completed.emit(csv_path)
    
    def on_extraction_failed(self, error_message):
        """Handle extraction failure"""
        self.log_message.emit(f"❌ Metadata extraction failed: {error_message}")
        QMessageBox.critical(self, "Extraction Failed", error_message)
        
        # Update UI
        self.extract_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.progress_bar.setVisible(False)
    
    def on_extraction_stopped(self):
        """Handle extraction stop"""
        self.log_message.emit("⏹️ Metadata extraction stopped")
        
        # Update UI
        self.extract_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.progress_bar.setVisible(False)
    
    def load_results(self, csv_path):
        """Load and display results in preview table"""
        try:
            import pandas as pd
            self.metadata_df = pd.read_csv(csv_path)
            
            # Setup table
            self.results_table.setRowCount(min(10, len(self.metadata_df)))  # Show first 10 rows
            self.results_table.setColumnCount(len(self.metadata_df.columns))
            self.results_table.setHorizontalHeaderLabels(self.metadata_df.columns.tolist())
            
            # Populate table
            for row in range(min(10, len(self.metadata_df))):
                for col in range(len(self.metadata_df.columns)):
                    value = self.metadata_df.iloc[row, col]
                    item = QTableWidgetItem(str(value) if pd.notna(value) else "")
                    self.results_table.setItem(row, col, item)
            
            # Resize columns
            self.results_table.resizeColumnsToContents()
            
            self.log_message.emit(f"Loaded {len(self.metadata_df)} metadata records")
            
        except Exception as e:
            self.log_message.emit(f"Error loading results: {str(e)}")
    
    def view_results(self):
        """Open detailed results viewer"""
        if self.metadata_df is not None:
            from gui_dialogs.metadata_viewer_dialog import MetadataViewerDialog
            dialog = MetadataViewerDialog(self.metadata_df, self)
            dialog.exec()
        else:
            QMessageBox.information(self, "No Results", "No metadata results to display")
    
    def get_metadata_csv_path(self):
        """Get the path to the generated metadata CSV"""
        return self.output_csv_edit.text().strip() if self.view_results_btn.isEnabled() else None
