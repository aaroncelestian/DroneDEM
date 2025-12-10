#!/usr/bin/env python3
"""
Streamlined Flight Analysis Tab - Simplified GUI interface with integrated streamlined mosaic stitcher
"""

import os
import sys
from pathlib import Path
from PySide6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QLabel, 
                               QPushButton, QLineEdit, QTextEdit, QGroupBox,
                               QProgressBar, QFileDialog, QMessageBox, QGridLayout,
                               QCheckBox, QSpinBox, QComboBox, QScrollArea)
from PySide6.QtCore import Signal, Qt, QThread
from PySide6.QtGui import QFont, QPixmap

# Import the streamlined stitcher and flight analyzer
sys.path.append(str(Path(__file__).parent.parent))
from flight_path_plotter import FlightPathAnalyzer
from streamlined_mosaic_stitcher import StreamlinedMosaicStitcher

class StreamlinedMosaicWorker(QThread):
    """Worker thread for streamlined mosaic generation"""
    
    progress_updated = Signal(int, str)
    log_message = Signal(str)
    mosaic_completed = Signal(str)  # Output mosaic path
    mosaic_failed = Signal(str)     # Error message
    
    def __init__(self, metadata_csv, image_directory, output_path, max_images=None):
        super().__init__()
        self.metadata_csv = metadata_csv
        self.image_directory = image_directory
        self.output_path = output_path
        self.max_images = max_images
        self.should_stop = False
    
    def run(self):
        """Run streamlined mosaic generation in background thread"""
        try:
            self.log_message.emit("Initializing streamlined mosaic stitcher...")
            self.progress_updated.emit(5, "Setting up stitcher...")
            
            # Create streamlined stitcher
            stitcher = StreamlinedMosaicStitcher(
                metadata_csv=self.metadata_csv,
                image_directory=self.image_directory,
                max_images=self.max_images
            )
            
            if self.should_stop:
                return
            
            self.progress_updated.emit(20, "Running 4-step pipeline...")
            
            # Run the complete pipeline
            mosaic = stitcher.run_complete_pipeline(self.output_path)
            
            if self.should_stop:
                return
            
            # Generate report
            report = stitcher.generate_report()
            
            self.progress_updated.emit(100, "Streamlined mosaic completed")
            self.log_message.emit("✅ Streamlined mosaic generated successfully")
            
            # Log report details
            self.log_message.emit(f"📊 Processed {report['total_images']} images")
            self.log_message.emit(f"🔄 Oriented {report['oriented_images']} images to north")
            self.log_message.emit(f"📍 Positioned {report['positioned_images']} images along flight path")
            self.log_message.emit(f"🔗 Found {report['feature_matches']} image pairs with matches")
            self.log_message.emit(f"✈️ Detected {report['flight_segments']} flight segments")
            if report['isolated_images'] > 0:
                self.log_message.emit(f"⚠️ {report['isolated_images']} isolated images (GPS positioning only)")
            
            self.mosaic_completed.emit(self.output_path)
            
        except Exception as e:
            self.mosaic_failed.emit(f"Streamlined mosaic generation failed: {str(e)}")
    
    def stop(self):
        """Stop the mosaic generation"""
        self.should_stop = True

class FlightAnalysisWorker(QThread):
    """Worker thread for flight analysis"""
    
    progress_updated = Signal(int, str)
    log_message = Signal(str)
    analysis_completed = Signal(str)  # Output directory
    analysis_failed = Signal(str)     # Error message
    
    def __init__(self, metadata_csv, output_dir, flight_gap_threshold=30):
        super().__init__()
        self.metadata_csv = metadata_csv
        self.output_dir = output_dir
        self.flight_gap_threshold = flight_gap_threshold
        self.should_stop = False
    
    def run(self):
        """Run flight analysis in background thread"""
        try:
            self.log_message.emit("Initializing flight path analyzer...")
            self.progress_updated.emit(10, "Loading GPS data...")
            
            # Create analyzer
            analyzer = FlightPathAnalyzer(
                metadata_csv=self.metadata_csv,
                flight_gap_threshold=self.flight_gap_threshold
            )
            
            # Load and process data
            self.progress_updated.emit(30, "Processing GPS coordinates...")
            analyzer.load_and_clean_data()
            
            if self.should_stop:
                return
            
            self.progress_updated.emit(60, "Identifying individual flights...")
            flights = analyzer.identify_flights()
            
            if self.should_stop:
                return
            
            self.progress_updated.emit(80, "Creating visualizations...")
            analyzer.create_comprehensive_plots(output_dir=self.output_dir, create_mosaic=False)
            
            if self.should_stop:
                return
            
            self.progress_updated.emit(100, "Flight analysis completed")
            self.log_message.emit("✅ Flight analysis completed successfully")
            
            self.analysis_completed.emit(self.output_dir)
            
        except Exception as e:
            self.analysis_failed.emit(f"Flight analysis failed: {str(e)}")
    
    def stop(self):
        """Stop the analysis"""
        self.should_stop = True

class StreamlinedFlightAnalysisTab(QWidget):
    """Streamlined flight analysis interface with integrated mosaic stitcher"""
    
    processing_completed = Signal(str)  # Emitted when processing completes
    log_message = Signal(str)           # Emitted for logging
    progress_updated = Signal(int, str) # Emitted for progress updates
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.main_window = parent
        self.analysis_worker = None
        self.mosaic_worker = None
        self.metadata_csv_path = None
        self.image_directory_path = None
        
        self.init_ui()
    
    def init_ui(self):
        """Initialize the streamlined user interface"""
        layout = QVBoxLayout(self)
        
        # Header
        header_label = QLabel("Flight Analysis & Mosaic Generation")
        header_label.setFont(QFont("Arial", 16, QFont.Bold))
        layout.addWidget(header_label)
        
        # Description
        desc_label = QLabel("Streamlined workflow: Analyze flight paths and generate mosaics using the 4-step approach.")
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
        
        # Image directory
        input_layout.addWidget(QLabel("Image Directory:"), 1, 0)
        self.image_dir_edit = QLineEdit()
        self.image_dir_edit.setPlaceholderText("Directory containing drone images...")
        input_layout.addWidget(self.image_dir_edit, 1, 1)
        
        browse_img_btn = QPushButton("Browse...")
        browse_img_btn.clicked.connect(self.browse_image_directory)
        input_layout.addWidget(browse_img_btn, 1, 2)
        
        # Output directory
        input_layout.addWidget(QLabel("Output Directory:"), 2, 0)
        self.output_dir_edit = QLineEdit()
        self.output_dir_edit.setText("flight_analysis")
        input_layout.addWidget(self.output_dir_edit, 2, 1)
        
        browse_out_btn = QPushButton("Browse...")
        browse_out_btn.clicked.connect(self.browse_output_directory)
        input_layout.addWidget(browse_out_btn, 2, 2)
        
        layout.addWidget(input_group)
        
        # Processing settings group
        settings_group = QGroupBox("Processing Settings")
        settings_layout = QGridLayout(settings_group)
        
        # Flight gap threshold
        settings_layout.addWidget(QLabel("Flight Gap Threshold (seconds):"), 0, 0)
        self.flight_gap_spin = QSpinBox()
        self.flight_gap_spin.setRange(10, 300)
        self.flight_gap_spin.setValue(30)
        self.flight_gap_spin.setToolTip("Time gap to separate individual flights")
        settings_layout.addWidget(self.flight_gap_spin, 0, 1)
        
        # Max images for mosaic
        settings_layout.addWidget(QLabel("Max Images for Mosaic:"), 1, 0)
        self.max_images_spin = QSpinBox()
        self.max_images_spin.setRange(0, 1000)
        self.max_images_spin.setValue(0)
        self.max_images_spin.setSpecialValueText("All images")
        self.max_images_spin.setToolTip("Maximum number of images to process (0 = all)")
        settings_layout.addWidget(self.max_images_spin, 1, 1)
        
        layout.addWidget(settings_group)
        
        # Processing controls
        controls_group = QGroupBox("Processing Controls")
        controls_layout = QHBoxLayout(controls_group)
        
        self.analyze_btn = QPushButton("✈️ Analyze Flight Path")
        self.analyze_btn.setMinimumHeight(40)
        self.analyze_btn.clicked.connect(self.start_analysis)
        self.analyze_btn.setEnabled(False)
        controls_layout.addWidget(self.analyze_btn)
        
        self.generate_mosaic_btn = QPushButton("🗺️ Generate Streamlined Mosaic")
        self.generate_mosaic_btn.setMinimumHeight(40)
        self.generate_mosaic_btn.clicked.connect(self.start_mosaic_generation)
        self.generate_mosaic_btn.setEnabled(False)
        controls_layout.addWidget(self.generate_mosaic_btn)
        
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
        
        layout.addWidget(controls_group)
        
        # Progress bar
        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        layout.addWidget(self.progress_bar)
        
        # Status display
        self.status_label = QLabel("Ready - waiting for metadata and images")
        self.status_label.setStyleSheet("QLabel { color: #666; font-style: italic; }")
        layout.addWidget(self.status_label)
        
        # Results preview area
        preview_group = QGroupBox("Processing Results")
        preview_layout = QVBoxLayout(preview_group)
        
        # Create scroll area for results
        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setMinimumHeight(200)
        
        self.preview_widget = QWidget()
        self.preview_layout = QVBoxLayout(self.preview_widget)
        self.preview_layout.addWidget(QLabel("Processing results will appear here"))
        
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
            self.metadata_csv_path = file_path
            self.check_inputs()
    
    def browse_image_directory(self):
        """Browse for image directory"""
        # Get starting directory from project if available
        start_dir = str(Path.home())
        if self.main_window and hasattr(self.main_window, 'project_tab'):
            project_image_dir = self.main_window.project_tab.get_image_directory()
            if project_image_dir and Path(project_image_dir).exists():
                start_dir = str(project_image_dir)
        
        directory = QFileDialog.getExistingDirectory(
            self, "Select Image Directory", start_dir
        )
        if directory:
            self.image_dir_edit.setText(directory)
            self.image_directory_path = directory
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
                
                # Get image directory from project configuration
                image_directory = self.main_window.project_tab.get_image_directory()
                if image_directory:
                    self.image_dir_edit.setText(str(image_directory))
                    self.image_directory_path = str(image_directory)
                
                self.check_inputs()
    
    def check_inputs(self):
        """Check if all required inputs are available"""
        metadata_csv = self.metadata_csv_edit.text().strip()
        image_directory = self.image_dir_edit.text().strip()
        
        # Update paths if not set but text fields have content
        if metadata_csv and not self.metadata_csv_path:
            self.metadata_csv_path = metadata_csv
            
        if image_directory and not self.image_directory_path:
            self.image_directory_path = image_directory
        
        # Enable buttons based on data availability
        has_metadata = self.metadata_csv_path and Path(self.metadata_csv_path).exists()
        has_images = self.image_directory_path and Path(self.image_directory_path).exists()
        
        self.analyze_btn.setEnabled(has_metadata)
        self.generate_mosaic_btn.setEnabled(has_metadata and has_images)
        
        if not has_metadata:
            self.status_label.setText("Please select metadata CSV file")
        elif not has_images:
            self.status_label.setText("Please select image directory for mosaic generation")
        else:
            self.status_label.setText("Ready to process")
    
    def start_analysis(self):
        """Start flight analysis process"""
        # Validate inputs
        metadata_csv = self.metadata_csv_edit.text().strip()
        output_dir = self.output_dir_edit.text().strip()
        
        if not metadata_csv or not Path(metadata_csv).exists():
            QMessageBox.warning(self, "Input Error", "Please select a valid metadata CSV file")
            return
        
        # Create output directory
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        
        # Update UI
        self.analyze_btn.setEnabled(False)
        self.generate_mosaic_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(0)
        
        # Start worker thread
        self.analysis_worker = FlightAnalysisWorker(
            metadata_csv, output_dir, self.flight_gap_spin.value()
        )
        
        # Connect signals
        self.analysis_worker.progress_updated.connect(self.on_progress_updated)
        self.analysis_worker.log_message.connect(self.log_message.emit)
        self.analysis_worker.analysis_completed.connect(self.on_analysis_completed)
        self.analysis_worker.analysis_failed.connect(self.on_analysis_failed)
        
        # Start processing
        self.analysis_worker.start()
        self.log_message.emit("Started flight path analysis...")
    
    def start_mosaic_generation(self):
        """Start streamlined mosaic generation"""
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
        
        # Create output directory and mosaic path
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        output_path = Path(output_dir) / "streamlined_mosaic.jpg"
        
        # Get max images setting
        max_images = self.max_images_spin.value() if self.max_images_spin.value() > 0 else None
        
        # Update UI
        self.analyze_btn.setEnabled(False)
        self.generate_mosaic_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(0)
        
        # Start worker thread
        self.mosaic_worker = StreamlinedMosaicWorker(
            metadata_csv, image_directory, str(output_path), max_images
        )
        
        # Connect signals
        self.mosaic_worker.progress_updated.connect(self.on_progress_updated)
        self.mosaic_worker.log_message.connect(self.log_message.emit)
        self.mosaic_worker.mosaic_completed.connect(self.on_mosaic_completed)
        self.mosaic_worker.mosaic_failed.connect(self.on_mosaic_failed)
        
        # Start processing
        self.mosaic_worker.start()
        self.log_message.emit("Started streamlined mosaic generation...")
    
    def stop_processing(self):
        """Stop current processing"""
        if self.analysis_worker and self.analysis_worker.isRunning():
            self.analysis_worker.stop()
            self.analysis_worker.wait()
        
        if self.mosaic_worker and self.mosaic_worker.isRunning():
            self.mosaic_worker.stop()
            self.mosaic_worker.wait()
        
        self.reset_ui()
        self.log_message.emit("Processing stopped by user")
    
    def reset_ui(self):
        """Reset UI to ready state"""
        self.stop_btn.setEnabled(False)
        self.progress_bar.setVisible(False)
        self.check_inputs()  # Re-enable appropriate buttons
    
    def on_progress_updated(self, value, message):
        """Handle progress updates"""
        self.progress_bar.setValue(value)
        self.progress_updated.emit(value, message)
    
    def on_analysis_completed(self, output_dir):
        """Handle successful analysis completion"""
        self.log_message.emit("✅ Flight analysis completed successfully")
        self.reset_ui()
        self.view_results_btn.setEnabled(True)
        self.status_label.setText("Flight analysis completed")
        
        # Show results in preview area
        self.show_analysis_results(output_dir)
    
    def on_analysis_failed(self, error_message):
        """Handle analysis failure"""
        self.log_message.emit(f"❌ Flight analysis failed: {error_message}")
        self.reset_ui()
        QMessageBox.critical(self, "Analysis Error", f"Flight analysis failed:\n{error_message}")
    
    def on_mosaic_completed(self, output_path):
        """Handle successful mosaic completion"""
        self.log_message.emit("✅ Streamlined mosaic completed successfully")
        self.reset_ui()
        self.view_results_btn.setEnabled(True)
        self.status_label.setText("Mosaic generation completed")
        
        # Show mosaic in preview area
        self.show_mosaic_result(output_path)
    
    def on_mosaic_failed(self, error_message):
        """Handle mosaic failure"""
        self.log_message.emit(f"❌ Mosaic generation failed: {error_message}")
        self.reset_ui()
        QMessageBox.critical(self, "Mosaic Error", f"Mosaic generation failed:\n{error_message}")
    
    def show_analysis_results(self, output_dir):
        """Show analysis results in preview area"""
        # Clear previous results
        for i in reversed(range(self.preview_layout.count())):
            self.preview_layout.itemAt(i).widget().setParent(None)
        
        # Add results info
        results_label = QLabel(f"Flight analysis results saved to: {output_dir}")
        results_label.setWordWrap(True)
        self.preview_layout.addWidget(results_label)
        
        # Look for generated images and show them
        output_path = Path(output_dir)
        image_files = list(output_path.glob("*.png")) + list(output_path.glob("*.jpg"))
        
        for img_file in image_files[:3]:  # Show first 3 images
            try:
                pixmap = QPixmap(str(img_file))
                if not pixmap.isNull():
                    # Scale image to fit preview
                    scaled_pixmap = pixmap.scaled(400, 300, Qt.KeepAspectRatio, Qt.SmoothTransformation)
                    img_label = QLabel()
                    img_label.setPixmap(scaled_pixmap)
                    img_label.setAlignment(Qt.AlignCenter)
                    self.preview_layout.addWidget(img_label)
            except Exception as e:
                self.log_message.emit(f"Could not load preview image {img_file}: {e}")
    
    def show_mosaic_result(self, output_path):
        """Show mosaic result in preview area"""
        # Clear previous results
        for i in reversed(range(self.preview_layout.count())):
            self.preview_layout.itemAt(i).widget().setParent(None)
        
        # Add results info
        results_label = QLabel(f"Streamlined mosaic saved to: {output_path}")
        results_label.setWordWrap(True)
        self.preview_layout.addWidget(results_label)
        
        # Show mosaic preview
        try:
            pixmap = QPixmap(output_path)
            if not pixmap.isNull():
                # Scale image to fit preview
                scaled_pixmap = pixmap.scaled(600, 400, Qt.KeepAspectRatio, Qt.SmoothTransformation)
                img_label = QLabel()
                img_label.setPixmap(scaled_pixmap)
                img_label.setAlignment(Qt.AlignCenter)
                self.preview_layout.addWidget(img_label)
        except Exception as e:
            self.log_message.emit(f"Could not load mosaic preview: {e}")
    
    def view_results(self):
        """Open results directory in file manager"""
        output_dir = self.output_dir_edit.text().strip()
        if output_dir and Path(output_dir).exists():
            if sys.platform == "darwin":  # macOS
                os.system(f'open "{output_dir}"')
            elif sys.platform == "win32":  # Windows
                os.system(f'explorer "{output_dir}"')
            else:  # Linux
                os.system(f'xdg-open "{output_dir}"')
        else:
            QMessageBox.information(self, "No Results", "No results directory found")
