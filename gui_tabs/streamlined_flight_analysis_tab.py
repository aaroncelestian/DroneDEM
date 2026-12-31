#!/usr/bin/env python3
"""
Flight analysis Tab - flight paths and survey pattern from the photo metadata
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

sys.path.append(str(Path(__file__).parent.parent))
from flight_path_plotter import FlightPathAnalyzer
from gui_support import match_fields, BUTTON_SPACING, button_row, make_primary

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
            self.log_message.emit("Flight analysis completed successfully")
            
            self.analysis_completed.emit(self.output_dir)
            
        except Exception as e:
            self.analysis_failed.emit(f"Flight analysis failed: {str(e)}")
    
    def stop(self):
        """Stop the analysis"""
        self.should_stop = True

class StreamlinedFlightAnalysisTab(QWidget):
    """Flight path analysis interface"""
    
    processing_completed = Signal(str)  # Emitted when processing completes
    log_message = Signal(str)           # Emitted for logging
    progress_updated = Signal(int, str) # Emitted for progress updates
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.main_window = parent
        self.analysis_worker = None
        self.metadata_csv_path = None
        
        self.init_ui()
    
    def init_ui(self):
        """Initialize the streamlined user interface"""
        layout = QVBoxLayout(self)
        
        # Header
        header_label = QLabel("Flight analysis")
        header_label.setFont(QFont("Arial", 16, QFont.Bold))
        layout.addWidget(header_label)
        
        # Description
        desc_label = QLabel("Plot flight paths and check the survey pattern. The Build tab makes the ortho.")
        desc_label.setWordWrap(True)
        layout.addWidget(desc_label)
        
        # Input settings group
        input_group = QGroupBox("Input settings")
        input_layout = QGridLayout(input_group)
        input_layout.setSpacing(BUTTON_SPACING)
        
        # Metadata CSV
        input_layout.addWidget(QLabel("Metadata CSV:"), 0, 0)
        self.metadata_csv_edit = QLineEdit()
        self.metadata_csv_edit.setPlaceholderText("CSV file from metadata extraction...")
        input_layout.addWidget(self.metadata_csv_edit, 0, 1)
        
        browse_csv_btn = QPushButton("Browse")
        browse_csv_btn.clicked.connect(self.browse_metadata_csv)
        input_layout.addWidget(browse_csv_btn, 0, 2)
        
        # Output directory
        input_layout.addWidget(QLabel("Output directory:"), 1, 0)
        self.output_dir_edit = QLineEdit()
        self.output_dir_edit.setText("flight_analysis")
        input_layout.addWidget(self.output_dir_edit, 1, 1)
        
        browse_out_btn = QPushButton("Browse")
        browse_out_btn.clicked.connect(self.browse_output_directory)
        input_layout.addWidget(browse_out_btn, 1, 2)
        
        layout.addWidget(input_group)
        match_fields(self.metadata_csv_edit, self.output_dir_edit, browse_csv_btn, browse_out_btn)
        
        # Processing settings group
        settings_group = QGroupBox("Processing settings")
        settings_layout = QGridLayout(settings_group)
        
        # Flight gap threshold
        settings_layout.addWidget(QLabel("Flight gap threshold (seconds):"), 0, 0)
        self.flight_gap_spin = QSpinBox()
        self.flight_gap_spin.setRange(10, 300)
        self.flight_gap_spin.setValue(30)
        self.flight_gap_spin.setToolTip("Time gap to separate individual flights")
        settings_layout.addWidget(self.flight_gap_spin, 0, 1)
        
        layout.addWidget(settings_group)
        
        # Processing controls
        self.analyze_btn = make_primary(QPushButton("Analyze flight path"))
        self.analyze_btn.clicked.connect(self.start_analysis)
        self.analyze_btn.setEnabled(False)

        self.stop_btn = QPushButton("Stop")
        self.stop_btn.clicked.connect(self.stop_processing)
        self.stop_btn.setEnabled(False)

        self.view_results_btn = QPushButton("View results")
        self.view_results_btn.clicked.connect(self.view_results)
        self.view_results_btn.setEnabled(False)

        layout.addLayout(button_row(self.analyze_btn, self.stop_btn, self.view_results_btn))
        
        # Progress bar
        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        layout.addWidget(self.progress_bar)
        
        # Status display
        self.status_label = QLabel("Ready - waiting for metadata")
        self.status_label.setStyleSheet("QLabel { color: #666; font-style: italic; }")
        layout.addWidget(self.status_label)
        
        # Results preview area
        preview_group = QGroupBox("Processing results")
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

        self.metadata_csv_edit.textChanged.connect(self.check_inputs)
    
    def browse_metadata_csv(self):
        """Browse for metadata CSV file"""
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Select metadata CSV", "",
            "CSV files (*.csv)"
        )
        if file_path:
            self.metadata_csv_edit.setText(file_path)
            self.metadata_csv_path = file_path
            self.check_inputs()
    
    def browse_output_directory(self):
        """Browse for output directory"""
        directory = QFileDialog.getExistingDirectory(
            self, "Select Output directory"
        )
        if directory:
            self.output_dir_edit.setText(directory)
    
    def on_metadata_available(self, csv_path):
        """Called when metadata extraction is completed"""
        self.metadata_csv_path = csv_path
        self.metadata_csv_edit.setText(csv_path)
        
        # Load project settings
        self.load_project_settings()
        
        self.check_inputs()
        
        self.log_message.emit("Metadata available for flight analysis")
    
    def load_project_settings(self):
        """Load settings from current project"""
        if self.main_window and hasattr(self.main_window, 'project_tab'):
            project_path = self.main_window.project_tab.get_current_project_path()
            if project_path:
                output_path = Path(project_path) / "flight_analysis"
                self.output_dir_edit.setText(str(output_path))
                csv_path = Path(project_path) / "metadata" / "image_metadata.csv"
                if csv_path.exists():
                    self.metadata_csv_edit.setText(str(csv_path))
                    self.metadata_csv_path = str(csv_path)
                self.check_inputs()
    
    def csv_path(self):
        """The typed or pasted CSV path, without surrounding quotes."""
        text = self.metadata_csv_edit.text().strip().strip("'\"").strip()
        return str(Path(text).expanduser()) if text else ""

    def check_inputs(self, *_):
        """Enable the analysis once a metadata CSV is available"""
        if self.stop_btn.isEnabled():  # an analysis is running
            return
        self.metadata_csv_path = self.csv_path() or None
        ready = bool(self.metadata_csv_path) and Path(self.metadata_csv_path).is_file()
        self.analyze_btn.setEnabled(ready)
        if ready:
            self.status_label.setText("Ready to process")
        elif self.metadata_csv_path:
            self.status_label.setText("That metadata CSV file was not found")
        else:
            self.status_label.setText("Please select metadata CSV file")
    
    def start_analysis(self):
        """Start flight analysis process"""
        # Validate inputs
        metadata_csv = self.csv_path()
        output_dir = self.output_dir_edit.text().strip()
        
        if not metadata_csv or not Path(metadata_csv).is_file():
            QMessageBox.warning(self, "Input error", "Please select a valid metadata CSV file")
            return
        
        # Create output directory
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        
        # Update UI
        self.analyze_btn.setEnabled(False)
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
    
    def stop_processing(self):
        """Stop current processing"""
        if self.stop_btn.isEnabled():  # an analysis is running
            self.analysis_worker.stop()
            self.analysis_worker.wait()
        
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
        self.log_message.emit("Flight analysis completed successfully")
        self.reset_ui()
        self.view_results_btn.setEnabled(True)
        self.status_label.setText("Flight analysis completed")
        
        # Show results in preview area
        self.show_analysis_results(output_dir)
    
    def on_analysis_failed(self, error_message):
        """Handle analysis failure"""
        self.log_message.emit(f"Flight analysis failed: {error_message}")
        self.reset_ui()
        QMessageBox.critical(self, "Analysis error", f"Flight analysis failed:\n{error_message}")
    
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
            QMessageBox.information(self, "No results", "No results directory found")
