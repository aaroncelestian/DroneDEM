#!/usr/bin/env python3
"""
Metadata Viewer Dialog - View extracted drone image metadata
"""

import pandas as pd
from pathlib import Path
from PySide6.QtWidgets import (QDialog, QVBoxLayout, QHBoxLayout, QLabel, 
                               QPushButton, QTextEdit, QGroupBox, QGridLayout,
                               QTableWidget, QTableWidgetItem, QTabWidget,
                               QWidget, QScrollArea, QFrame, QHeaderView)
from PySide6.QtCore import Qt
from PySide6.QtGui import QFont

class MetadataViewerDialog(QDialog):
    """Dialog for viewing extracted metadata results"""
    
    def __init__(self, metadata_df, parent=None):
        super().__init__(parent)
        self.metadata_df = metadata_df
        self.init_ui()
        self.load_data()
    
    def init_ui(self):
        """Initialize the user interface"""
        self.setWindowTitle("Metadata Extraction Results")
        self.setMinimumSize(1000, 700)
        self.setModal(True)
        
        layout = QVBoxLayout(self)
        
        # Header
        header_label = QLabel("Drone Image Metadata")
        header_label.setFont(QFont("Arial", 14, QFont.Bold))
        header_label.setAlignment(Qt.AlignCenter)
        layout.addWidget(header_label)
        
        # Summary info
        self.summary_label = QLabel()
        self.summary_label.setStyleSheet("QLabel { color: #666; font-style: italic; }")
        layout.addWidget(self.summary_label)
        
        # Create tab widget
        tab_widget = QTabWidget()
        
        # Overview tab
        overview_tab = self.create_overview_tab()
        tab_widget.addTab(overview_tab, "Overview")
        
        # GPS Data tab
        gps_tab = self.create_gps_tab()
        tab_widget.addTab(gps_tab, "GPS Data")
        
        # Camera Parameters tab
        camera_tab = self.create_camera_tab()
        tab_widget.addTab(camera_tab, "Camera Parameters")
        
        # All Data tab
        all_data_tab = self.create_all_data_tab()
        tab_widget.addTab(all_data_tab, "All Data")
        
        layout.addWidget(tab_widget)
        
        # Close button
        close_btn = QPushButton("Close")
        close_btn.clicked.connect(self.accept)
        
        button_layout = QHBoxLayout()
        button_layout.addStretch()
        button_layout.addWidget(close_btn)
        layout.addLayout(button_layout)
    
    def create_overview_tab(self):
        """Create overview statistics tab"""
        widget = QWidget()
        layout = QVBoxLayout(widget)
        
        # Statistics group
        stats_group = QGroupBox("Dataset Statistics")
        stats_layout = QGridLayout(stats_group)
        
        self.stats_labels = {}
        stats_items = [
            ("Total Images:", "total_images"),
            ("Date Range:", "date_range"),
            ("GPS Coverage:", "gps_coverage"),
            ("Altitude Range:", "altitude_range"),
            ("Camera Model:", "camera_model"),
            ("Lens Model:", "lens_model"),
            ("Image Dimensions:", "image_dimensions"),
            ("Processing Time:", "processing_time")
        ]
        
        for i, (label_text, key) in enumerate(stats_items):
            label = QLabel(label_text)
            value_label = QLabel("Loading...")
            value_label.setFont(QFont("Arial", 9, QFont.Bold))
            
            stats_layout.addWidget(label, i, 0)
            stats_layout.addWidget(value_label, i, 1)
            self.stats_labels[key] = value_label
        
        layout.addWidget(stats_group)
        
        # Quality assessment
        quality_group = QGroupBox("Data Quality Assessment")
        quality_layout = QVBoxLayout(quality_group)
        
        self.quality_text = QTextEdit()
        self.quality_text.setReadOnly(True)
        self.quality_text.setFont(QFont("Consolas", 9))
        self.quality_text.setMaximumHeight(200)
        quality_layout.addWidget(self.quality_text)
        
        layout.addWidget(quality_group)
        
        layout.addStretch()
        return widget
    
    def create_gps_tab(self):
        """Create GPS data tab"""
        widget = QWidget()
        layout = QVBoxLayout(widget)
        
        # GPS statistics
        gps_group = QGroupBox("GPS Statistics")
        gps_layout = QGridLayout(gps_group)
        
        self.gps_labels = {}
        gps_items = [
            ("Latitude Range:", "lat_range"),
            ("Longitude Range:", "lon_range"),
            ("Altitude Range (MSL):", "alt_range"),
            ("Flight Height (AGL):", "agl_range"),
            ("Survey Area:", "survey_area"),
            ("GPS Accuracy:", "gps_accuracy")
        ]
        
        for i, (label_text, key) in enumerate(gps_items):
            label = QLabel(label_text)
            value_label = QLabel("Loading...")
            value_label.setFont(QFont("Arial", 9, QFont.Bold))
            
            gps_layout.addWidget(label, i, 0)
            gps_layout.addWidget(value_label, i, 1)
            self.gps_labels[key] = value_label
        
        layout.addWidget(gps_group)
        
        # GPS data sample
        sample_group = QGroupBox("GPS Data Sample (First 20 Images)")
        sample_layout = QVBoxLayout(sample_group)
        
        self.gps_table = QTableWidget()
        self.gps_table.setAlternatingRowColors(True)
        self.gps_table.setMaximumHeight(300)
        sample_layout.addWidget(self.gps_table)
        
        layout.addWidget(sample_group)
        
        return widget
    
    def create_camera_tab(self):
        """Create camera parameters tab"""
        widget = QWidget()
        layout = QVBoxLayout(widget)
        
        # Camera statistics
        camera_group = QGroupBox("Camera Parameters")
        camera_layout = QGridLayout(camera_group)
        
        self.camera_labels = {}
        camera_items = [
            ("Focal Length:", "focal_length"),
            ("Sensor Size:", "sensor_size"),
            ("Image Resolution:", "resolution"),
            ("Field of View:", "field_of_view"),
            ("ISO Range:", "iso_range"),
            ("Shutter Speed Range:", "shutter_range")
        ]
        
        for i, (label_text, key) in enumerate(camera_items):
            label = QLabel(label_text)
            value_label = QLabel("Loading...")
            value_label.setFont(QFont("Arial", 9, QFont.Bold))
            
            camera_layout.addWidget(label, i, 0)
            camera_layout.addWidget(value_label, i, 1)
            self.camera_labels[key] = value_label
        
        layout.addWidget(camera_group)
        
        # Camera data sample
        sample_group = QGroupBox("Camera Data Sample (First 20 Images)")
        sample_layout = QVBoxLayout(sample_group)
        
        self.camera_table = QTableWidget()
        self.camera_table.setAlternatingRowColors(True)
        self.camera_table.setMaximumHeight(300)
        sample_layout.addWidget(self.camera_table)
        
        layout.addWidget(sample_group)
        
        return widget
    
    def create_all_data_tab(self):
        """Create complete data table tab"""
        widget = QWidget()
        layout = QVBoxLayout(widget)
        
        # Full data table
        data_group = QGroupBox("Complete Metadata Table")
        data_layout = QVBoxLayout(data_group)
        
        self.full_table = QTableWidget()
        self.full_table.setAlternatingRowColors(True)
        self.full_table.setSortingEnabled(True)
        
        # Enable horizontal scrolling
        self.full_table.horizontalHeader().setStretchLastSection(False)
        self.full_table.horizontalHeader().setSectionResizeMode(QHeaderView.Interactive)
        
        data_layout.addWidget(self.full_table)
        layout.addWidget(data_group)
        
        return widget
    
    def load_data(self):
        """Load and display metadata"""
        if self.metadata_df is None or self.metadata_df.empty:
            self.summary_label.setText("No metadata available")
            return
        
        # Update summary
        total_images = len(self.metadata_df)
        self.summary_label.setText(f"Showing metadata for {total_images} images")
        
        # Load overview statistics
        self.load_overview_stats()
        
        # Load GPS data
        self.load_gps_data()
        
        # Load camera data
        self.load_camera_data()
        
        # Load full data table
        self.load_full_table()
    
    def load_overview_stats(self):
        """Load overview statistics"""
        try:
            df = self.metadata_df
            
            # Basic stats
            self.stats_labels["total_images"].setText(f"{len(df):,}")
            
            # Date range
            if 'datetime' in df.columns and df['datetime'].notna().any():
                dates = pd.to_datetime(df['datetime'], errors='coerce').dropna()
                if not dates.empty:
                    date_range = f"{dates.min().strftime('%Y-%m-%d')} to {dates.max().strftime('%Y-%m-%d')}"
                    self.stats_labels["date_range"].setText(date_range)
                else:
                    self.stats_labels["date_range"].setText("No valid dates")
            else:
                self.stats_labels["date_range"].setText("No date information")
            
            # GPS coverage
            gps_valid = df[['latitude', 'longitude']].notna().all(axis=1).sum()
            gps_coverage = f"{gps_valid}/{len(df)} ({gps_coverage/len(df)*100:.1f}%)"
            self.stats_labels["gps_coverage"].setText(gps_coverage)
            
            # Altitude range
            if 'altitude' in df.columns and df['altitude'].notna().any():
                alt_min = df['altitude'].min()
                alt_max = df['altitude'].max()
                self.stats_labels["altitude_range"].setText(f"{alt_min:.1f}m to {alt_max:.1f}m MSL")
            else:
                self.stats_labels["altitude_range"].setText("No altitude data")
            
            # Camera info
            if 'camera_model' in df.columns:
                models = df['camera_model'].dropna().unique()
                self.stats_labels["camera_model"].setText(", ".join(models) if len(models) > 0 else "Unknown")
            else:
                self.stats_labels["camera_model"].setText("Unknown")
            
            if 'lens_model' in df.columns:
                lenses = df['lens_model'].dropna().unique()
                self.stats_labels["lens_model"].setText(", ".join(lenses) if len(lenses) > 0 else "Unknown")
            else:
                self.stats_labels["lens_model"].setText("Unknown")
            
            # Image dimensions
            if 'image_width' in df.columns and 'image_height' in df.columns:
                width = df['image_width'].iloc[0] if df['image_width'].notna().any() else "Unknown"
                height = df['image_height'].iloc[0] if df['image_height'].notna().any() else "Unknown"
                self.stats_labels["image_dimensions"].setText(f"{width} × {height}")
            else:
                self.stats_labels["image_dimensions"].setText("Unknown")
            
            self.stats_labels["processing_time"].setText("N/A")
            
            # Quality assessment
            self.load_quality_assessment()
            
        except Exception as e:
            for label in self.stats_labels.values():
                label.setText("Error")
    
    def load_quality_assessment(self):
        """Load data quality assessment"""
        try:
            df = self.metadata_df
            quality_text = "Data Quality Assessment:\n\n"
            
            # GPS quality
            gps_valid = df[['latitude', 'longitude']].notna().all(axis=1).sum()
            quality_text += f"GPS Data: {gps_valid}/{len(df)} images have valid coordinates\n"
            
            # Altitude data
            if 'altitude' in df.columns:
                alt_valid = df['altitude'].notna().sum()
                quality_text += f"Altitude Data: {alt_valid}/{len(df)} images have altitude\n"
            
            # Camera parameters
            if 'focal_length_mm' in df.columns:
                focal_valid = df['focal_length_mm'].notna().sum()
                quality_text += f"Focal Length: {focal_valid}/{len(df)} images have focal length\n"
            
            # Timestamp data
            if 'datetime' in df.columns:
                time_valid = pd.to_datetime(df['datetime'], errors='coerce').notna().sum()
                quality_text += f"Timestamps: {time_valid}/{len(df)} images have valid timestamps\n"
            
            quality_text += "\nRecommendations:\n"
            if gps_valid < len(df):
                quality_text += "- Some images missing GPS coordinates\n"
            if gps_valid > len(df) * 0.8:
                quality_text += "- GPS coverage is good for photogrammetry\n"
            
            self.quality_text.setPlainText(quality_text)
            
        except Exception as e:
            self.quality_text.setPlainText(f"Error loading quality assessment: {str(e)}")
    
    def load_gps_data(self):
        """Load GPS data display"""
        try:
            df = self.metadata_df
            
            # GPS statistics
            if 'latitude' in df.columns and df['latitude'].notna().any():
                lat_min, lat_max = df['latitude'].min(), df['latitude'].max()
                self.gps_labels["lat_range"].setText(f"{lat_min:.6f}° to {lat_max:.6f}°")
            else:
                self.gps_labels["lat_range"].setText("No data")
            
            if 'longitude' in df.columns and df['longitude'].notna().any():
                lon_min, lon_max = df['longitude'].min(), df['longitude'].max()
                self.gps_labels["lon_range"].setText(f"{lon_min:.6f}° to {lon_max:.6f}°")
            else:
                self.gps_labels["lon_range"].setText("No data")
            
            if 'altitude' in df.columns and df['altitude'].notna().any():
                alt_min, alt_max = df['altitude'].min(), df['altitude'].max()
                self.gps_labels["alt_range"].setText(f"{alt_min:.1f}m to {alt_max:.1f}m")
            else:
                self.gps_labels["alt_range"].setText("No data")
            
            if 'altitude_agl' in df.columns and df['altitude_agl'].notna().any():
                agl_min, agl_max = df['altitude_agl'].min(), df['altitude_agl'].max()
                self.gps_labels["agl_range"].setText(f"{agl_min:.1f}m to {agl_max:.1f}m")
            else:
                self.gps_labels["agl_range"].setText("No data")
            
            # Estimate survey area (rough calculation)
            if all(col in df.columns for col in ['latitude', 'longitude']) and df[['latitude', 'longitude']].notna().all(axis=1).any():
                lat_range = df['latitude'].max() - df['latitude'].min()
                lon_range = df['longitude'].max() - df['longitude'].min()
                # Rough area calculation (not precise but gives an idea)
                area_km2 = lat_range * lon_range * 111 * 111  # Very rough approximation
                self.gps_labels["survey_area"].setText(f"~{area_km2:.2f} km²")
            else:
                self.gps_labels["survey_area"].setText("No data")
            
            self.gps_labels["gps_accuracy"].setText("±3-5m (typical)")
            
            # GPS data table
            gps_columns = ['filename', 'latitude', 'longitude', 'altitude', 'altitude_agl']
            available_cols = [col for col in gps_columns if col in df.columns]
            
            if available_cols:
                sample_df = df[available_cols].head(20)
                self.populate_table(self.gps_table, sample_df)
            
        except Exception as e:
            for label in self.gps_labels.values():
                label.setText("Error")
    
    def load_camera_data(self):
        """Load camera parameters display"""
        try:
            df = self.metadata_df
            
            # Camera statistics
            if 'focal_length_mm' in df.columns and df['focal_length_mm'].notna().any():
                focal_mean = df['focal_length_mm'].mean()
                self.camera_labels["focal_length"].setText(f"{focal_mean:.2f}mm")
            else:
                self.camera_labels["focal_length"].setText("No data")
            
            if 'sensor_width_mm' in df.columns and 'sensor_height_mm' in df.columns:
                width = df['sensor_width_mm'].iloc[0] if df['sensor_width_mm'].notna().any() else 0
                height = df['sensor_height_mm'].iloc[0] if df['sensor_height_mm'].notna().any() else 0
                self.camera_labels["sensor_size"].setText(f"{width}mm × {height}mm")
            else:
                self.camera_labels["sensor_size"].setText("No data")
            
            if 'image_width' in df.columns and 'image_height' in df.columns:
                width = df['image_width'].iloc[0] if df['image_width'].notna().any() else 0
                height = df['image_height'].iloc[0] if df['image_height'].notna().any() else 0
                self.camera_labels["resolution"].setText(f"{width} × {height}")
            else:
                self.camera_labels["resolution"].setText("No data")
            
            # Calculate FOV if we have focal length and sensor size
            if all(col in df.columns for col in ['focal_length_mm', 'sensor_width_mm', 'sensor_height_mm']):
                focal = df['focal_length_mm'].iloc[0] if df['focal_length_mm'].notna().any() else 0
                sensor_w = df['sensor_width_mm'].iloc[0] if df['sensor_width_mm'].notna().any() else 0
                sensor_h = df['sensor_height_mm'].iloc[0] if df['sensor_height_mm'].notna().any() else 0
                
                if focal > 0 and sensor_w > 0 and sensor_h > 0:
                    import math
                    fov_h = 2 * math.degrees(math.atan(sensor_w / (2 * focal)))
                    fov_v = 2 * math.degrees(math.atan(sensor_h / (2 * focal)))
                    self.camera_labels["field_of_view"].setText(f"{fov_h:.1f}° × {fov_v:.1f}°")
                else:
                    self.camera_labels["field_of_view"].setText("Cannot calculate")
            else:
                self.camera_labels["field_of_view"].setText("No data")
            
            if 'iso' in df.columns and df['iso'].notna().any():
                iso_min, iso_max = df['iso'].min(), df['iso'].max()
                self.camera_labels["iso_range"].setText(f"{iso_min} to {iso_max}")
            else:
                self.camera_labels["iso_range"].setText("No data")
            
            if 'shutter_speed' in df.columns and df['shutter_speed'].notna().any():
                shutter_min, shutter_max = df['shutter_speed'].min(), df['shutter_speed'].max()
                self.camera_labels["shutter_range"].setText(f"1/{1/shutter_min:.0f}s to 1/{1/shutter_max:.0f}s")
            else:
                self.camera_labels["shutter_range"].setText("No data")
            
            # Camera data table
            camera_columns = ['filename', 'focal_length_mm', 'aperture', 'iso', 'shutter_speed']
            available_cols = [col for col in camera_columns if col in df.columns]
            
            if available_cols:
                sample_df = df[available_cols].head(20)
                self.populate_table(self.camera_table, sample_df)
            
        except Exception as e:
            for label in self.camera_labels.values():
                label.setText("Error")
    
    def load_full_table(self):
        """Load complete data table"""
        try:
            df = self.metadata_df
            self.populate_table(self.full_table, df)
        except Exception as e:
            pass
    
    def populate_table(self, table, dataframe):
        """Populate a table widget with dataframe data"""
        try:
            # Set table dimensions
            table.setRowCount(len(dataframe))
            table.setColumnCount(len(dataframe.columns))
            table.setHorizontalHeaderLabels(dataframe.columns.tolist())
            
            # Populate data
            for row in range(len(dataframe)):
                for col in range(len(dataframe.columns)):
                    value = dataframe.iloc[row, col]
                    if pd.isna(value):
                        item_text = ""
                    elif isinstance(value, float):
                        item_text = f"{value:.6f}" if abs(value) < 1000 else f"{value:.2f}"
                    else:
                        item_text = str(value)
                    
                    item = QTableWidgetItem(item_text)
                    table.setItem(row, col, item)
            
            # Resize columns to content
            table.resizeColumnsToContents()
            
        except Exception as e:
            pass
