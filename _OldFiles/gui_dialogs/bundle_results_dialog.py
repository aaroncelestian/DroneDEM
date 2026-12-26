#!/usr/bin/env python3
"""
Bundle Adjustment Results Dialog - View bundle adjustment optimization results
"""

import json
from pathlib import Path
from PySide6.QtWidgets import (QDialog, QVBoxLayout, QHBoxLayout, QLabel, 
                               QPushButton, QTextEdit, QGroupBox, QGridLayout,
                               QTableWidget, QTableWidgetItem, QTabWidget,
                               QWidget, QScrollArea, QFrame)
from PySide6.QtCore import Qt
from PySide6.QtGui import QFont, QPixmap

class BundleResultsDialog(QDialog):
    """Dialog for viewing bundle adjustment results"""
    
    def __init__(self, results_dir, parent=None):
        super().__init__(parent)
        self.results_dir = Path(results_dir)
        self.init_ui()
        self.load_results()
    
    def init_ui(self):
        """Initialize the user interface"""
        self.setWindowTitle("Bundle Adjustment Results")
        self.setMinimumSize(800, 600)
        self.setModal(True)
        
        layout = QVBoxLayout(self)
        
        # Header
        header_label = QLabel("Bundle Adjustment Results")
        header_label.setFont(QFont("Arial", 14, QFont.Bold))
        header_label.setAlignment(Qt.AlignCenter)
        layout.addWidget(header_label)
        
        # Results directory info
        dir_label = QLabel(f"Results Directory: {self.results_dir}")
        dir_label.setStyleSheet("QLabel { color: #666; font-style: italic; }")
        layout.addWidget(dir_label)
        
        # Create tab widget
        tab_widget = QTabWidget()
        
        # Summary tab
        summary_tab = self.create_summary_tab()
        tab_widget.addTab(summary_tab, "Summary")
        
        # Cameras tab
        cameras_tab = self.create_cameras_tab()
        tab_widget.addTab(cameras_tab, "Cameras")
        
        # Points tab
        points_tab = self.create_points_tab()
        tab_widget.addTab(points_tab, "3D Points")
        
        # Statistics tab
        stats_tab = self.create_statistics_tab()
        tab_widget.addTab(stats_tab, "Statistics")
        
        layout.addWidget(tab_widget)
        
        # Close button
        close_btn = QPushButton("Close")
        close_btn.clicked.connect(self.accept)
        
        button_layout = QHBoxLayout()
        button_layout.addStretch()
        button_layout.addWidget(close_btn)
        layout.addLayout(button_layout)
    
    def create_summary_tab(self):
        """Create summary tab"""
        widget = QWidget()
        layout = QVBoxLayout(widget)
        
        # Summary information
        summary_group = QGroupBox("Optimization Summary")
        summary_layout = QGridLayout(summary_group)
        
        self.summary_labels = {}
        summary_items = [
            ("Initial Cameras:", "initial_cameras"),
            ("Final Cameras:", "final_cameras"),
            ("Initial 3D Points:", "initial_points"),
            ("Final 3D Points:", "final_points"),
            ("Initial Reprojection Error:", "initial_error"),
            ("Final Reprojection Error:", "final_error"),
            ("Optimization Iterations:", "iterations"),
            ("Processing Time:", "processing_time")
        ]
        
        for i, (label_text, key) in enumerate(summary_items):
            label = QLabel(label_text)
            value_label = QLabel("Loading...")
            value_label.setFont(QFont("Arial", 9, QFont.Bold))
            
            summary_layout.addWidget(label, i, 0)
            summary_layout.addWidget(value_label, i, 1)
            self.summary_labels[key] = value_label
        
        layout.addWidget(summary_group)
        
        # Optimization log
        log_group = QGroupBox("Optimization Log")
        log_layout = QVBoxLayout(log_group)
        
        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)
        self.log_text.setFont(QFont("Consolas", 9))
        self.log_text.setMaximumHeight(200)
        log_layout.addWidget(self.log_text)
        
        layout.addWidget(log_group)
        
        layout.addStretch()
        return widget
    
    def create_cameras_tab(self):
        """Create cameras tab"""
        widget = QWidget()
        layout = QVBoxLayout(widget)
        
        # Camera information
        camera_group = QGroupBox("Camera Parameters")
        camera_layout = QVBoxLayout(camera_group)
        
        self.cameras_table = QTableWidget()
        self.cameras_table.setAlternatingRowColors(True)
        camera_layout.addWidget(self.cameras_table)
        
        layout.addWidget(camera_group)
        
        return widget
    
    def create_points_tab(self):
        """Create 3D points tab"""
        widget = QWidget()
        layout = QVBoxLayout(widget)
        
        # Points information
        points_group = QGroupBox("3D Point Cloud Statistics")
        points_layout = QGridLayout(points_group)
        
        self.points_labels = {}
        points_items = [
            ("Total Points:", "total_points"),
            ("Average Track Length:", "avg_track_length"),
            ("Min Track Length:", "min_track_length"),
            ("Max Track Length:", "max_track_length"),
            ("Average Reprojection Error:", "avg_reproj_error"),
            ("Point Cloud Bounds (X):", "bounds_x"),
            ("Point Cloud Bounds (Y):", "bounds_y"),
            ("Point Cloud Bounds (Z):", "bounds_z")
        ]
        
        for i, (label_text, key) in enumerate(points_items):
            label = QLabel(label_text)
            value_label = QLabel("Loading...")
            value_label.setFont(QFont("Arial", 9, QFont.Bold))
            
            points_layout.addWidget(label, i, 0)
            points_layout.addWidget(value_label, i, 1)
            self.points_labels[key] = value_label
        
        layout.addWidget(points_group)
        
        # Points sample table
        sample_group = QGroupBox("3D Points Sample (First 100)")
        sample_layout = QVBoxLayout(sample_group)
        
        self.points_table = QTableWidget()
        self.points_table.setAlternatingRowColors(True)
        self.points_table.setMaximumHeight(300)
        sample_layout.addWidget(self.points_table)
        
        layout.addWidget(sample_group)
        
        return widget
    
    def create_statistics_tab(self):
        """Create statistics tab"""
        widget = QWidget()
        layout = QVBoxLayout(widget)
        
        # Reprojection error statistics
        error_group = QGroupBox("Reprojection Error Analysis")
        error_layout = QVBoxLayout(error_group)
        
        self.error_text = QTextEdit()
        self.error_text.setReadOnly(True)
        self.error_text.setFont(QFont("Consolas", 9))
        self.error_text.setMaximumHeight(200)
        error_layout.addWidget(self.error_text)
        
        layout.addWidget(error_group)
        
        # Convergence information
        conv_group = QGroupBox("Convergence Analysis")
        conv_layout = QVBoxLayout(conv_group)
        
        self.convergence_text = QTextEdit()
        self.convergence_text.setReadOnly(True)
        self.convergence_text.setFont(QFont("Consolas", 9))
        self.convergence_text.setMaximumHeight(200)
        conv_layout.addWidget(self.convergence_text)
        
        layout.addWidget(conv_group)
        
        return widget
    
    def load_results(self):
        """Load and display bundle adjustment results"""
        try:
            # Load summary statistics
            self.load_summary()
            
            # Load camera data
            self.load_cameras()
            
            # Load points data
            self.load_points()
            
            # Load optimization log
            self.load_optimization_log()
            
        except Exception as e:
            self.show_error(f"Error loading results: {str(e)}")
    
    def load_summary(self):
        """Load summary statistics"""
        stats_file = self.results_dir / "bundle_adjustment_stats.json"
        if stats_file.exists():
            try:
                with open(stats_file, 'r') as f:
                    stats = json.load(f)
                
                # Update summary labels
                self.summary_labels["initial_cameras"].setText(str(stats.get("initial_cameras", "N/A")))
                self.summary_labels["final_cameras"].setText(str(stats.get("final_cameras", "N/A")))
                self.summary_labels["initial_points"].setText(f"{stats.get('initial_points', 0):,}")
                self.summary_labels["final_points"].setText(f"{stats.get('final_points', 0):,}")
                
                initial_error = stats.get("initial_reprojection_error", 0)
                final_error = stats.get("final_reprojection_error", 0)
                self.summary_labels["initial_error"].setText(f"{initial_error:.3f} px")
                self.summary_labels["final_error"].setText(f"{final_error:.3f} px")
                
                self.summary_labels["iterations"].setText(str(stats.get("optimization_iterations", "N/A")))
                
                processing_time = stats.get("processing_time", 0)
                if processing_time > 60:
                    time_str = f"{processing_time/60:.1f} min"
                else:
                    time_str = f"{processing_time:.1f} sec"
                self.summary_labels["processing_time"].setText(time_str)
                
            except Exception as e:
                self.show_error(f"Error loading summary: {str(e)}")
        else:
            for label in self.summary_labels.values():
                label.setText("N/A")
    
    def load_cameras(self):
        """Load camera data"""
        cameras_file = self.results_dir / "optimized_cameras.json"
        if cameras_file.exists():
            try:
                with open(cameras_file, 'r') as f:
                    cameras = json.load(f)
                
                if cameras:
                    # Setup table
                    self.cameras_table.setRowCount(len(cameras))
                    self.cameras_table.setColumnCount(8)
                    self.cameras_table.setHorizontalHeaderLabels([
                        "Image", "Focal Length", "Principal Point X", "Principal Point Y",
                        "Position X", "Position Y", "Position Z", "Reprojection Error"
                    ])
                    
                    # Populate table
                    for i, (image_name, camera_data) in enumerate(cameras.items()):
                        self.cameras_table.setItem(i, 0, QTableWidgetItem(image_name))
                        
                        intrinsics = camera_data.get("intrinsics", {})
                        self.cameras_table.setItem(i, 1, QTableWidgetItem(f"{intrinsics.get('focal_length', 0):.2f}"))
                        self.cameras_table.setItem(i, 2, QTableWidgetItem(f"{intrinsics.get('principal_point', [0, 0])[0]:.2f}"))
                        self.cameras_table.setItem(i, 3, QTableWidgetItem(f"{intrinsics.get('principal_point', [0, 0])[1]:.2f}"))
                        
                        position = camera_data.get("position", [0, 0, 0])
                        self.cameras_table.setItem(i, 4, QTableWidgetItem(f"{position[0]:.3f}"))
                        self.cameras_table.setItem(i, 5, QTableWidgetItem(f"{position[1]:.3f}"))
                        self.cameras_table.setItem(i, 6, QTableWidgetItem(f"{position[2]:.3f}"))
                        
                        error = camera_data.get("reprojection_error", 0)
                        self.cameras_table.setItem(i, 7, QTableWidgetItem(f"{error:.3f}"))
                    
                    self.cameras_table.resizeColumnsToContents()
                
            except Exception as e:
                self.show_error(f"Error loading cameras: {str(e)}")
    
    def load_points(self):
        """Load 3D points data"""
        points_file = self.results_dir / "reconstructed_points.json"
        if points_file.exists():
            try:
                with open(points_file, 'r') as f:
                    points_data = json.load(f)
                
                points = points_data.get("points", [])
                
                if points:
                    # Update statistics
                    total_points = len(points)
                    self.points_labels["total_points"].setText(f"{total_points:,}")
                    
                    # Calculate statistics
                    track_lengths = [len(point.get("observations", [])) for point in points]
                    if track_lengths:
                        avg_track = sum(track_lengths) / len(track_lengths)
                        min_track = min(track_lengths)
                        max_track = max(track_lengths)
                        
                        self.points_labels["avg_track_length"].setText(f"{avg_track:.1f}")
                        self.points_labels["min_track_length"].setText(str(min_track))
                        self.points_labels["max_track_length"].setText(str(max_track))
                    
                    # Calculate bounds
                    positions = [point.get("position", [0, 0, 0]) for point in points]
                    if positions:
                        x_coords = [pos[0] for pos in positions]
                        y_coords = [pos[1] for pos in positions]
                        z_coords = [pos[2] for pos in positions]
                        
                        self.points_labels["bounds_x"].setText(f"{min(x_coords):.2f} to {max(x_coords):.2f}")
                        self.points_labels["bounds_y"].setText(f"{min(y_coords):.2f} to {max(y_coords):.2f}")
                        self.points_labels["bounds_z"].setText(f"{min(z_coords):.2f} to {max(z_coords):.2f}")
                    
                    # Setup points sample table
                    sample_size = min(100, len(points))
                    self.points_table.setRowCount(sample_size)
                    self.points_table.setColumnCount(5)
                    self.points_table.setHorizontalHeaderLabels([
                        "Point ID", "X", "Y", "Z", "Track Length"
                    ])
                    
                    # Populate sample table
                    for i in range(sample_size):
                        point = points[i]
                        point_id = point.get("id", i)
                        position = point.get("position", [0, 0, 0])
                        track_length = len(point.get("observations", []))
                        
                        self.points_table.setItem(i, 0, QTableWidgetItem(str(point_id)))
                        self.points_table.setItem(i, 1, QTableWidgetItem(f"{position[0]:.3f}"))
                        self.points_table.setItem(i, 2, QTableWidgetItem(f"{position[1]:.3f}"))
                        self.points_table.setItem(i, 3, QTableWidgetItem(f"{position[2]:.3f}"))
                        self.points_table.setItem(i, 4, QTableWidgetItem(str(track_length)))
                    
                    self.points_table.resizeColumnsToContents()
                
            except Exception as e:
                self.show_error(f"Error loading points: {str(e)}")
    
    def load_optimization_log(self):
        """Load optimization log"""
        log_file = self.results_dir / "optimization.log"
        if log_file.exists():
            try:
                with open(log_file, 'r') as f:
                    log_content = f.read()
                self.log_text.setPlainText(log_content)
            except Exception as e:
                self.log_text.setPlainText(f"Error loading log: {str(e)}")
        else:
            self.log_text.setPlainText("No optimization log available")
        
        # Load error analysis
        self.load_error_analysis()
        
        # Load convergence analysis
        self.load_convergence_analysis()
    
    def load_error_analysis(self):
        """Load reprojection error analysis"""
        error_text = "Reprojection Error Analysis:\n\n"
        
        try:
            stats_file = self.results_dir / "bundle_adjustment_stats.json"
            if stats_file.exists():
                with open(stats_file, 'r') as f:
                    stats = json.load(f)
                
                initial_error = stats.get("initial_reprojection_error", 0)
                final_error = stats.get("final_reprojection_error", 0)
                improvement = ((initial_error - final_error) / initial_error * 100) if initial_error > 0 else 0
                
                error_text += f"Initial Error: {initial_error:.3f} pixels\n"
                error_text += f"Final Error: {final_error:.3f} pixels\n"
                error_text += f"Improvement: {improvement:.1f}%\n\n"
                
                # Error distribution
                error_dist = stats.get("error_distribution", {})
                if error_dist:
                    error_text += "Error Distribution:\n"
                    for percentile, value in error_dist.items():
                        error_text += f"  {percentile}: {value:.3f} pixels\n"
            
        except Exception as e:
            error_text += f"Error loading analysis: {str(e)}"
        
        self.error_text.setPlainText(error_text)
    
    def load_convergence_analysis(self):
        """Load convergence analysis"""
        conv_text = "Convergence Analysis:\n\n"
        
        try:
            stats_file = self.results_dir / "bundle_adjustment_stats.json"
            if stats_file.exists():
                with open(stats_file, 'r') as f:
                    stats = json.load(f)
                
                iterations = stats.get("optimization_iterations", 0)
                converged = stats.get("convergence_achieved", False)
                convergence_reason = stats.get("optimization_message", "Unknown")
                
                conv_text += f"Total Iterations: {iterations}\n"
                conv_text += f"Converged: {'Yes' if converged else 'No'}\n"
                conv_text += f"Convergence Reason: {convergence_reason}\n\n"
                
                # Iteration history
                iteration_history = stats.get("iteration_history", [])
                if iteration_history:
                    conv_text += "Iteration History (last 10):\n"
                    for i, iter_data in enumerate(iteration_history[-10:], 1):
                        error = iter_data.get("error", 0)
                        conv_text += f"  Iter {len(iteration_history)-10+i}: {error:.6f}\n"
            
        except Exception as e:
            conv_text += f"Error loading analysis: {str(e)}"
        
        self.convergence_text.setPlainText(conv_text)
    
    def show_error(self, message):
        """Show error message"""
        self.log_text.setPlainText(f"Error: {message}")
        for label in self.summary_labels.values():
            label.setText("Error")
        for label in self.points_labels.values():
            label.setText("Error")
