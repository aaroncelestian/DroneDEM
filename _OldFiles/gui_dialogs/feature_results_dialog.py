#!/usr/bin/env python3
"""
Feature Results Dialog - View feature matching results
"""

import json
from pathlib import Path
from PySide6.QtWidgets import (QDialog, QVBoxLayout, QHBoxLayout, QLabel, 
                               QPushButton, QTextEdit, QGroupBox, QGridLayout,
                               QTableWidget, QTableWidgetItem, QTabWidget,
                               QWidget, QScrollArea, QFrame, QHeaderView)
from PySide6.QtCore import Qt
from PySide6.QtGui import QFont

class FeatureResultsDialog(QDialog):
    """Dialog for viewing feature matching results"""
    
    def __init__(self, results_dir, parent=None):
        super().__init__(parent)
        self.results_dir = Path(results_dir)
        self.init_ui()
        self.load_results()
    
    def init_ui(self):
        """Initialize the user interface"""
        self.setWindowTitle("Feature Matching Results")
        self.setMinimumSize(900, 650)
        self.setModal(True)
        
        layout = QVBoxLayout(self)
        
        # Header
        header_label = QLabel("Feature Detection & Matching Results")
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
        
        # Feature Detection tab
        features_tab = self.create_features_tab()
        tab_widget.addTab(features_tab, "Feature Detection")
        
        # Matching Results tab
        matching_tab = self.create_matching_tab()
        tab_widget.addTab(matching_tab, "Matching Results")
        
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
        summary_group = QGroupBox("Processing Summary")
        summary_layout = QGridLayout(summary_group)
        
        self.summary_labels = {}
        summary_items = [
            ("Total Images Processed:", "total_images"),
            ("Images with Features:", "images_with_features"),
            ("Average Features per Image:", "avg_features"),
            ("Total Image Pairs Attempted:", "total_pairs"),
            ("Successful Matches:", "successful_matches"),
            ("Match Success Rate:", "success_rate"),
            ("Total Feature Matches:", "total_matches"),
            ("Average Matches per Pair:", "avg_matches_per_pair")
        ]
        
        for i, (label_text, key) in enumerate(summary_items):
            label = QLabel(label_text)
            value_label = QLabel("Loading...")
            value_label.setFont(QFont("Arial", 9, QFont.Bold))
            
            summary_layout.addWidget(label, i, 0)
            summary_layout.addWidget(value_label, i, 1)
            self.summary_labels[key] = value_label
        
        layout.addWidget(summary_group)
        
        # Processing parameters
        params_group = QGroupBox("Processing Parameters")
        params_layout = QVBoxLayout(params_group)
        
        self.params_text = QTextEdit()
        self.params_text.setReadOnly(True)
        self.params_text.setFont(QFont("Consolas", 9))
        self.params_text.setMaximumHeight(200)
        params_layout.addWidget(self.params_text)
        
        layout.addWidget(params_group)
        
        layout.addStretch()
        return widget
    
    def create_features_tab(self):
        """Create feature detection tab"""
        widget = QWidget()
        layout = QVBoxLayout(widget)
        
        # Feature statistics
        feature_group = QGroupBox("Feature Detection Statistics")
        feature_layout = QGridLayout(feature_group)
        
        self.feature_labels = {}
        feature_items = [
            ("Detection Algorithm:", "algorithm"),
            ("Max Features per Image:", "max_features"),
            ("Feature Count Range:", "feature_range"),
            ("Median Features per Image:", "median_features"),
            ("Images with No Features:", "no_features"),
            ("Feature Quality Threshold:", "quality_threshold")
        ]
        
        for i, (label_text, key) in enumerate(feature_items):
            label = QLabel(label_text)
            value_label = QLabel("Loading...")
            value_label.setFont(QFont("Arial", 9, QFont.Bold))
            
            feature_layout.addWidget(label, i, 0)
            feature_layout.addWidget(value_label, i, 1)
            self.feature_labels[key] = value_label
        
        layout.addWidget(feature_group)
        
        # Feature count distribution
        dist_group = QGroupBox("Feature Count Distribution (Top 20 Images)")
        dist_layout = QVBoxLayout(dist_group)
        
        self.feature_table = QTableWidget()
        self.feature_table.setAlternatingRowColors(True)
        self.feature_table.setMaximumHeight(300)
        dist_layout.addWidget(self.feature_table)
        
        layout.addWidget(dist_group)
        
        return widget
    
    def create_matching_tab(self):
        """Create matching results tab"""
        widget = QWidget()
        layout = QVBoxLayout(widget)
        
        # Matching statistics
        match_group = QGroupBox("Matching Statistics")
        match_layout = QGridLayout(match_group)
        
        self.match_labels = {}
        match_items = [
            ("Matcher Type:", "matcher_type"),
            ("Distance Threshold:", "distance_threshold"),
            ("RANSAC Threshold:", "ransac_threshold"),
            ("Min Matches Required:", "min_matches"),
            ("Overlap Threshold:", "overlap_threshold"),
            ("Heading Factor Applied:", "heading_aware")
        ]
        
        for i, (label_text, key) in enumerate(match_items):
            label = QLabel(label_text)
            value_label = QLabel("Loading...")
            value_label.setFont(QFont("Arial", 9, QFont.Bold))
            
            match_layout.addWidget(label, i, 0)
            match_layout.addWidget(value_label, i, 1)
            self.match_labels[key] = value_label
        
        layout.addWidget(match_group)
        
        # Best matches sample
        best_group = QGroupBox("Best Matches (Top 20 Pairs)")
        best_layout = QVBoxLayout(best_group)
        
        self.matches_table = QTableWidget()
        self.matches_table.setAlternatingRowColors(True)
        self.matches_table.setMaximumHeight(300)
        best_layout.addWidget(self.matches_table)
        
        layout.addWidget(best_group)
        
        return widget
    
    def create_statistics_tab(self):
        """Create statistics tab"""
        widget = QWidget()
        layout = QVBoxLayout(widget)
        
        # Quality metrics
        quality_group = QGroupBox("Quality Metrics")
        quality_layout = QVBoxLayout(quality_group)
        
        self.quality_text = QTextEdit()
        self.quality_text.setReadOnly(True)
        self.quality_text.setFont(QFont("Consolas", 9))
        self.quality_text.setMaximumHeight(200)
        quality_layout.addWidget(self.quality_text)
        
        layout.addWidget(quality_group)
        
        # Performance analysis
        perf_group = QGroupBox("Performance Analysis")
        perf_layout = QVBoxLayout(perf_group)
        
        self.performance_text = QTextEdit()
        self.performance_text.setReadOnly(True)
        self.performance_text.setFont(QFont("Consolas", 9))
        self.performance_text.setMaximumHeight(200)
        perf_layout.addWidget(self.performance_text)
        
        layout.addWidget(perf_group)
        
        return widget
    
    def load_results(self):
        """Load and display feature matching results"""
        try:
            # Load summary statistics
            self.load_summary()
            
            # Load feature detection data
            self.load_features()
            
            # Load matching data
            self.load_matching()
            
            # Load quality analysis
            self.load_quality_analysis()
            
        except Exception as e:
            self.show_error(f"Error loading results: {str(e)}")
    
    def load_summary(self):
        """Load summary statistics"""
        stats_file = self.results_dir / "matching_statistics.json"
        if stats_file.exists():
            try:
                with open(stats_file, 'r') as f:
                    stats = json.load(f)
                
                # Update summary labels
                self.summary_labels["total_pairs"].setText(f"{stats.get('total_image_pairs_attempted', 0):,}")
                self.summary_labels["successful_matches"].setText(f"{stats.get('successful_matches', 0):,}")
                
                total_pairs = stats.get('total_image_pairs_attempted', 0)
                successful = stats.get('successful_matches', 0)
                success_rate = (successful / total_pairs * 100) if total_pairs > 0 else 0
                self.summary_labels["success_rate"].setText(f"{success_rate:.1f}%")
                
                self.summary_labels["total_matches"].setText(f"{stats.get('total_feature_matches', 0):,}")
                self.summary_labels["avg_matches_per_pair"].setText(f"{stats.get('average_matches_per_pair', 0):.1f}")
                
                # Load processing parameters
                params_text = "Feature Detection Parameters:\n"
                feature_params = stats.get('feature_detection_params', {})
                for key, value in feature_params.items():
                    params_text += f"  {key}: {value}\n"
                
                params_text += "\nMatching Parameters:\n"
                matching_params = stats.get('matching_params', {})
                for key, value in matching_params.items():
                    params_text += f"  {key}: {value}\n"
                
                params_text += "\nProcessing Parameters:\n"
                processing_params = stats.get('processing_params', {})
                for key, value in processing_params.items():
                    params_text += f"  {key}: {value}\n"
                
                self.params_text.setPlainText(params_text)
                
            except Exception as e:
                self.show_error(f"Error loading summary: {str(e)}")
        else:
            for label in self.summary_labels.values():
                label.setText("N/A")
    
    def load_features(self):
        """Load feature detection data"""
        keypoints_file = self.results_dir / "keypoints.json"
        if keypoints_file.exists():
            try:
                with open(keypoints_file, 'r') as f:
                    keypoints_data = json.load(f)
                
                # Calculate feature statistics
                feature_counts = []
                for image_id, keypoints in keypoints_data.items():
                    if keypoints:
                        feature_counts.append(len(keypoints))
                
                if feature_counts:
                    self.summary_labels["total_images"].setText(f"{len(keypoints_data):,}")
                    self.summary_labels["images_with_features"].setText(f"{len(feature_counts):,}")
                    self.summary_labels["avg_features"].setText(f"{sum(feature_counts)/len(feature_counts):.0f}")
                    
                    # Feature detection tab
                    stats_file = self.results_dir / "matching_statistics.json"
                    if stats_file.exists():
                        with open(stats_file, 'r') as f:
                            stats = json.load(f)
                        
                        feature_params = stats.get('feature_detection_params', {})
                        self.feature_labels["algorithm"].setText(feature_params.get('algorithm', 'Unknown'))
                        self.feature_labels["max_features"].setText(str(feature_params.get('max_features', 'Unknown')))
                    
                    self.feature_labels["feature_range"].setText(f"{min(feature_counts)} - {max(feature_counts)}")
                    self.feature_labels["median_features"].setText(f"{sorted(feature_counts)[len(feature_counts)//2]}")
                    
                    no_features = len(keypoints_data) - len(feature_counts)
                    self.feature_labels["no_features"].setText(f"{no_features}")
                    self.feature_labels["quality_threshold"].setText("Auto")
                    
                    # Feature count table
                    self.populate_feature_table(keypoints_data, feature_counts)
                
            except Exception as e:
                self.show_error(f"Error loading features: {str(e)}")
    
    def load_matching(self):
        """Load matching data"""
        matches_file = self.results_dir / "feature_matches.json"
        if matches_file.exists():
            try:
                with open(matches_file, 'r') as f:
                    matches_data = json.load(f)
                
                # Load matching parameters
                stats_file = self.results_dir / "matching_statistics.json"
                if stats_file.exists():
                    with open(stats_file, 'r') as f:
                        stats = json.load(f)
                    
                    matching_params = stats.get('matching_params', {})
                    self.match_labels["matcher_type"].setText(matching_params.get('matcher_type', 'Unknown'))
                    self.match_labels["distance_threshold"].setText(str(matching_params.get('distance_threshold', 'Unknown')))
                    self.match_labels["ransac_threshold"].setText(str(matching_params.get('ransac_threshold', 'Unknown')))
                    self.match_labels["min_matches"].setText(str(matching_params.get('min_matches', 'Unknown')))
                    
                    processing_params = stats.get('processing_params', {})
                    self.match_labels["overlap_threshold"].setText(str(processing_params.get('overlap_threshold', 'Unknown')))
                    self.match_labels["heading_aware"].setText("Yes (Improved Algorithm)")
                
                # Populate matches table
                self.populate_matches_table(matches_data)
                
            except Exception as e:
                self.show_error(f"Error loading matches: {str(e)}")
    
    def load_quality_analysis(self):
        """Load quality analysis"""
        try:
            stats_file = self.results_dir / "matching_statistics.json"
            if stats_file.exists():
                with open(stats_file, 'r') as f:
                    stats = json.load(f)
                
                # Quality metrics
                quality_text = "Feature Matching Quality Assessment:\n\n"
                
                total_pairs = stats.get('total_image_pairs_attempted', 0)
                successful = stats.get('successful_matches', 0)
                success_rate = (successful / total_pairs * 100) if total_pairs > 0 else 0
                
                quality_text += f"Match Success Rate: {success_rate:.1f}%\n"
                
                if success_rate > 50:
                    quality_text += "✓ Excellent matching performance\n"
                elif success_rate > 30:
                    quality_text += "✓ Good matching performance\n"
                elif success_rate > 15:
                    quality_text += "⚠ Moderate matching performance\n"
                else:
                    quality_text += "⚠ Poor matching performance - check parameters\n"
                
                avg_matches = stats.get('average_matches_per_pair', 0)
                quality_text += f"\nAverage Matches per Pair: {avg_matches:.1f}\n"
                
                if avg_matches > 100:
                    quality_text += "✓ High feature density - good for reconstruction\n"
                elif avg_matches > 50:
                    quality_text += "✓ Adequate feature density\n"
                else:
                    quality_text += "⚠ Low feature density - may affect reconstruction quality\n"
                
                self.quality_text.setPlainText(quality_text)
                
                # Performance analysis
                perf_text = "Performance Analysis:\n\n"
                perf_text += f"Total Image Pairs Processed: {total_pairs:,}\n"
                perf_text += f"Successful Matches: {successful:,}\n"
                perf_text += f"Failed Matches: {total_pairs - successful:,}\n\n"
                
                perf_text += "Recommendations:\n"
                if success_rate < 30:
                    perf_text += "- Consider adjusting overlap threshold\n"
                    perf_text += "- Check image quality and lighting conditions\n"
                    perf_text += "- Verify GPS accuracy and heading data\n"
                
                if avg_matches < 50:
                    perf_text += "- Increase max_features parameter\n"
                    perf_text += "- Reduce image_scale for higher resolution\n"
                    perf_text += "- Check feature detection algorithm settings\n"
                
                if success_rate > 40 and avg_matches > 80:
                    perf_text += "- Results look good for bundle adjustment\n"
                    perf_text += "- Proceed with 3D reconstruction\n"
                
                self.performance_text.setPlainText(perf_text)
                
        except Exception as e:
            self.quality_text.setPlainText(f"Error loading quality analysis: {str(e)}")
            self.performance_text.setPlainText(f"Error loading performance analysis: {str(e)}")
    
    def populate_feature_table(self, keypoints_data, feature_counts):
        """Populate feature count table"""
        try:
            # Sort by feature count (descending)
            sorted_data = sorted(keypoints_data.items(), 
                               key=lambda x: len(x[1]) if x[1] else 0, 
                               reverse=True)
            
            # Take top 20
            top_20 = sorted_data[:20]
            
            self.feature_table.setRowCount(len(top_20))
            self.feature_table.setColumnCount(2)
            self.feature_table.setHorizontalHeaderLabels(["Image", "Feature Count"])
            
            for i, (image_id, keypoints) in enumerate(top_20):
                self.feature_table.setItem(i, 0, QTableWidgetItem(image_id))
                count = len(keypoints) if keypoints else 0
                self.feature_table.setItem(i, 1, QTableWidgetItem(str(count)))
            
            self.feature_table.resizeColumnsToContents()
            
        except Exception as e:
            pass
    
    def populate_matches_table(self, matches_data):
        """Populate matches table"""
        try:
            # Sort by match count (descending)
            sorted_matches = sorted(matches_data.items(), 
                                  key=lambda x: x[1].get('num_matches_inliers', 0), 
                                  reverse=True)
            
            # Take top 20
            top_20 = sorted_matches[:20]
            
            self.matches_table.setRowCount(len(top_20))
            self.matches_table.setColumnCount(3)
            self.matches_table.setHorizontalHeaderLabels(["Image Pair", "Inlier Matches", "Total Matches"])
            
            for i, (pair_id, match_data) in enumerate(top_20):
                self.matches_table.setItem(i, 0, QTableWidgetItem(pair_id))
                inliers = match_data.get('num_matches_inliers', 0)
                total = match_data.get('num_matches_raw', 0)
                self.matches_table.setItem(i, 1, QTableWidgetItem(str(inliers)))
                self.matches_table.setItem(i, 2, QTableWidgetItem(str(total)))
            
            self.matches_table.resizeColumnsToContents()
            
        except Exception as e:
            pass
    
    def show_error(self, message):
        """Show error message"""
        for label in self.summary_labels.values():
            label.setText("Error")
        for label in self.feature_labels.values():
            label.setText("Error")
        for label in self.match_labels.values():
            label.setText("Error")
        
        self.params_text.setPlainText(f"Error: {message}")
