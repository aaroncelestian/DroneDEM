#!/usr/bin/env python3
"""
Settings Dialog - Application configuration interface
"""

from PySide6.QtWidgets import (QDialog, QVBoxLayout, QHBoxLayout, QLabel, 
                               QPushButton, QLineEdit, QGroupBox, QGridLayout,
                               QCheckBox, QSpinBox, QDoubleSpinBox, QComboBox,
                               QTabWidget, QWidget, QFileDialog, QMessageBox)
from PySide6.QtCore import Qt, QSettings
from PySide6.QtGui import QFont
from pathlib import Path

class SettingsDialog(QDialog):
    """Application settings configuration dialog"""
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.settings = QSettings("DroneDEM", "MainApp")
        self.init_ui()
        self.load_settings()
    
    def init_ui(self):
        """Initialize the user interface"""
        self.setWindowTitle("DroneDEM Settings")
        self.setMinimumSize(500, 400)
        self.setModal(True)
        
        layout = QVBoxLayout(self)
        
        # Create tab widget
        tab_widget = QTabWidget()
        
        # General settings tab
        general_tab = self.create_general_tab()
        tab_widget.addTab(general_tab, "General")
        
        # Processing settings tab
        processing_tab = self.create_processing_tab()
        tab_widget.addTab(processing_tab, "Processing")
        
        # Paths settings tab
        paths_tab = self.create_paths_tab()
        tab_widget.addTab(paths_tab, "Paths")
        
        layout.addWidget(tab_widget)
        
        # Dialog buttons
        buttons_layout = QHBoxLayout()
        
        self.ok_btn = QPushButton("OK")
        self.ok_btn.clicked.connect(self.accept)
        buttons_layout.addWidget(self.ok_btn)
        
        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.clicked.connect(self.reject)
        buttons_layout.addWidget(self.cancel_btn)
        
        self.apply_btn = QPushButton("Apply")
        self.apply_btn.clicked.connect(self.apply_settings)
        buttons_layout.addWidget(self.apply_btn)
        
        buttons_layout.addStretch()
        
        self.reset_btn = QPushButton("Reset to Defaults")
        self.reset_btn.clicked.connect(self.reset_to_defaults)
        buttons_layout.addWidget(self.reset_btn)
        
        layout.addLayout(buttons_layout)
    
    def create_general_tab(self):
        """Create general settings tab"""
        widget = QWidget()
        layout = QVBoxLayout(widget)
        
        # Application settings
        app_group = QGroupBox("Application Settings")
        app_layout = QGridLayout(app_group)
        
        # Auto-save projects
        self.auto_save_check = QCheckBox("Auto-save projects")
        self.auto_save_check.setChecked(True)
        app_layout.addWidget(self.auto_save_check, 0, 0, 1, 2)
        
        # Auto-load last project
        self.auto_load_check = QCheckBox("Auto-load last project on startup")
        self.auto_load_check.setChecked(True)
        app_layout.addWidget(self.auto_load_check, 1, 0, 1, 2)
        
        # Confirm before closing
        self.confirm_close_check = QCheckBox("Confirm before closing application")
        self.confirm_close_check.setChecked(True)
        app_layout.addWidget(self.confirm_close_check, 2, 0, 1, 2)
        
        # Log level
        app_layout.addWidget(QLabel("Log Level:"), 3, 0)
        self.log_level_combo = QComboBox()
        self.log_level_combo.addItems(["DEBUG", "INFO", "WARNING", "ERROR"])
        self.log_level_combo.setCurrentText("INFO")
        app_layout.addWidget(self.log_level_combo, 3, 1)
        
        # Max log entries
        app_layout.addWidget(QLabel("Max Log Entries:"), 4, 0)
        self.max_log_spin = QSpinBox()
        self.max_log_spin.setRange(100, 10000)
        self.max_log_spin.setValue(1000)
        app_layout.addWidget(self.max_log_spin, 4, 1)
        
        layout.addWidget(app_group)
        
        # UI settings
        ui_group = QGroupBox("User Interface")
        ui_layout = QGridLayout(ui_group)
        
        # Theme
        ui_layout.addWidget(QLabel("Theme:"), 0, 0)
        self.theme_combo = QComboBox()
        self.theme_combo.addItems(["Light", "Dark", "System"])
        self.theme_combo.setCurrentText("Light")
        ui_layout.addWidget(self.theme_combo, 0, 1)
        
        # Font size
        ui_layout.addWidget(QLabel("Font Size:"), 1, 0)
        self.font_size_spin = QSpinBox()
        self.font_size_spin.setRange(8, 16)
        self.font_size_spin.setValue(9)
        ui_layout.addWidget(self.font_size_spin, 1, 1)
        
        # Show tooltips
        self.show_tooltips_check = QCheckBox("Show tooltips")
        self.show_tooltips_check.setChecked(True)
        ui_layout.addWidget(self.show_tooltips_check, 2, 0, 1, 2)
        
        layout.addWidget(ui_group)
        
        layout.addStretch()
        return widget
    
    def create_processing_tab(self):
        """Create processing settings tab"""
        widget = QWidget()
        layout = QVBoxLayout(widget)
        
        # Performance settings
        perf_group = QGroupBox("Performance Settings")
        perf_layout = QGridLayout(perf_group)
        
        # Number of threads
        perf_layout.addWidget(QLabel("Number of Threads:"), 0, 0)
        self.num_threads_spin = QSpinBox()
        self.num_threads_spin.setRange(1, 16)
        self.num_threads_spin.setValue(4)
        perf_layout.addWidget(self.num_threads_spin, 0, 1)
        
        # Memory limit
        perf_layout.addWidget(QLabel("Memory Limit (GB):"), 1, 0)
        self.memory_limit_spin = QDoubleSpinBox()
        self.memory_limit_spin.setRange(1.0, 64.0)
        self.memory_limit_spin.setValue(8.0)
        self.memory_limit_spin.setDecimals(1)
        perf_layout.addWidget(self.memory_limit_spin, 1, 1)
        
        # Use GPU acceleration
        self.use_gpu_check = QCheckBox("Use GPU acceleration (if available)")
        self.use_gpu_check.setChecked(False)
        perf_layout.addWidget(self.use_gpu_check, 2, 0, 1, 2)
        
        # Batch processing
        self.batch_processing_check = QCheckBox("Enable batch processing")
        self.batch_processing_check.setChecked(True)
        perf_layout.addWidget(self.batch_processing_check, 3, 0, 1, 2)
        
        layout.addWidget(perf_group)
        
        # Default parameters
        defaults_group = QGroupBox("Default Parameters")
        defaults_layout = QGridLayout(defaults_group)
        
        # Default feature detector
        defaults_layout.addWidget(QLabel("Default Feature Detector:"), 0, 0)
        self.default_detector_combo = QComboBox()
        self.default_detector_combo.addItems(["SIFT", "ORB", "AKAZE"])
        self.default_detector_combo.setCurrentText("SIFT")
        defaults_layout.addWidget(self.default_detector_combo, 0, 1)
        
        # Default max features
        defaults_layout.addWidget(QLabel("Default Max Features:"), 1, 0)
        self.default_max_features_spin = QSpinBox()
        self.default_max_features_spin.setRange(1000, 50000)
        self.default_max_features_spin.setValue(10000)
        defaults_layout.addWidget(self.default_max_features_spin, 1, 1)
        
        # Default DEM resolution
        defaults_layout.addWidget(QLabel("Default DEM Resolution (m):"), 2, 0)
        self.default_dem_res_spin = QDoubleSpinBox()
        self.default_dem_res_spin.setRange(0.01, 10.0)
        self.default_dem_res_spin.setValue(0.1)
        self.default_dem_res_spin.setDecimals(2)
        defaults_layout.addWidget(self.default_dem_res_spin, 2, 1)
        
        layout.addWidget(defaults_group)
        
        layout.addStretch()
        return widget
    
    def create_paths_tab(self):
        """Create paths settings tab"""
        widget = QWidget()
        layout = QVBoxLayout(widget)
        
        # Default paths
        paths_group = QGroupBox("Default Paths")
        paths_layout = QGridLayout(paths_group)
        
        # Default project directory
        paths_layout.addWidget(QLabel("Default Project Directory:"), 0, 0)
        self.default_project_dir_edit = QLineEdit()
        self.default_project_dir_edit.setText(str(Path.home() / "DroneDEM_Projects"))
        paths_layout.addWidget(self.default_project_dir_edit, 0, 1)
        
        browse_project_btn = QPushButton("Browse...")
        browse_project_btn.clicked.connect(self.browse_project_directory)
        paths_layout.addWidget(browse_project_btn, 0, 2)
        
        # Default image directory
        paths_layout.addWidget(QLabel("Default Image Directory:"), 1, 0)
        self.default_image_dir_edit = QLineEdit()
        self.default_image_dir_edit.setText(str(Path.home() / "Pictures"))
        paths_layout.addWidget(self.default_image_dir_edit, 1, 1)
        
        browse_image_btn = QPushButton("Browse...")
        browse_image_btn.clicked.connect(self.browse_image_directory)
        paths_layout.addWidget(browse_image_btn, 1, 2)
        
        # Temporary directory
        paths_layout.addWidget(QLabel("Temporary Directory:"), 2, 0)
        self.temp_dir_edit = QLineEdit()
        self.temp_dir_edit.setText(str(Path.home() / "tmp" / "dronedem"))
        paths_layout.addWidget(self.temp_dir_edit, 2, 1)
        
        browse_temp_btn = QPushButton("Browse...")
        browse_temp_btn.clicked.connect(self.browse_temp_directory)
        paths_layout.addWidget(browse_temp_btn, 2, 2)
        
        layout.addWidget(paths_group)
        
        # External tools
        tools_group = QGroupBox("External Tools")
        tools_layout = QGridLayout(tools_group)
        
        # COLMAP path (optional)
        tools_layout.addWidget(QLabel("COLMAP Path (optional):"), 0, 0)
        self.colmap_path_edit = QLineEdit()
        tools_layout.addWidget(self.colmap_path_edit, 0, 1)
        
        browse_colmap_btn = QPushButton("Browse...")
        browse_colmap_btn.clicked.connect(self.browse_colmap_path)
        tools_layout.addWidget(browse_colmap_btn, 0, 2)
        
        # OpenMVS path (optional)
        tools_layout.addWidget(QLabel("OpenMVS Path (optional):"), 1, 0)
        self.openmvs_path_edit = QLineEdit()
        tools_layout.addWidget(self.openmvs_path_edit, 1, 1)
        
        browse_openmvs_btn = QPushButton("Browse...")
        browse_openmvs_btn.clicked.connect(self.browse_openmvs_path)
        tools_layout.addWidget(browse_openmvs_btn, 1, 2)
        
        layout.addWidget(tools_group)
        
        layout.addStretch()
        return widget
    
    def browse_project_directory(self):
        """Browse for default project directory"""
        directory = QFileDialog.getExistingDirectory(
            self, "Select Default Project Directory"
        )
        if directory:
            self.default_project_dir_edit.setText(directory)
    
    def browse_image_directory(self):
        """Browse for default image directory"""
        directory = QFileDialog.getExistingDirectory(
            self, "Select Default Image Directory"
        )
        if directory:
            self.default_image_dir_edit.setText(directory)
    
    def browse_temp_directory(self):
        """Browse for temporary directory"""
        directory = QFileDialog.getExistingDirectory(
            self, "Select Temporary Directory"
        )
        if directory:
            self.temp_dir_edit.setText(directory)
    
    def browse_colmap_path(self):
        """Browse for COLMAP executable"""
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Select COLMAP Executable", "",
            "Executable Files (*)"
        )
        if file_path:
            self.colmap_path_edit.setText(file_path)
    
    def browse_openmvs_path(self):
        """Browse for OpenMVS path"""
        directory = QFileDialog.getExistingDirectory(
            self, "Select OpenMVS Directory"
        )
        if directory:
            self.openmvs_path_edit.setText(directory)
    
    def load_settings(self):
        """Load settings from QSettings"""
        # General settings
        self.auto_save_check.setChecked(
            self.settings.value("general/auto_save", True, type=bool)
        )
        self.auto_load_check.setChecked(
            self.settings.value("general/auto_load", True, type=bool)
        )
        self.confirm_close_check.setChecked(
            self.settings.value("general/confirm_close", True, type=bool)
        )
        self.log_level_combo.setCurrentText(
            self.settings.value("general/log_level", "INFO")
        )
        self.max_log_spin.setValue(
            self.settings.value("general/max_log_entries", 1000, type=int)
        )
        
        # UI settings
        self.theme_combo.setCurrentText(
            self.settings.value("ui/theme", "Light")
        )
        self.font_size_spin.setValue(
            self.settings.value("ui/font_size", 9, type=int)
        )
        self.show_tooltips_check.setChecked(
            self.settings.value("ui/show_tooltips", True, type=bool)
        )
        
        # Processing settings
        self.num_threads_spin.setValue(
            self.settings.value("processing/num_threads", 4, type=int)
        )
        self.memory_limit_spin.setValue(
            self.settings.value("processing/memory_limit", 8.0, type=float)
        )
        self.use_gpu_check.setChecked(
            self.settings.value("processing/use_gpu", False, type=bool)
        )
        self.batch_processing_check.setChecked(
            self.settings.value("processing/batch_processing", True, type=bool)
        )
        
        # Default parameters
        self.default_detector_combo.setCurrentText(
            self.settings.value("defaults/feature_detector", "SIFT")
        )
        self.default_max_features_spin.setValue(
            self.settings.value("defaults/max_features", 10000, type=int)
        )
        self.default_dem_res_spin.setValue(
            self.settings.value("defaults/dem_resolution", 0.1, type=float)
        )
        
        # Paths
        self.default_project_dir_edit.setText(
            self.settings.value("paths/default_project_dir", 
                              str(Path.home() / "DroneDEM_Projects"))
        )
        self.default_image_dir_edit.setText(
            self.settings.value("paths/default_image_dir", 
                              str(Path.home() / "Pictures"))
        )
        self.temp_dir_edit.setText(
            self.settings.value("paths/temp_dir", 
                              str(Path.home() / "tmp" / "dronedem"))
        )
        self.colmap_path_edit.setText(
            self.settings.value("tools/colmap_path", "")
        )
        self.openmvs_path_edit.setText(
            self.settings.value("tools/openmvs_path", "")
        )
    
    def save_settings(self):
        """Save settings to QSettings"""
        # General settings
        self.settings.setValue("general/auto_save", self.auto_save_check.isChecked())
        self.settings.setValue("general/auto_load", self.auto_load_check.isChecked())
        self.settings.setValue("general/confirm_close", self.confirm_close_check.isChecked())
        self.settings.setValue("general/log_level", self.log_level_combo.currentText())
        self.settings.setValue("general/max_log_entries", self.max_log_spin.value())
        
        # UI settings
        self.settings.setValue("ui/theme", self.theme_combo.currentText())
        self.settings.setValue("ui/font_size", self.font_size_spin.value())
        self.settings.setValue("ui/show_tooltips", self.show_tooltips_check.isChecked())
        
        # Processing settings
        self.settings.setValue("processing/num_threads", self.num_threads_spin.value())
        self.settings.setValue("processing/memory_limit", self.memory_limit_spin.value())
        self.settings.setValue("processing/use_gpu", self.use_gpu_check.isChecked())
        self.settings.setValue("processing/batch_processing", self.batch_processing_check.isChecked())
        
        # Default parameters
        self.settings.setValue("defaults/feature_detector", self.default_detector_combo.currentText())
        self.settings.setValue("defaults/max_features", self.default_max_features_spin.value())
        self.settings.setValue("defaults/dem_resolution", self.default_dem_res_spin.value())
        
        # Paths
        self.settings.setValue("paths/default_project_dir", self.default_project_dir_edit.text())
        self.settings.setValue("paths/default_image_dir", self.default_image_dir_edit.text())
        self.settings.setValue("paths/temp_dir", self.temp_dir_edit.text())
        self.settings.setValue("tools/colmap_path", self.colmap_path_edit.text())
        self.settings.setValue("tools/openmvs_path", self.openmvs_path_edit.text())
    
    def apply_settings(self):
        """Apply settings without closing dialog"""
        self.save_settings()
        QMessageBox.information(self, "Settings", "Settings applied successfully!")
    
    def reset_to_defaults(self):
        """Reset all settings to defaults"""
        reply = QMessageBox.question(
            self, "Reset Settings",
            "Are you sure you want to reset all settings to defaults?",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No
        )
        
        if reply == QMessageBox.Yes:
            self.settings.clear()
            self.load_settings()
            QMessageBox.information(self, "Settings", "Settings reset to defaults!")
    
    def accept(self):
        """Accept dialog and save settings"""
        self.save_settings()
        super().accept()
    
    def reject(self):
        """Reject dialog without saving"""
        super().reject()
