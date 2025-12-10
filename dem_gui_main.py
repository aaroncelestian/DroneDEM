#!/usr/bin/env python3
"""
DroneDEM GUI - Main Application
A comprehensive GUI workflow for drone photogrammetry and DEM generation
"""

import sys
import os
from pathlib import Path
from PySide6.QtWidgets import (QApplication, QMainWindow, QTabWidget, QVBoxLayout, 
                               QHBoxLayout, QWidget, QLabel, QProgressBar, QTextEdit,
                               QMenuBar, QStatusBar, QSplitter, QFrame)
from PySide6.QtCore import Qt, QThread, QTimer, Signal, QSettings
from PySide6.QtGui import QIcon, QFont, QPixmap, QAction

# Import our custom tab widgets
from gui_tabs.project_manager_tab import ProjectManagerTab
from gui_tabs.metadata_tab import MetadataExtractionTab
from gui_tabs.streamlined_flight_analysis_tab import StreamlinedFlightAnalysisTab
from gui_tabs.feature_matching_tab import FeatureMatchingTab
from gui_tabs.bundle_adjustment_tab import BundleAdjustmentTab
from gui_tabs.dense_reconstruction_tab import DenseReconstructionTab

class DroneDEMMainWindow(QMainWindow):
    """Main application window for DroneDEM processing suite"""
    
    def __init__(self):
        super().__init__()
        self.settings = QSettings("DroneDEM", "MainApp")
        self.current_project_path = None
        self.processing_log = []
        
        self.init_ui()
        self.setup_menu_bar()
        self.setup_status_bar()
        self.load_settings()
        
    def init_ui(self):
        """Initialize the user interface"""
        self.setWindowTitle("DroneDEM Processing Suite v1.0")
        self.setMinimumSize(1200, 800)
        
        # Set application icon (if available)
        icon_path = Path(__file__).parent / "assets" / "drone_icon.png"
        if icon_path.exists():
            self.setWindowIcon(QIcon(str(icon_path)))
        
        # Create central widget with splitter
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        # Main layout
        main_layout = QHBoxLayout(central_widget)
        
        # Create splitter for main content and log panel
        splitter = QSplitter(Qt.Horizontal)
        main_layout.addWidget(splitter)
        
        # Create tab widget for main functionality
        self.tab_widget = QTabWidget()
        self.tab_widget.setTabPosition(QTabWidget.North)
        
        # Initialize tabs
        self.init_tabs()
        
        # Create log panel
        log_panel = self.create_log_panel()
        
        # Add to splitter
        splitter.addWidget(self.tab_widget)
        splitter.addWidget(log_panel)
        splitter.setSizes([900, 300])  # Give more space to main content
        
        # Apply styling
        self.apply_styling()
        
    def init_tabs(self):
        """Initialize all processing tabs"""
        # Project Manager Tab
        self.project_tab = ProjectManagerTab(self)
        self.tab_widget.addTab(self.project_tab, "📁 Project")
        
        # Metadata Extraction Tab
        self.metadata_tab = MetadataExtractionTab(self)
        self.tab_widget.addTab(self.metadata_tab, "📊 Metadata")
        
        # Flight Analysis Tab (Streamlined)
        self.flight_tab = StreamlinedFlightAnalysisTab(self)
        self.tab_widget.addTab(self.flight_tab, "✈️ Flight Analysis")
        
        # Feature Matching Tab
        self.feature_tab = FeatureMatchingTab(self)
        self.tab_widget.addTab(self.feature_tab, "🔍 Feature Matching")
        
        # Bundle Adjustment Tab
        self.bundle_tab = BundleAdjustmentTab(self)
        self.tab_widget.addTab(self.bundle_tab, "📐 Bundle Adjustment")
        
        # Dense Reconstruction Tab
        self.dense_tab = DenseReconstructionTab(self)
        self.tab_widget.addTab(self.dense_tab, "🏔️ Dense Reconstruction")
        
        # Connect tab signals
        self.connect_tab_signals()
        
    def connect_tab_signals(self):
        """Connect signals between tabs for workflow coordination"""
        # Metadata -> Flight Analysis
        self.metadata_tab.processing_completed.connect(
            self.flight_tab.on_metadata_available
        )
        
        # Metadata -> Feature Matching
        self.metadata_tab.processing_completed.connect(
            self.feature_tab.on_metadata_available
        )
        
        # Feature Matching -> Bundle Adjustment
        self.feature_tab.processing_completed.connect(
            self.bundle_tab.on_features_available
        )
        
        # Bundle Adjustment -> Dense Reconstruction
        self.bundle_tab.processing_completed.connect(
            self.dense_tab.on_bundle_adjustment_available
        )
        
        # Project loaded -> Load settings on all tabs
        self.project_tab.project_loaded.connect(self.on_project_loaded)
        
        # Connect logging signals from all tabs
        for i in range(self.tab_widget.count()):
            tab = self.tab_widget.widget(i)
            if hasattr(tab, 'log_message'):
                tab.log_message.connect(self.add_log_message)
            if hasattr(tab, 'progress_updated'):
                tab.progress_updated.connect(self.update_progress)
    
    def create_log_panel(self):
        """Create the logging and progress panel"""
        log_frame = QFrame()
        log_frame.setFrameStyle(QFrame.StyledPanel)
        log_layout = QVBoxLayout(log_frame)
        
        # Log header
        log_header = QLabel("Processing Log")
        log_header.setFont(QFont("Arial", 10, QFont.Bold))
        log_layout.addWidget(log_header)
        
        # Progress bar
        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        log_layout.addWidget(self.progress_bar)
        
        # Log text area
        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)
        self.log_text.setMinimumWidth(280)
        self.log_text.setMaximumWidth(350)
        self.log_text.setFont(QFont("Monaco", 8))
        log_layout.addWidget(self.log_text)
        
        # Add welcome message
        self.add_log_message("DroneDEM Processing Suite initialized")
        self.add_log_message("Ready to process drone imagery for DEM generation")
        
        return log_frame
    
    def setup_menu_bar(self):
        """Setup the application menu bar"""
        menubar = self.menuBar()
        
        # File menu
        file_menu = menubar.addMenu("File")
        
        new_project_action = QAction("New Project", self)
        new_project_action.setShortcut("Ctrl+N")
        new_project_action.triggered.connect(self.project_tab.new_project)
        file_menu.addAction(new_project_action)
        
        open_project_action = QAction("Open Project", self)
        open_project_action.setShortcut("Ctrl+O")
        open_project_action.triggered.connect(self.project_tab.open_project)
        file_menu.addAction(open_project_action)
        
        file_menu.addSeparator()
        
        exit_action = QAction("Exit", self)
        exit_action.setShortcut("Ctrl+Q")
        exit_action.triggered.connect(self.close)
        file_menu.addAction(exit_action)
        
        # Tools menu
        tools_menu = menubar.addMenu("Tools")
        
        clear_log_action = QAction("Clear Log", self)
        clear_log_action.triggered.connect(self.clear_log)
        tools_menu.addAction(clear_log_action)
        
        settings_action = QAction("Settings", self)
        settings_action.triggered.connect(self.show_settings)
        tools_menu.addAction(settings_action)
        
        # Help menu
        help_menu = menubar.addMenu("Help")
        
        about_action = QAction("About", self)
        about_action.triggered.connect(self.show_about)
        help_menu.addAction(about_action)
    
    def setup_status_bar(self):
        """Setup the status bar"""
        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        
        # Status label
        self.status_label = QLabel("Ready")
        self.status_bar.addWidget(self.status_label)
        
        # Project label
        self.project_label = QLabel("No project loaded")
        self.status_bar.addPermanentWidget(self.project_label)
    
    def apply_styling(self):
        """Apply custom styling to the application"""
        self.setStyleSheet("""
            QMainWindow {
                background-color: #f0f0f0;
            }
            QTabWidget::pane {
                border: 1px solid #c0c0c0;
                background-color: white;
            }
            QTabWidget::tab-bar {
                alignment: left;
            }
            QTabBar::tab {
                background-color: #e0e0e0;
                border: 1px solid #c0c0c0;
                padding: 8px 16px;
                margin-right: 2px;
            }
            QTabBar::tab:selected {
                background-color: white;
                border-bottom: 1px solid white;
            }
            QTabBar::tab:hover {
                background-color: #f0f0f0;
            }
            QFrame {
                background-color: white;
            }
            QTextEdit {
                border: 1px solid #c0c0c0;
                background-color: #fafafa;
            }
            QProgressBar {
                border: 1px solid #c0c0c0;
                border-radius: 3px;
                text-align: center;
            }
            QProgressBar::chunk {
                background-color: #4CAF50;
                border-radius: 2px;
            }
        """)
    
    def add_log_message(self, message):
        """Add a message to the processing log"""
        from datetime import datetime
        timestamp = datetime.now().strftime("%H:%M:%S")
        formatted_message = f"[{timestamp}] {message}"
        
        self.log_text.append(formatted_message)
        self.processing_log.append(formatted_message)
        
        # Auto-scroll to bottom
        scrollbar = self.log_text.verticalScrollBar()
        scrollbar.setValue(scrollbar.maximum())
    
    def update_progress(self, value, message=""):
        """Update the progress bar"""
        if value >= 0:
            self.progress_bar.setVisible(True)
            self.progress_bar.setValue(value)
            if message:
                self.status_label.setText(message)
        else:
            self.progress_bar.setVisible(False)
            self.status_label.setText("Ready")
    
    def clear_log(self):
        """Clear the processing log"""
        self.log_text.clear()
        self.processing_log.clear()
        self.add_log_message("Log cleared")
    
    def show_settings(self):
        """Show application settings dialog"""
        from gui_dialogs.settings_dialog import SettingsDialog
        dialog = SettingsDialog(self)
        dialog.exec()
    
    def show_about(self):
        """Show about dialog"""
        from PySide6.QtWidgets import QMessageBox
        QMessageBox.about(self, "About DroneDEM", 
                         "DroneDEM Processing Suite v1.0\n\n"
                         "A comprehensive tool for processing drone imagery\n"
                         "to generate Digital Elevation Models (DEMs)\n\n"
                         "Features:\n"
                         "• Metadata extraction from DNG files\n"
                         "• Feature detection and matching\n"
                         "• Bundle adjustment optimization\n"
                         "• Dense point cloud reconstruction\n"
                         "• Flight path analysis and visualization")
    
    def set_project_path(self, path):
        """Set the current project path"""
        self.current_project_path = path
        if path:
            self.project_label.setText(f"Project: {Path(path).name}")
            self.add_log_message(f"Project loaded: {path}")
        else:
            self.project_label.setText("No project loaded")
    
    def on_project_loaded(self, project_path):
        """Called when a project is loaded - refresh all tab settings"""
        self.add_log_message("Loading project settings across all tabs...")
        
        # Load project settings on all tabs that have the method
        tabs_with_settings = [
            self.metadata_tab,
            self.flight_tab, 
            self.feature_tab,
            self.bundle_tab,
            self.dense_tab
        ]
        
        for tab in tabs_with_settings:
            if hasattr(tab, 'load_project_settings'):
                try:
                    tab.load_project_settings()
                    self.add_log_message(f"✅ Loaded settings for {tab.__class__.__name__}")
                except Exception as e:
                    self.add_log_message(f"⚠️ Error loading settings for {tab.__class__.__name__}: {str(e)}")
        
        self.add_log_message("Project settings loaded - tabs will use saved image directory automatically")
    
    def load_settings(self):
        """Load application settings"""
        # Restore window geometry
        geometry = self.settings.value("geometry")
        if geometry:
            self.restoreGeometry(geometry)
        
        # Restore last project
        last_project = self.settings.value("last_project")
        if last_project and Path(last_project).exists():
            self.project_tab.load_project(last_project)
    
    def save_settings(self):
        """Save application settings"""
        self.settings.setValue("geometry", self.saveGeometry())
        if self.current_project_path:
            self.settings.setValue("last_project", self.current_project_path)
    
    def closeEvent(self, event):
        """Handle application close event"""
        self.save_settings()
        event.accept()


def main():
    """Main application entry point"""
    app = QApplication(sys.argv)
    
    # Set application properties
    app.setApplicationName("DroneDEM")
    app.setApplicationVersion("1.0")
    app.setOrganizationName("DroneDEM Suite")
    
    # Create and show main window
    window = DroneDEMMainWindow()
    window.show()
    
    # Start event loop
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
