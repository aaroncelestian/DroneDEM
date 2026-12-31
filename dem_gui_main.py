#!/usr/bin/env python3
"""
DroneDEM GUI - Main Application
A comprehensive GUI workflow for drone photogrammetry and DEM generation
"""

import sys
import os
from pathlib import Path


def _reexec_project_venv():
    """Use the project environment when the GUI is started with another Python."""
    if os.name == "nt":
        venv_python = Path(__file__).resolve().parent / ".venv" / "Scripts" / "python.exe"
    else:
        venv_python = Path(__file__).resolve().parent / ".venv" / "bin" / "python"
    if not venv_python.exists():
        return
    venv_root = Path(__file__).resolve().parent / ".venv"
    if Path(sys.prefix).resolve() == venv_root.resolve():
        return
    os.execv(str(venv_python), [str(venv_python), *sys.argv])


_reexec_project_venv()

from PySide6.QtWidgets import (QApplication, QMainWindow, QTabWidget, QVBoxLayout, 
                               QHBoxLayout, QWidget, QLabel, QProgressBar, QTextEdit,
                               QMenuBar, QStatusBar, QSplitter, QFrame, QMessageBox,
                               QPushButton)
from PySide6.QtCore import Qt, QThread, QTimer, Signal, QSettings
from PySide6.QtGui import QIcon, QFont, QPixmap, QAction
from flythrough_gl import prepare_app_format
from gui_support import apply_button_style

# Import our custom tab widgets
from gui_tabs.project_manager_tab import ProjectManagerTab
from gui_tabs.metadata_tab import MetadataExtractionTab
from gui_tabs.streamlined_flight_analysis_tab import StreamlinedFlightAnalysisTab
from gui_tabs.reconstruction_tab import ReconstructionTab
from gui_tabs.maps_tab import MapsTab
from gui_tabs.flythrough_tab import FlythroughTab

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
        self.setWindowTitle("DroneDEM")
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
        self.log_panel = log_panel
        # The Fly-through tab starts with the log hidden to give the 3D views more room.
        self.log_shown = {"fly": False, "other": True}
        
        # Add to splitter
        splitter.addWidget(self.tab_widget)
        splitter.addWidget(log_panel)
        splitter.setSizes([900, 300])  # Give more space to main content
        
        # Apply styling
        self.apply_styling()
        
    def init_tabs(self):
        """Initialize all processing tabs"""
        self.project_tab = ProjectManagerTab(self)
        self.tab_widget.addTab(self.project_tab, "1  Project")

        self.metadata_tab = MetadataExtractionTab(self)
        self.tab_widget.addTab(self.metadata_tab, "2  Images")

        self.flight_tab = StreamlinedFlightAnalysisTab(self)
        self.tab_widget.addTab(self.flight_tab, "3  Flight")

        self.reconstruction_tab = ReconstructionTab(self)
        self.tab_widget.addTab(self.reconstruction_tab, "4  Build")

        self.maps_tab = MapsTab(self)
        self.tab_widget.addTab(self.maps_tab, "5  Maps")

        self.fly_tab = FlythroughTab(self)
        self.tab_widget.addTab(self.fly_tab, "6  Fly-through")
        
        # Connect tab signals
        self.connect_tab_signals()
        
    def connect_tab_signals(self):
        """Connect signals between tabs for workflow coordination"""
        self.metadata_tab.processing_completed.connect(
            self.flight_tab.on_metadata_available
        )
        self.metadata_tab.processing_completed.connect(
            self.reconstruction_tab.on_metadata_available
        )
        self.reconstruction_tab.processing_completed.connect(
            self.maps_tab.show_run
        )
        self.reconstruction_tab.processing_completed.connect(
            self.fly_tab.show_run
        )
        self.reconstruction_tab.build_started.connect(self.maps_tab.watch_run)
        self.reconstruction_tab.products_updated.connect(self.maps_tab.refresh_live)
        self.reconstruction_tab.build_stopped.connect(self.maps_tab.stop_watch)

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
        log_header = QLabel("Processing log")
        log_header.setFont(QFont("Arial", 10, QFont.Bold))
        log_layout.addWidget(log_header)
        
        # Log text area
        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)
        self.log_text.setMinimumWidth(280)
        self.log_text.setMaximumWidth(350)
        self.log_text.setFont(QFont("Monaco", 8))
        log_layout.addWidget(self.log_text)
        
        # Add welcome message
        self.add_log_message("DroneDEM ready")
        self.add_log_message("Create a project, extract image metadata, then build the DEM")
        
        return log_frame
    
    def setup_menu_bar(self):
        """Setup the application menu bar"""
        menubar = self.menuBar()
        
        # File menu
        file_menu = menubar.addMenu("File")
        
        new_project_action = QAction("New project", self)
        new_project_action.setShortcut("Ctrl+N")
        new_project_action.triggered.connect(self.project_tab.new_project)
        file_menu.addAction(new_project_action)
        
        open_project_action = QAction("Open project", self)
        open_project_action.setShortcut("Ctrl+O")
        open_project_action.triggered.connect(self.project_tab.open_project)
        file_menu.addAction(open_project_action)
        
        file_menu.addSeparator()

        export_maps_action = QAction("Export maps", self)
        export_maps_action.setShortcut("Ctrl+E")
        export_maps_action.triggered.connect(self.export_maps)
        file_menu.addAction(export_maps_action)

        file_menu.addSeparator()
        
        exit_action = QAction("Exit", self)
        exit_action.setShortcut("Ctrl+Q")
        exit_action.triggered.connect(self.close)
        file_menu.addAction(exit_action)
        
        # Tools menu
        tools_menu = menubar.addMenu("Tools")
        
        self.log_action = QAction("Show log", self)
        self.log_action.setCheckable(True)
        self.log_action.setChecked(True)
        self.log_action.setShortcut("Ctrl+L")
        self.log_action.toggled.connect(self.toggle_log)
        tools_menu.addAction(self.log_action)

        clear_log_action = QAction("Clear log", self)
        clear_log_action.triggered.connect(self.clear_log)
        tools_menu.addAction(clear_log_action)
        
        settings_action = QAction("Settings", self)
        settings_action.triggered.connect(self.show_settings)
        tools_menu.addAction(settings_action)
        
        # Help menu
        help_menu = menubar.addMenu("Help")

        guide_action = QAction("User guide", self)
        guide_action.setShortcut("F1")
        guide_action.triggered.connect(self.show_user_guide)
        help_menu.addAction(guide_action)

        camera_help_action = QAction("Camera settings", self)
        camera_help_action.triggered.connect(self.show_camera_help)
        help_menu.addAction(camera_help_action)

        help_menu.addSeparator()

        update_action = QAction("Check for updates", self)
        update_action.triggered.connect(self.show_updates)
        help_menu.addAction(update_action)

        help_menu.addSeparator()
        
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

        # Progress lives here so it stays visible while the log is hidden.
        self.progress_bar = QProgressBar()
        self.progress_bar.setFixedSize(180, 16)
        self.progress_bar.setVisible(False)
        self.status_bar.addWidget(self.progress_bar)

        self.log_button = QPushButton()
        self.log_button.setObjectName("statusButton")
        self.log_button.clicked.connect(self.log_action.toggle)
        self.log_button.setToolTip("Show or hide the processing log")
        self.status_bar.addPermanentWidget(self.log_button)
        self.tab_widget.currentChanged.connect(self.sync_log)
        self.sync_log()
        
        # Project label
        self.project_label = QLabel("No project loaded")
        self.status_bar.addPermanentWidget(self.project_label)
    
    def apply_styling(self):
        """Apply custom styling to the application"""
        apply_button_style()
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
        max_entries = self.settings.value("general/max_log_entries", 1000, type=int)
        if len(self.processing_log) > max_entries:
            self.processing_log = self.processing_log[-max_entries:]
            self.log_text.setPlainText("\n".join(self.processing_log))
        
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
    
    def _log_key(self):
        return "fly" if self.tab_widget.currentWidget() is self.fly_tab else "other"

    def toggle_log(self, shown):
        """Show or hide the processing log for the current kind of tab."""
        self.log_shown[self._log_key()] = bool(shown)
        self.sync_log()

    def sync_log(self, *_):
        shown = self.log_shown[self._log_key()]
        self.log_panel.setVisible(shown)
        self.log_action.blockSignals(True)
        self.log_action.setChecked(shown)
        self.log_action.blockSignals(False)
        self.log_button.setText("Hide log" if shown else "Show log")

    def clear_log(self):
        """Clear the processing log"""
        self.log_text.clear()
        self.processing_log.clear()
        self.add_log_message("Log cleared")
    
    def export_maps(self):
        """Open the Maps tab export dialog for the current run."""
        self.tab_widget.setCurrentWidget(self.maps_tab)
        self.maps_tab.export_maps()

    def show_settings(self):
        """Show application settings dialog"""
        from gui_dialogs.settings_dialog import SettingsDialog
        dialog = SettingsDialog(self)
        if dialog.exec():
            self.apply_app_settings()
    
    def show_user_guide(self):
        from gui_dialogs.help_dialog import show_user_guide
        show_user_guide(self)

    def show_camera_help(self):
        from gui_dialogs.help_dialog import show_camera_help
        show_camera_help(self)

    def show_updates(self):
        from gui_dialogs.update_dialog import UpdateDialog
        dialog = UpdateDialog(self)
        dialog.quit_requested.connect(self.close)
        dialog.exec()

    def show_about(self):
        """Show about dialog"""
        from PySide6.QtWidgets import QMessageBox
        from version import VERSION
        QMessageBox.about(
            self, "About DroneDEM",
            f"DroneDEM {VERSION}\n\n"
            "Turn drone images into a surface model, bare-ground model and ortho.\n\n"
            "Workflow:\n"
            "1. Create a project and choose the image folder\n"
            "2. Extract GPS and camera metadata\n"
            "3. Check the flight path\n"
            "4. Build the DEM and ortho\n"
            "5. Review maps and make relief products\n"
            "6. Place fly-through shots and make a movie\n\n"
            "This application uses COLMAP and OpenMVS. OpenMVS is licensed under AGPLv3.")
    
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
            self.reconstruction_tab,
            self.maps_tab,
            self.fly_tab,
        ]
        
        for tab in tabs_with_settings:
            if hasattr(tab, 'load_project_settings'):
                try:
                    tab.load_project_settings()
                    self.add_log_message(f"Loaded settings for {tab.__class__.__name__}")
                except Exception as e:
                    self.add_log_message(f"Error loading settings for {tab.__class__.__name__}: {str(e)}")
        
        self.add_log_message("Project settings loaded - tabs will use saved image directory automatically")
    
    def load_settings(self):
        """Load application settings"""
        # Restore window geometry
        geometry = self.settings.value("geometry")
        if geometry:
            self.restoreGeometry(geometry)
        
        self.apply_app_settings()
        last_project = self.settings.value("last_project")
        if (self.settings.value("general/auto_load", True, type=bool)
                and last_project and Path(last_project).exists()):
            self.project_tab.load_project(last_project)

    def apply_app_settings(self):
        """Push saved settings into the tabs and reconstruction engine."""
        openmvs = str(self.settings.value("tools/openmvs_path", "") or "").strip()
        if openmvs:
            os.environ["DRONEDEM_OPENMVS"] = openmvs
        elif "DRONEDEM_OPENMVS" in os.environ and not os.environ.get("DRONEDEM_OPENMVS_LOCKED"):
            # Keep a path set by the standalone launcher.
            pass
        if hasattr(self, "reconstruction_tab"):
            self.reconstruction_tab.apply_app_defaults()
            self.reconstruction_tab.refresh_engine()
    
    def save_settings(self):
        """Save application settings"""
        self.settings.setValue("geometry", self.saveGeometry())
        if self.current_project_path:
            self.settings.setValue("last_project", self.current_project_path)
    
    def closeEvent(self, event):
        """Handle application close event"""
        if self.settings.value("general/confirm_close", False, type=bool):
            reply = QMessageBox.question(
                self, "Close DroneDEM", "Close DroneDEM?",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
            if reply != QMessageBox.Yes:
                event.ignore()
                return
        self.reconstruction_tab.shutdown()
        self.maps_tab.shutdown()
        self.fly_tab.shutdown()
        self.save_settings()
        event.accept()


def main():
    """Main application entry point"""
    prepare_app_format()
    app = QApplication(sys.argv)
    
    # The app's styling uses light backgrounds, so keep text dark when macOS is in dark mode
    app.styleHints().setColorScheme(Qt.ColorScheme.Light)
    
    # Set application properties
    from version import VERSION
    app.setApplicationName("DroneDEM")
    app.setApplicationVersion(VERSION)
    app.setOrganizationName("DroneDEM Suite")
    icon_path = Path(__file__).parent / "assets" / "drone_icon.png"
    if icon_path.exists():
        app.setWindowIcon(QIcon(str(icon_path)))
    
    # Create and show main window
    window = DroneDEMMainWindow()
    window.show()
    
    # Start event loop
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
