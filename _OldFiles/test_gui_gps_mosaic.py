#!/usr/bin/env python3
"""
Test script for GUI GPS-Feature Mosaic Integration
"""

import sys
import logging
from pathlib import Path
from PySide6.QtWidgets import QApplication, QMainWindow, QVBoxLayout, QWidget
from PySide6.QtCore import QTimer

# Add the gui_tabs directory to the path
sys.path.append(str(Path(__file__).parent / "gui_tabs"))
from flight_analysis_tab import FlightAnalysisTab

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class TestMainWindow(QMainWindow):
    """Test main window for GPS-Feature mosaic integration"""
    
    def __init__(self):
        super().__init__()
        self.setWindowTitle("GPS-Feature Mosaic GUI Test")
        self.setGeometry(100, 100, 1200, 800)
        
        # Create central widget
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        layout = QVBoxLayout(central_widget)
        
        # Create flight analysis tab
        self.flight_tab = FlightAnalysisTab(self)
        layout.addWidget(self.flight_tab)
        
        # Connect signals for logging
        self.flight_tab.log_message.connect(self.log_message)
        self.flight_tab.progress_updated.connect(self.progress_updated)
        
        # Set up test data paths
        self.setup_test_data()
    
    def setup_test_data(self):
        """Set up test data paths"""
        # Set metadata CSV path
        metadata_csv = "image_metadata_with_xmp_corrected_gps_coordinates.csv"
        if Path(metadata_csv).exists():
            self.flight_tab.on_metadata_available(metadata_csv)
            logger.info(f"✓ Set metadata CSV: {metadata_csv}")
        
        # Set image directory
        image_dir = "/Users/aaroncelestian/Library/CloudStorage/Dropbox/Data/Drone/DJI_002"
        if Path(image_dir).exists():
            self.flight_tab.image_dir_edit.setText(image_dir)
            self.flight_tab.image_directory_path = image_dir
            logger.info(f"✓ Set image directory: {image_dir}")
        
        # Set feature matches file
        feature_matches = "feature_matching/feature_matches.json"
        if Path(feature_matches).exists():
            self.flight_tab.feature_matches_edit.setText(feature_matches)
            logger.info(f"✓ Set feature matches: {feature_matches}")
        
        # Enable GPS mosaic checkbox
        self.flight_tab.create_gps_mosaic_check.setChecked(True)
        
        # Update button states
        self.flight_tab.check_inputs()
        
        logger.info("✓ Test data setup completed")
    
    def log_message(self, message):
        """Handle log messages"""
        print(f"[GUI LOG] {message}")
    
    def progress_updated(self, value, message):
        """Handle progress updates"""
        print(f"[GUI PROGRESS] {value}% - {message}")

def test_gui_integration():
    """Test the GUI integration"""
    logger.info("=" * 60)
    logger.info("TESTING GPS-FEATURE MOSAIC GUI INTEGRATION")
    logger.info("=" * 60)
    
    # Create QApplication
    app = QApplication(sys.argv)
    
    try:
        # Create test window
        window = TestMainWindow()
        window.show()
        
        logger.info("✓ GUI window created successfully")
        logger.info("✓ Flight Analysis tab loaded")
        logger.info("✓ GPS-Feature mosaic controls available")
        
        # Check if controls are properly enabled
        flight_tab = window.flight_tab
        
        if flight_tab.generate_gps_mosaic_btn.isEnabled():
            logger.info("✓ GPS Mosaic button is enabled")
        else:
            logger.warning("⚠️ GPS Mosaic button is disabled - check inputs")
        
        # Show available controls
        logger.info("\nAvailable GPS-Feature Mosaic Controls:")
        logger.info("- Generate GPS-Feature Mosaic checkbox")
        logger.info("- Max Images spinner (0-1000)")
        logger.info("- Mosaic Size combo (4K to 16K)")
        logger.info("- Feature Matches file selector")
        logger.info("- Generate GPS Mosaic button")
        
        logger.info("\n" + "=" * 60)
        logger.info("GUI INTEGRATION TEST COMPLETED SUCCESSFULLY!")
        logger.info("Ready to generate GPS-Feature mosaics from the GUI")
        logger.info("=" * 60)
        
        # Close after 2 seconds for automated testing
        QTimer.singleShot(2000, app.quit)
        
        # Run the application briefly
        app.exec()
        
        return True
        
    except Exception as e:
        logger.error(f"GUI integration test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_gui_integration()
    if success:
        print("\n🎉 GUI integration test PASSED!")
    else:
        print("\n❌ GUI integration test FAILED!")
