#!/usr/bin/env python3
"""
Interactive Bucket Selection Dialog
Allows users to manually select bucket locations in drone images for GSD calibration
"""

import sys
from pathlib import Path
from PySide6.QtWidgets import (QDialog, QVBoxLayout, QHBoxLayout, QLabel, 
                               QPushButton, QScrollArea, QMessageBox, QFrame,
                               QSpinBox, QDoubleSpinBox, QGroupBox, QGridLayout,
                               QSlider, QScrollBar)
from PySide6.QtCore import Qt, Signal, QPoint, QRect, QSize
from PySide6.QtGui import QPixmap, QPainter, QPen, QColor, QFont, QMouseEvent, QImage

try:
    from PIL import Image
    import numpy as np
    import cv2
    import rawpy
    PIL_AVAILABLE = True
    RAWPY_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False
    RAWPY_AVAILABLE = False

class InteractiveImageLabel(QLabel):
    """Interactive image label that allows drawing circles for bucket selection"""
    
    bucket_selected = Signal(QPoint, int)  # center point, radius
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(1000, 700)  # Larger minimum size
        self.setAlignment(Qt.AlignCenter)
        self.setStyleSheet("border: 2px solid #ccc; background-color: #f9f9f9;")
        
        # Drawing state
        self.drawing = False
        self.start_point = QPoint()
        self.current_point = QPoint()
        self.circles = []  # List of (center, radius) tuples
        self.max_circles = 10
        
        # Image properties
        self.original_pixmap = None
        self.scale_factor = 1.0
        self.image_offset = QPoint(0, 0)
        self.zoom_factor = 1.0
        self.min_zoom = 0.1
        self.max_zoom = 5.0
        self.pan_offset = QPoint(0, 0)  # For manual panning
        
    def set_image(self, image_path):
        """Load and display an image at full resolution"""
        try:
            if not PIL_AVAILABLE:
                QMessageBox.warning(self, "Missing Dependencies", 
                                  "PIL/Pillow is required for image processing")
                return False
                
            print(f"Loading image: {image_path}")
            
            # Check if this is a DNG file that needs rawpy processing
            if str(image_path).lower().endswith('.dng') and RAWPY_AVAILABLE:
                print("Loading DNG file with rawpy for full resolution")
                
                # Use rawpy to load full-resolution DNG data
                with rawpy.imread(str(image_path)) as raw:
                    # Process the raw data to RGB
                    rgb_array = raw.postprocess()
                    print(f"Raw DNG image shape: {rgb_array.shape}")
                    
                    # Convert numpy array to PIL Image
                    pil_image = Image.fromarray(rgb_array)
                    
            else:
                # Load regular image files with PIL
                pil_image = Image.open(image_path)
                print(f"PIL image size: {pil_image.size}")
                
                # Convert to RGB if necessary
                if pil_image.mode != 'RGB':
                    pil_image = pil_image.convert('RGB')
            
            print(f"Final image size: {pil_image.size}")
            
            # Convert PIL to numpy array
            img_array = np.array(pil_image)
            print(f"Image array shape: {img_array.shape}")
            
            # Convert PIL image to QPixmap using QImage
            height, width, channel = img_array.shape
            bytes_per_line = 3 * width
            
            # Ensure data is contiguous for QImage
            img_array = np.ascontiguousarray(img_array)
            
            # Create QImage first, then convert to QPixmap
            q_image_obj = QImage(img_array.data, width, height, bytes_per_line, QImage.Format_RGB888)
            q_image = QPixmap.fromImage(q_image_obj)
            
            if q_image.isNull():
                QMessageBox.warning(self, "Image Error", "Could not load the image file at full resolution")
                return False
            
            print(f"Final QPixmap size: {q_image.size().width()}x{q_image.size().height()}")
            
            self.original_pixmap = q_image
            self.scale_image_to_fit()
            self.circles.clear()
            return True
            
        except Exception as e:
            QMessageBox.warning(self, "Image Loading Error", f"Error loading image: {str(e)}")
            return False
    
    def scale_image_to_fit(self):
        """Set image display size - always use original resolution unless zoomed"""
        if not self.original_pixmap:
            return
            
        # Always start with original image size - no automatic fitting
        pixmap_size = self.original_pixmap.size()
        
        if abs(self.zoom_factor - 1.0) < 0.01:
            # At 100% zoom, use exact original size
            self.resize(pixmap_size)
            self.scale_factor = 1.0
        else:
            # For other zoom levels, scale from original size
            scaled_width = int(pixmap_size.width() * self.zoom_factor)
            scaled_height = int(pixmap_size.height() * self.zoom_factor)
            self.resize(scaled_width, scaled_height)
            self.scale_factor = self.zoom_factor
        
        self.update_display()
    
    def update_display(self):
        """Update the displayed image with circles - always use original pixmap at full resolution"""
        if not self.original_pixmap:
            return
            
        # Always use original pixmap - never scale it down
        display_pixmap = self.original_pixmap.copy()
        
        # Draw circles on the original resolution pixmap
        painter = QPainter(display_pixmap)
        painter.setRenderHint(QPainter.Antialiasing)
        
        # Draw existing circles at original image coordinates
        painter.setPen(QPen(QColor(255, 0, 0), 3, Qt.SolidLine))
        for i, (center, radius) in enumerate(self.circles):
            painter.drawEllipse(center, radius, radius)
            
            # Draw circle number
            painter.setFont(QFont("Arial", 12, QFont.Bold))
            painter.setPen(QPen(QColor(255, 255, 255), 2))
            painter.drawText(center.x() - 6, center.y() + 4, str(i + 1))
            painter.setPen(QPen(QColor(255, 0, 0), 1))
            painter.drawText(center.x() - 6, center.y() + 4, str(i + 1))
        
        # Draw current circle being drawn
        if self.drawing:
            painter.setPen(QPen(QColor(0, 255, 0), 2, Qt.DashLine))
            # Convert display coordinates to image coordinates
            image_start = self.display_to_image_coords(self.start_point)
            image_current = self.display_to_image_coords(self.current_point)
            radius = int(((image_current.x() - image_start.x()) ** 2 + 
                         (image_current.y() - image_start.y()) ** 2) ** 0.5)
            if radius > 5:
                painter.drawEllipse(image_start, radius, radius)
        
        painter.end()
        
        # Scale the final pixmap only for display if zoom != 100%
        if abs(self.scale_factor - 1.0) < 0.01:
            # 100% zoom - use original size
            self.setPixmap(display_pixmap)
        else:
            # Other zoom levels - scale for display only
            scaled_pixmap = display_pixmap.scaled(
                self.size(),
                Qt.KeepAspectRatio,
                Qt.SmoothTransformation
            )
            self.setPixmap(scaled_pixmap)
    
    def image_to_display_coords(self, image_point):
        """Convert image coordinates to display coordinates"""
        display_x = int(image_point.x() * self.scale_factor) + self.image_offset.x()
        display_y = int(image_point.y() * self.scale_factor) + self.image_offset.y()
        return QPoint(display_x, display_y)
    
    def display_to_image_coords(self, display_point):
        """Convert display coordinates to image coordinates"""
        image_x = int((display_point.x() - self.image_offset.x()) / self.scale_factor)
        image_y = int((display_point.y() - self.image_offset.y()) / self.scale_factor)
        return QPoint(image_x, image_y)
    
    def is_point_on_image(self, point):
        """Check if a point is within the image area"""
        if not self.original_pixmap:
            return False
            
        image_rect = QRect(
            self.image_offset,
            QSize(
                int(self.original_pixmap.width() * self.scale_factor),
                int(self.original_pixmap.height() * self.scale_factor)
            )
        )
        return image_rect.contains(point)
    
    def mousePressEvent(self, event: QMouseEvent):
        """Handle mouse press for starting circle drawing"""
        if event.button() == Qt.LeftButton and self.is_point_on_image(event.pos()):
            if len(self.circles) < self.max_circles:
                self.drawing = True
                self.start_point = event.pos()
                self.current_point = event.pos()
        elif event.button() == Qt.RightButton:
            # Right click to remove nearest circle
            self.remove_nearest_circle(event.pos())
    
    def mouseMoveEvent(self, event: QMouseEvent):
        """Handle mouse move for drawing circle"""
        if self.drawing:
            self.current_point = event.pos()
            self.update_display()
    
    def wheelEvent(self, event):
        """Handle mouse wheel for zooming"""
        if self.original_pixmap:
            # Get zoom delta
            delta = event.angleDelta().y()
            zoom_in = delta > 0
            
            # Update zoom factor
            zoom_step = 0.1
            if zoom_in:
                self.zoom_factor = min(self.zoom_factor + zoom_step, self.max_zoom)
            else:
                self.zoom_factor = max(self.zoom_factor - zoom_step, self.min_zoom)
            
            # Rescale and update display
            self.scale_image_to_fit()
    
    def mouseReleaseEvent(self, event: QMouseEvent):
        """Handle mouse release for completing circle"""
        if event.button() == Qt.LeftButton and self.drawing:
            self.drawing = False
            
            # Calculate radius
            radius = int(((self.current_point.x() - self.start_point.x()) ** 2 + 
                         (self.current_point.y() - self.start_point.y()) ** 2) ** 0.5)
            
            if radius > 10:  # Minimum radius threshold
                # Convert to image coordinates
                image_center = self.display_to_image_coords(self.start_point)
                image_radius = int(radius / self.scale_factor)
                
                self.circles.append((image_center, image_radius))
                self.bucket_selected.emit(image_center, image_radius)
                
            self.update_display()
    
    def remove_nearest_circle(self, point):
        """Remove the circle nearest to the given point"""
        if not self.circles:
            return
            
        min_distance = float('inf')
        nearest_index = -1
        
        for i, (center, radius) in enumerate(self.circles):
            display_center = self.image_to_display_coords(center)
            distance = ((point.x() - display_center.x()) ** 2 + 
                       (point.y() - display_center.y()) ** 2) ** 0.5
            
            if distance < min_distance:
                min_distance = distance
                nearest_index = i
        
        if nearest_index >= 0:
            self.circles.pop(nearest_index)
            self.update_display()
    
    def clear_circles(self):
        """Clear all drawn circles"""
        self.circles.clear()
        self.update_display()
    
    def get_bucket_selections(self):
        """Get list of bucket selections as (center, radius) in image coordinates"""
        return self.circles.copy()
    
    def resizeEvent(self, event):
        """Handle resize event"""
        super().resizeEvent(event)
        if self.original_pixmap:
            self.scale_image_to_fit()


class BucketSelectionDialog(QDialog):
    """Dialog for interactive bucket selection in drone images"""
    
    def __init__(self, image_path, parent=None):
        super().__init__(parent)
        self.image_path = Path(image_path)
        self.bucket_selections = []
        self.bucket_diameter_m = 0.3683  # Home Depot bucket height in meters
        
        self.init_ui()
        self.load_image()
    
    def init_ui(self):
        """Initialize the user interface"""
        self.setWindowTitle("Select Bucket Locations for GSD Calibration")
        self.setMinimumSize(1200, 900)  # Larger dialog size
        self.resize(1400, 1000)  # Default size
        self.setModal(True)
        
        layout = QVBoxLayout(self)
        
        # Instructions
        instructions = QLabel(
            "Instructions:\n"
            "• Left-click and drag to draw circles around Home Depot buckets\n"
            "• Right-click on a circle to remove it\n"
            "• Mouse wheel to zoom in/out for better precision\n"
            "• Select at least one bucket for GSD calibration\n"
            "• Ensure circles tightly fit around bucket tops"
        )
        instructions.setStyleSheet("background-color: #e8f4f8; padding: 10px; border-radius: 5px;")
        instructions.setWordWrap(True)
        layout.addWidget(instructions)
        
        # Settings group
        settings_group = QGroupBox("Bucket Parameters")
        settings_layout = QGridLayout(settings_group)
        
        settings_layout.addWidget(QLabel("Bucket Diameter (m):"), 0, 0)
        self.diameter_spin = QDoubleSpinBox()
        self.diameter_spin.setRange(0.1, 1.0)
        self.diameter_spin.setValue(self.bucket_diameter_m)
        self.diameter_spin.setDecimals(4)
        self.diameter_spin.setSingleStep(0.001)
        self.diameter_spin.setToolTip("Home Depot 5-gallon bucket height: 0.3683m")
        settings_layout.addWidget(self.diameter_spin, 0, 1)
        
        settings_layout.addWidget(QLabel("Max Buckets:"), 0, 2)
        self.max_buckets_spin = QSpinBox()
        self.max_buckets_spin.setRange(1, 20)
        self.max_buckets_spin.setValue(10)
        settings_layout.addWidget(self.max_buckets_spin, 0, 3)
        
        layout.addWidget(settings_group)
        
        # Zoom controls
        zoom_group = QGroupBox("Zoom & Pan Controls")
        zoom_layout = QHBoxLayout(zoom_group)
        
        zoom_layout.addWidget(QLabel("Zoom:"))
        self.zoom_slider = QSlider(Qt.Horizontal)
        self.zoom_slider.setRange(10, 500)  # 0.1x to 5.0x (multiplied by 100)
        self.zoom_slider.setValue(100)  # 1.0x default
        self.zoom_slider.setTickPosition(QSlider.TicksBelow)
        self.zoom_slider.setTickInterval(50)
        self.zoom_slider.valueChanged.connect(self.on_zoom_changed)
        zoom_layout.addWidget(self.zoom_slider)
        
        self.zoom_label = QLabel("100%")
        self.zoom_label.setMinimumWidth(50)
        zoom_layout.addWidget(self.zoom_label)
        
        # Reset zoom button
        reset_zoom_btn = QPushButton("Reset")
        reset_zoom_btn.clicked.connect(self.reset_zoom)
        zoom_layout.addWidget(reset_zoom_btn)
        
        layout.addWidget(zoom_group)
        
        # Image display area with scroll bars
        self.scroll_area = QScrollArea()
        self.scroll_area.setWidgetResizable(False)  # Critical: Don't auto-resize widget
        self.scroll_area.setMinimumHeight(600)
        self.scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOn)
        self.scroll_area.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOn)
        # Remove alignment to prevent centering/scaling
        self.scroll_area.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        
        self.image_label = InteractiveImageLabel()
        self.image_label.bucket_selected.connect(self.on_bucket_selected)
        self.scroll_area.setWidget(self.image_label)
        
        layout.addWidget(self.scroll_area)
        
        # Status label
        self.status_label = QLabel("Load an image to begin bucket selection")
        self.status_label.setStyleSheet("color: #666; font-style: italic;")
        layout.addWidget(self.status_label)
        
        # Buttons
        button_layout = QHBoxLayout()
        
        self.clear_btn = QPushButton("Clear All")
        self.clear_btn.clicked.connect(self.clear_selections)
        button_layout.addWidget(self.clear_btn)
        
        button_layout.addStretch()
        
        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.clicked.connect(self.reject)
        button_layout.addWidget(self.cancel_btn)
        
        self.ok_btn = QPushButton("Calculate GSD")
        self.ok_btn.clicked.connect(self.accept)
        self.ok_btn.setEnabled(False)
        self.ok_btn.setStyleSheet("QPushButton { background-color: #4CAF50; color: white; font-weight: bold; }")
        button_layout.addWidget(self.ok_btn)
        
        layout.addLayout(button_layout)
        
        # Connect settings changes
        self.diameter_spin.valueChanged.connect(self.update_bucket_diameter)
        self.max_buckets_spin.valueChanged.connect(self.update_max_buckets)
    
    def on_zoom_changed(self, value):
        """Handle zoom slider changes"""
        self.image_label.zoom_factor = value / 100.0  # Convert to decimal
        self.zoom_label.setText(f"{value}%")
        self.image_label.scale_image_to_fit()
        
        # Update scroll area to show scroll bars when needed
        self.scroll_area.setWidgetResizable(False)
    
    def reset_zoom(self):
        """Reset zoom to 100%"""
        self.zoom_slider.setValue(100)
        self.image_label.pan_offset = QPoint(0, 0)  # Reset pan as well
        self.image_label.scale_image_to_fit()
    
    def load_image(self):
        """Load the image for bucket selection"""
        if self.image_label.set_image(self.image_path):
            self.status_label.setText(f"Image loaded: {self.image_path.name}")
        else:
            self.status_label.setText("Failed to load image")
    
    def on_bucket_selected(self, center, radius):
        """Handle bucket selection"""
        self.update_status()
    
    def update_status(self):
        """Update status label and button state"""
        bucket_count = len(self.image_label.get_bucket_selections())
        
        if bucket_count == 0:
            self.status_label.setText("No buckets selected. Click and drag to select bucket locations.")
            self.ok_btn.setEnabled(False)
        elif bucket_count == 1:
            self.status_label.setText("1 bucket selected. You can add more or proceed with calculation.")
            self.ok_btn.setEnabled(True)
        else:
            self.status_label.setText(f"{bucket_count} buckets selected. Ready for GSD calculation.")
            self.ok_btn.setEnabled(True)
    
    def clear_selections(self):
        """Clear all bucket selections"""
        self.image_label.clear_circles()
        self.update_status()
    
    def update_bucket_diameter(self, value):
        """Update bucket diameter parameter"""
        self.bucket_diameter_m = value
    
    def update_max_buckets(self, value):
        """Update maximum number of buckets"""
        self.image_label.max_circles = value
    
    def get_bucket_data(self):
        """Get bucket selection data for GSD calculation"""
        selections = self.image_label.get_bucket_selections()
        
        bucket_data = []
        for center, radius in selections:
            bucket_data.append({
                'center_x': center.x(),
                'center_y': center.y(),
                'radius_px': radius,
                'diameter_px': radius * 2,
                'diameter_m': self.bucket_diameter_m
            })
        
        return bucket_data
    
    def calculate_gsd_from_selections(self):
        """Calculate GSD from manual bucket selections"""
        bucket_data = self.get_bucket_data()
        
        if not bucket_data:
            return None
        
        # Calculate GSD for each bucket
        gsd_values = []
        for bucket in bucket_data:
            # GSD = real_world_size / pixel_size
            gsd = bucket['diameter_m'] / bucket['diameter_px']
            gsd_values.append(gsd)
        
        # Return median GSD for robustness
        gsd_values.sort()
        n = len(gsd_values)
        if n % 2 == 0:
            median_gsd = (gsd_values[n//2 - 1] + gsd_values[n//2]) / 2
        else:
            median_gsd = gsd_values[n//2]
        
        return {
            'bucket_count': len(bucket_data),
            'bucket_data': bucket_data,
            'gsd_values': gsd_values,
            'median_gsd': median_gsd,
            'validation_successful': True
        }


def test_bucket_selection_dialog():
    """Test function for the bucket selection dialog"""
    from PySide6.QtWidgets import QApplication
    import sys
    
    app = QApplication(sys.argv)
    
    # Test with a sample image path
    test_image = "/Users/aaroncelestian/Library/CloudStorage/Dropbox/Python/DroneDEM/assets/DJI_20250910081136_0057_D.DNG"
    
    dialog = BucketSelectionDialog(test_image)
    if dialog.exec() == QDialog.Accepted:
        bucket_data = dialog.get_bucket_data()
        gsd_result = dialog.calculate_gsd_from_selections()
        print(f"Selected {len(bucket_data)} buckets")
        if gsd_result:
            print(f"Calculated GSD: {gsd_result['median_gsd']:.6f} m/px")
    
    sys.exit(app.exec())


if __name__ == "__main__":
    test_bucket_selection_dialog()
