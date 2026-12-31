#!/usr/bin/env python3
"""
New project Dialog - Create new DroneDEM projects
"""

from pathlib import Path
from PySide6.QtWidgets import (QDialog, QVBoxLayout, QHBoxLayout, QLabel, 
                               QPushButton, QLineEdit, QTextEdit, QFileDialog,
                               QFormLayout, QDialogButtonBox, QMessageBox)
from PySide6.QtCore import Qt, QSettings
from PySide6.QtGui import QFont

from gui_support import match_fields, make_primary

class NewProjectDialog(QDialog):
    """Dialog for creating new projects"""
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("New project")
        self.setModal(True)
        self.setMinimumSize(500, 400)
        
        self.init_ui()
    
    def init_ui(self):
        """Initialize the user interface"""
        layout = QVBoxLayout(self)
        
        # Header
        header_label = QLabel("Create new DroneDEM project")
        header_label.setFont(QFont("Arial", 14, QFont.Bold))
        header_label.setAlignment(Qt.AlignCenter)
        layout.addWidget(header_label)
        
        # Form layout
        form_layout = QFormLayout()
        form_layout.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        form_layout.setVerticalSpacing(10)
        form_layout.setLabelAlignment(Qt.AlignRight | Qt.AlignVCenter)
        
        # Project name
        self.name_edit = QLineEdit()
        self.name_edit.setPlaceholderText("Enter project name...")
        form_layout.addRow("Project name:", self.name_edit)
        
        # Project location
        location_layout = QHBoxLayout()
        location_layout.setContentsMargins(0, 0, 0, 0)
        self.location_edit = QLineEdit()
        self.location_edit.setPlaceholderText("Select project location...")
        default_dir = QSettings("DroneDEM", "MainApp").value(
            "paths/default_project_dir", str(Path.home() / "DroneDEM_Projects"))
        if default_dir:
            self.location_edit.setText(str(default_dir))
        location_layout.addWidget(self.location_edit)
        
        browse_btn = QPushButton("Browse")
        browse_btn.clicked.connect(self.browse_location)
        location_layout.addWidget(browse_btn)
        
        form_layout.addRow("Location:", location_layout)
        
        # Image directory
        image_layout = QHBoxLayout()
        image_layout.setContentsMargins(0, 0, 0, 0)
        self.image_dir_edit = QLineEdit()
        self.image_dir_edit.setPlaceholderText("Select directory containing drone images...")
        image_layout.addWidget(self.image_dir_edit)
        
        browse_images_btn = QPushButton("Browse")
        browse_images_btn.clicked.connect(self.browse_images)
        image_layout.addWidget(browse_images_btn)
        
        form_layout.addRow("Image directory:", image_layout)
        
        layout.addLayout(form_layout)
        match_fields(self.name_edit, self.location_edit, self.image_dir_edit,
                     browse_btn, browse_images_btn)
        
        # Description
        layout.addWidget(QLabel("Description:"))
        self.description_edit = QTextEdit()
        self.description_edit.setMaximumHeight(100)
        self.description_edit.setPlaceholderText("Enter project description (optional)...")
        layout.addWidget(self.description_edit)
        
        # Buttons
        button_box = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        make_primary(button_box.button(QDialogButtonBox.Ok))
        button_box.accepted.connect(self.accept)
        button_box.rejected.connect(self.reject)
        layout.addWidget(button_box)
        
        # Connect validation
        self.name_edit.textChanged.connect(self.validate_input)
        self.location_edit.textChanged.connect(self.validate_input)
        
        # Initial validation
        self.validate_input()
    
    def browse_location(self):
        """Browse for project location"""
        directory = QFileDialog.getExistingDirectory(
            self, "Select project location"
        )
        if directory:
            self.location_edit.setText(directory)
    
    def browse_images(self):
        """Browse for image directory"""
        directory = QFileDialog.getExistingDirectory(
            self, "Select image directory"
        )
        if directory:
            self.image_dir_edit.setText(directory)
            
            # Count DNG files and show info
            from photo_files import find_photos
            photos = find_photos(directory)
            if photos:
                QMessageBox.information(self, "Images found",
                                      f"Found {len(photos)} images in the selected directory.")
            else:
                QMessageBox.warning(self, "No images",
                                  "No drone images found in the selected directory.")
    
    def validate_input(self):
        """Validate user input"""
        name = self.name_edit.text().strip()
        location = self.location_edit.text().strip()
        
        # Enable OK button only if required fields are filled
        ok_button = self.findChild(QDialogButtonBox).button(QDialogButtonBox.Ok)
        ok_button.setEnabled(bool(name and location))
    
    def accept(self):
        """Handle dialog acceptance"""
        # Validate inputs
        name = self.name_edit.text().strip()
        location = self.location_edit.text().strip()
        
        if not name:
            QMessageBox.warning(self, "Validation error", "Please enter a project name.")
            return
        
        if not location:
            QMessageBox.warning(self, "Validation error", "Please select a project location.")
            return
        
        # Check if project directory already exists
        project_path = Path(location) / name
        if project_path.exists():
            reply = QMessageBox.question(
                self, "Directory exists", 
                f"Directory '{project_path}' already exists. Continue anyway?",
                QMessageBox.Yes | QMessageBox.No
            )
            if reply == QMessageBox.No:
                return
        
        super().accept()
    
    def get_project_data(self):
        """Get the project data from the dialog"""
        name = self.name_edit.text().strip()
        location = self.location_edit.text().strip()
        
        return {
            'name': name,
            'project_path': str(Path(location) / name),
            'image_directory': self.image_dir_edit.text().strip(),
            'description': self.description_edit.toPlainText().strip()
        }
