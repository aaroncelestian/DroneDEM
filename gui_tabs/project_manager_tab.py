#!/usr/bin/env python3
"""
Project Manager Tab - Handle project creation, loading, and management
"""

import json
from pathlib import Path
from datetime import datetime
from PySide6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QLabel, 
                               QPushButton, QLineEdit, QTextEdit, QGroupBox,
                               QFileDialog, QMessageBox, QGridLayout, QFrame,
                               QListWidget, QListWidgetItem, QSplitter, QDialog,
                               QSizePolicy)
from PySide6.QtCore import Signal, Qt
from PySide6.QtGui import QFont, QPixmap, QIcon

class ProjectManagerTab(QWidget):
    """Project management interface"""
    
    project_loaded = Signal(str)  # Emitted when project is loaded
    log_message = Signal(str)     # Emitted for logging
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.main_window = parent
        self.current_project = None
        self.project_config = {}
        
        self.init_ui()
    
    def init_ui(self):
        """Initialize the user interface"""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(10)

        header_label = QLabel("Project")
        header_label.setFont(QFont("Arial", 16, QFont.Bold))
        header_label.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Maximum)
        layout.addWidget(header_label)

        self.checklist_label = QLabel(
            "No project is loaded. Work through the tabs in this order: "
            "Project, Photos, Flight, Build, Maps.")
        self.checklist_label.setWordWrap(True)
        self.checklist_label.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Maximum)
        layout.addWidget(self.checklist_label)

        self.workflow_label = QLabel()
        self.workflow_label.setWordWrap(True)
        self.workflow_label.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Maximum)
        self.workflow_label.setVisible(False)
        layout.addWidget(self.workflow_label)

        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(self.create_current_project_panel())
        splitter.addWidget(self.create_actions_panel())
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([640, 260])
        layout.addWidget(splitter, 1)
    
    def create_current_project_panel(self):
        """Create the current project information panel"""
        group = QGroupBox("Current Project")
        layout = QVBoxLayout(group)
        
        # Project info display
        self.project_info_widget = QFrame()
        self.project_info_widget.setFrameStyle(QFrame.StyledPanel)
        info_layout = QGridLayout(self.project_info_widget)
        
        # Project name
        info_layout.addWidget(QLabel("Name:"), 0, 0)
        self.project_name_label = QLabel("No project loaded")
        self.project_name_label.setFont(QFont("Arial", 10, QFont.Bold))
        info_layout.addWidget(self.project_name_label, 0, 1)
        
        # Project path
        info_layout.addWidget(QLabel("Path:"), 1, 0)
        self.project_path_label = QLabel("-")
        self.project_path_label.setWordWrap(True)
        info_layout.addWidget(self.project_path_label, 1, 1)
        
        # Image directory
        info_layout.addWidget(QLabel("Images:"), 2, 0)
        self.image_dir_label = QLabel("-")
        self.image_dir_label.setWordWrap(True)
        info_layout.addWidget(self.image_dir_label, 2, 1)
        
        # Created date
        info_layout.addWidget(QLabel("Created:"), 3, 0)
        self.created_date_label = QLabel("-")
        info_layout.addWidget(self.created_date_label, 3, 1)
        
        # Processing status
        info_layout.addWidget(QLabel("Status:"), 4, 0)
        self.status_label = QLabel("No project")
        info_layout.addWidget(self.status_label, 4, 1)
        
        info_layout.addWidget(QLabel("Run:"), 5, 0)
        self.run_folder_label = QLabel("-")
        self.run_folder_label.setWordWrap(True)
        info_layout.addWidget(self.run_folder_label, 5, 1)

        layout.addWidget(self.project_info_widget)

        layout.addWidget(QLabel("Description:"))
        self.description_text = QTextEdit()
        self.description_text.setMinimumHeight(80)
        self.description_text.setPlaceholderText("Enter project description...")
        self.description_text.textChanged.connect(self.on_description_changed)
        layout.addWidget(self.description_text, 1)
        
        # Project actions
        actions_layout = QHBoxLayout()
        
        self.save_project_btn = QPushButton("Save Project")
        self.save_project_btn.clicked.connect(self.save_project)
        self.save_project_btn.setEnabled(False)
        actions_layout.addWidget(self.save_project_btn)
        
        self.close_project_btn = QPushButton("Close Project")
        self.close_project_btn.clicked.connect(self.close_project)
        self.close_project_btn.setEnabled(False)
        actions_layout.addWidget(self.close_project_btn)
        
        actions_layout.addStretch()
        layout.addLayout(actions_layout)
        
        return group
    
    def create_actions_panel(self):
        """Create the actions and recent projects panel"""
        widget = QWidget()
        layout = QVBoxLayout(widget)
        
        # Project actions group
        actions_group = QGroupBox("Project Actions")
        actions_layout = QVBoxLayout(actions_group)
        
        # New project button
        new_project_btn = QPushButton("📁 New Project")
        new_project_btn.setMinimumHeight(40)
        new_project_btn.clicked.connect(self.new_project)
        actions_layout.addWidget(new_project_btn)
        
        # Open project button
        open_project_btn = QPushButton("📂 Open Project")
        open_project_btn.setMinimumHeight(40)
        open_project_btn.clicked.connect(self.open_project)
        actions_layout.addWidget(open_project_btn)
        
        # Import images button
        self.import_images_btn = QPushButton("📷 Import Images")
        self.import_images_btn.setMinimumHeight(40)
        self.import_images_btn.clicked.connect(self.import_images)
        self.import_images_btn.setEnabled(False)
        actions_layout.addWidget(self.import_images_btn)
        
        layout.addWidget(actions_group)
        
        # Recent projects group
        recent_group = QGroupBox("Recent Projects")
        recent_layout = QVBoxLayout(recent_group)
        
        self.recent_projects_list = QListWidget()
        self.recent_projects_list.itemDoubleClicked.connect(self.open_recent_project)
        recent_layout.addWidget(self.recent_projects_list)
        
        layout.addWidget(recent_group, 1)

        self.load_recent_projects()

        return widget
    
    def new_project(self):
        """Create a new project"""
        from gui_dialogs.new_project_dialog import NewProjectDialog
        
        dialog = NewProjectDialog(self)
        if dialog.exec() == QDialog.Accepted:
            project_data = dialog.get_project_data()
            self.create_project(project_data)
    
    def create_project(self, project_data):
        """Create a new project with the given data"""
        try:
            project_path = Path(project_data['project_path'])
            project_path.mkdir(parents=True, exist_ok=True)
            
            # Create project structure
            subdirs = ['metadata', 'flight_analysis', 'outputs']
            for subdir in subdirs:
                (project_path / subdir).mkdir(exist_ok=True)
            
            # Create project configuration
            config = {
                'name': project_data['name'],
                'description': project_data['description'],
                'image_directory': project_data['image_directory'],
                'created_date': datetime.now().isoformat(),
                'last_modified': datetime.now().isoformat(),
                'processing_status': {
                    'metadata_extracted': False,
                    'flight_analyzed': False,
                    'reconstructed': False
                },
                'settings': {
                    'quality': 'high',
                    'dem_cm': 10,
                    'ortho_cm': 5
                }
            }
            
            # Save project file
            config_file = project_path / 'project.json'
            with open(config_file, 'w') as f:
                json.dump(config, f, indent=2)
            
            # Load the project
            self.load_project(str(config_file))
            
            self.log_message.emit(f"Created new project: {project_data['name']}")
            
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to create project:\n{str(e)}")
    
    def open_project(self):
        """Open an existing project"""
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Open Project", "", "Project Files (*.json)"
        )
        
        if file_path:
            self.load_project(file_path)
    
    def load_project(self, config_file_path):
        """Load a project from configuration file"""
        try:
            config_path = Path(config_file_path)
            
            # Check if path is a directory instead of a file
            if config_path.is_dir():
                # Look for project.json in the directory
                project_file = config_path / "project.json"
                if project_file.exists():
                    config_path = project_file
                else:
                    raise FileNotFoundError(f"No project.json found in directory: {config_path}")
            
            # Check if file exists and is a JSON file
            if not config_path.exists():
                raise FileNotFoundError(f"Project file not found: {config_path}")
            
            if not config_path.suffix.lower() == '.json':
                raise ValueError(f"Invalid project file format. Expected .json, got: {config_path.suffix}")
            
            with open(config_path, 'r') as f:
                self.project_config = json.load(f)
            
            self.current_project = config_path.parent
            
            # Update UI
            self.checklist_label.setVisible(False)
            self.workflow_label.setVisible(True)
            self.update_project_display()
            
            # Enable project-specific buttons
            self.save_project_btn.setEnabled(True)
            self.close_project_btn.setEnabled(True)
            self.import_images_btn.setEnabled(True)
            
            # Notify main window
            if self.main_window:
                self.main_window.set_project_path(str(self.current_project))
            
            # Add to recent projects
            self.add_to_recent_projects(str(config_path))
            
            # Emit signal
            self.project_loaded.emit(str(self.current_project))
            
            self.log_message.emit(f"Loaded project: {self.project_config['name']}")
            
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to load project:\n{str(e)}")
    
    def update_project_display(self):
        """Update the project information display"""
        if not self.project_config:
            return
        
        self.project_name_label.setText(self.project_config['name'])
        self.project_path_label.setText(str(self.current_project))
        self.image_dir_label.setText(self.project_config.get('image_directory', '-'))
        self.created_date_label.setText(
            datetime.fromisoformat(self.project_config['created_date']).strftime('%Y-%m-%d %H:%M')
        )
        self.run_folder_label.setText(self.project_config.get("run_folder") or "-")

        status = self.project_config.get('processing_status', {})
        steps = (
            ("Photos", status.get("metadata_extracted")),
            ("Flight", status.get("flight_analyzed")),
            ("Build", status.get("reconstructed")),
        )
        done = sum(1 for _, finished in steps if finished)
        self.status_label.setText(f"{done} of {len(steps)} processing steps finished")
        marks = ["Project: loaded"]
        for name, finished in steps:
            marks.append(f"{name}: {'done' if finished else 'not yet'}")
        marks.append("Maps: ready after the build")
        self.workflow_label.setText("    ".join(marks))
        
        # Update description
        self.description_text.blockSignals(True)
        self.description_text.setPlainText(self.project_config.get('description', ''))
        self.description_text.blockSignals(False)
    
    def save_project(self):
        """Save the current project configuration"""
        if not self.current_project:
            return
        
        try:
            self.project_config['last_modified'] = datetime.now().isoformat()
            
            config_file = self.current_project / 'project.json'
            with open(config_file, 'w') as f:
                json.dump(self.project_config, f, indent=2)
            
            self.log_message.emit("Project saved successfully")
            
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to save project:\n{str(e)}")
    
    def close_project(self):
        """Close the current project"""
        if self.current_project:
            # Save before closing
            self.save_project()
            
            # Reset UI
            self.current_project = None
            self.project_config = {}
            
            self.project_name_label.setText("No project loaded")
            self.project_path_label.setText("-")
            self.image_dir_label.setText("-")
            self.created_date_label.setText("-")
            self.status_label.setText("No project")
            self.run_folder_label.setText("-")
            self.description_text.clear()
            self.checklist_label.setVisible(True)
            self.workflow_label.setVisible(False)
            self.workflow_label.clear()
            
            # Disable buttons
            self.save_project_btn.setEnabled(False)
            self.close_project_btn.setEnabled(False)
            self.import_images_btn.setEnabled(False)
            
            # Notify main window
            if self.main_window:
                self.main_window.set_project_path(None)
            
            self.log_message.emit("Project closed")
    
    def import_images(self):
        """Import images into the current project"""
        if not self.current_project:
            return
        
        image_dir = QFileDialog.getExistingDirectory(
            self, "Select Image Directory"
        )
        
        if image_dir:
            self.project_config['image_directory'] = image_dir
            self.image_dir_label.setText(image_dir)
            self.save_project()
            
            # Count DNG files
            dng_files = list(Path(image_dir).glob("*.dng")) + list(Path(image_dir).glob("*.DNG"))
            self.log_message.emit(f"Image directory set: {len(dng_files)} DNG files found")
    
    def on_description_changed(self):
        """Handle description text changes"""
        if self.project_config:
            self.project_config['description'] = self.description_text.toPlainText()
    
    def load_recent_projects(self):
        """Load recent projects list"""
        # This would typically load from settings
        # For now, we'll leave it empty
        pass
    
    def add_to_recent_projects(self, project_path):
        """Add project to recent projects list"""
        # Add to the list widget
        item = QListWidgetItem(Path(project_path).parent.name)
        item.setData(Qt.UserRole, project_path)
        
        # Check if already exists
        for i in range(self.recent_projects_list.count()):
            existing_item = self.recent_projects_list.item(i)
            if existing_item.data(Qt.UserRole) == project_path:
                self.recent_projects_list.takeItem(i)
                break
        
        # Add to top
        self.recent_projects_list.insertItem(0, item)
        
        # Limit to 10 recent projects
        while self.recent_projects_list.count() > 10:
            self.recent_projects_list.takeItem(self.recent_projects_list.count() - 1)
    
    def open_recent_project(self, item):
        """Open a recent project"""
        project_path = item.data(Qt.UserRole)
        if project_path and Path(project_path).exists():
            self.load_project(project_path)
        else:
            QMessageBox.warning(self, "Warning", "Project file not found")
            self.recent_projects_list.takeItem(self.recent_projects_list.row(item))
    
    def get_current_project_path(self):
        """Get the current project path"""
        return str(self.current_project) if self.current_project else None
    
    def get_project_config(self):
        """Get the current project configuration"""
        return self.project_config.copy() if self.project_config else {}

    def set_run_folder(self, folder):
        """Remember the reconstruction run that belongs to this project."""
        if not self.project_config:
            return
        folder = str(folder)
        if self.project_config.get("run_folder") == folder:
            return
        self.project_config["run_folder"] = folder
        self.save_project()
    
    def get_image_directory(self):
        """Get the current project's image directory"""
        if self.project_config and 'image_directory' in self.project_config:
            return self.project_config['image_directory']
        return None
    
    def update_processing_status(self, step, completed=True):
        """Update processing status for a specific step"""
        if self.project_config and 'processing_status' in self.project_config:
            self.project_config['processing_status'][step] = completed
            self.update_project_display()
            self.save_project()
