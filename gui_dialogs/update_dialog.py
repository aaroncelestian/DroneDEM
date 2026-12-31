#!/usr/bin/env python3
"""Check GitHub for a newer DroneDEM release and start the installer."""

from __future__ import annotations

import webbrowser

from PySide6.QtCore import QThread, Signal
from PySide6.QtWidgets import (QDialog, QHBoxLayout, QLabel, QMessageBox,
                               QProgressBar, QPushButton, QTextEdit, QVBoxLayout)

from gui_support import BUTTON_SPACING, make_primary
from updater import (UpdateError, download_update, fetch_latest_release,
                     launch_installer_after_exit)
from version import GITHUB_RELEASES, VERSION


class CheckWorker(QThread):
    finished_ok = Signal(dict)
    failed = Signal(str)

    def run(self):
        try:
            self.finished_ok.emit(fetch_latest_release())
        except Exception as error:
            self.failed.emit(str(error) or type(error).__name__)


class DownloadWorker(QThread):
    progress = Signal(int, int)
    finished_ok = Signal(str)
    failed = Signal(str)

    def __init__(self, release):
        super().__init__()
        self.release = release

    def run(self):
        try:
            installer = download_update(
                self.release,
                progress=lambda done, total: self.progress.emit(done, total or 0),
            )
            self.finished_ok.emit(str(installer))
        except Exception as error:
            self.failed.emit(str(error) or type(error).__name__)


class UpdateDialog(QDialog):
    """Show the installed version, then download a newer release if one exists."""

    quit_requested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.release = None
        self.installer = None
        self.check_worker = None
        self.download_worker = None
        self.setWindowTitle("Check for updates")
        self.resize(560, 360)

        layout = QVBoxLayout(self)
        self.status = QLabel(f"Installed version: {VERSION}\nChecking GitHub for a newer release…")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)

        self.notes = QTextEdit()
        self.notes.setReadOnly(True)
        self.notes.setPlaceholderText("Release notes appear here.")
        layout.addWidget(self.notes, 1)

        self.progress = QProgressBar()
        self.progress.setVisible(False)
        layout.addWidget(self.progress)

        buttons = QHBoxLayout()
        buttons.setSpacing(BUTTON_SPACING)
        self.page_btn = QPushButton("Open releases")
        self.page_btn.clicked.connect(self.open_releases)
        self.install_btn = make_primary(QPushButton("Download and install"))
        self.install_btn.setEnabled(False)
        self.install_btn.clicked.connect(self.start_install)
        self.close_btn = QPushButton("Close")
        self.close_btn.clicked.connect(self.reject)
        buttons.addWidget(self.page_btn)
        buttons.addStretch(1)
        buttons.addWidget(self.close_btn)
        buttons.addWidget(self.install_btn)
        layout.addLayout(buttons)

        self.start_check()

    def start_check(self):
        self.check_worker = CheckWorker()
        self.check_worker.finished_ok.connect(self.on_checked)
        self.check_worker.failed.connect(self.on_check_failed)
        self.check_worker.start()

    def on_checked(self, release):
        self.release = release
        notes = release.get("notes") or "No release notes were published."
        self.notes.setPlainText(notes)
        if not release["newer"]:
            self.status.setText(
                f"DroneDEM {VERSION} is up to date.\n"
                f"The latest GitHub release is {release['version']}.")
            self.install_btn.setEnabled(False)
            return

        extra = ""
        if release["kind"] == "developer":
            extra = ("\nThis copy is a source checkout. Download the installer "
                     "from the releases page, or update the checkout yourself.")
            self.install_btn.setEnabled(False)
        elif not release.get("asset_url"):
            extra = "\nNo package for this computer is attached to that release."
            self.install_btn.setEnabled(False)
        else:
            extra = "\nDownload and install quits DroneDEM, then starts the installer."
            self.install_btn.setEnabled(True)
        self.status.setText(
            f"DroneDEM {release['version']} is available.\n"
            f"This copy is {VERSION}.{extra}")

    def on_check_failed(self, message):
        self.status.setText(message + "\nOpen the releases page to download a package by hand.")
        self.install_btn.setEnabled(False)

    def start_install(self):
        if not self.release or self.release.get("kind") != "standalone":
            return
        self.install_btn.setEnabled(False)
        self.close_btn.setEnabled(False)
        self.progress.setVisible(True)
        self.progress.setRange(0, 0)
        self.status.setText(f"Downloading DroneDEM {self.release['version']}…")
        self.download_worker = DownloadWorker(self.release)
        self.download_worker.progress.connect(self.on_progress)
        self.download_worker.finished_ok.connect(self.on_downloaded)
        self.download_worker.failed.connect(self.on_download_failed)
        self.download_worker.start()

    def on_progress(self, done, total):
        if total > 0:
            self.progress.setRange(0, total)
            self.progress.setValue(done)
        else:
            self.progress.setRange(0, 0)

    def on_downloaded(self, installer):
        self.installer = installer
        self.progress.setRange(0, 1)
        self.progress.setValue(1)
        reply = QMessageBox.question(
            self, "Install update",
            "The installer is ready. Quit DroneDEM and start the update?",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.Yes)
        self.close_btn.setEnabled(True)
        if reply != QMessageBox.Yes:
            self.status.setText(
                "The installer was downloaded. Use Download and install when you are ready to quit.")
            self.install_btn.setEnabled(True)
            return
        try:
            launch_installer_after_exit(installer)
        except UpdateError as error:
            QMessageBox.warning(self, "Update", str(error))
            self.install_btn.setEnabled(True)
            return
        self.quit_requested.emit()
        self.accept()

    def on_download_failed(self, message):
        self.progress.setVisible(False)
        self.close_btn.setEnabled(True)
        self.install_btn.setEnabled(True)
        self.status.setText(message)
        QMessageBox.warning(self, "Update", message)

    def open_releases(self):
        page = GITHUB_RELEASES
        if self.release and self.release.get("page"):
            page = self.release["page"]
        webbrowser.open(page)

    def closeEvent(self, event):
        if self.download_worker and self.download_worker.isRunning():
            event.ignore()
            return
        if self.check_worker and self.check_worker.isRunning():
            self.check_worker.wait(1000)
        event.accept()


def show_update_dialog(parent=None):
    dialog = UpdateDialog(parent)
    dialog.exec()
    return dialog
