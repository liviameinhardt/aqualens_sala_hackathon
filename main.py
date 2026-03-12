"""
main.py — Entry point for AquaLens AI.

Initialises the PySide6 application, applies the dark palette,
launches the main window, and runs the event loop.

BUILDING A STANDALONE EXECUTABLE
=================================
macOS (.app bundle):
    pip install pyinstaller
    pyinstaller --onefile --windowed --name "AquaLens AI" main.py

Windows (.exe):
    pip install pyinstaller
    pyinstaller --onefile --windowed --icon=icon.ico --name "AquaLens AI" main.py

Linux:
    pip install pyinstaller
    pyinstaller --onefile --windowed --name "AquaLens_AI" main.py

Note: Make sure all runtime assets (YOLO weights, icons, etc.) are
bundled using PyInstaller's ``--add-data`` flag if needed.
"""

from __future__ import annotations

import sys

from PySide6.QtWidgets import QApplication

from ui_main import MainWindow, build_dark_palette


def main() -> None:
    """Create the application, apply theming, and start the event loop."""
    app = QApplication(sys.argv)
    app.setApplicationName("AquaLens AI")
    app.setOrganizationName("AquaLens")
    app.setStyle("Fusion")  # Consistent cross-platform look

    # Apply dark palette
    app.setPalette(build_dark_palette())

    # Global stylesheet tweaks
    app.setStyleSheet(
        "QGroupBox {"
        "  border: 1px solid #444;"
        "  border-radius: 8px;"
        "  margin-top: 14px;"
        "  padding: 14px 10px 10px 10px;"
        "  font-size: 13px;"
        "  font-weight: bold;"
        "  color: #aaa;"
        "}"
        "QGroupBox::title {"
        "  subcontrol-origin: margin;"
        "  left: 14px;"
        "  padding: 0 6px;"
        "}"
        "QSlider::groove:horizontal {"
        "  height: 6px;"
        "  background: #333;"
        "  border-radius: 3px;"
        "}"
        "QSlider::handle:horizontal {"
        "  width: 16px; height: 16px;"
        "  margin: -5px 0;"
        "  background: #42d4f5;"
        "  border-radius: 8px;"
        "}"
        "QSpinBox {"
        "  padding: 4px;"
        "  border: 1px solid #444;"
        "  border-radius: 4px;"
        "  background: #2a2a2a;"
        "  color: #ddd;"
        "}"
        "QPushButton {"
        "  padding: 6px 14px;"
        "  border: 1px solid #444;"
        "  border-radius: 6px;"
        "  background: #333;"
        "  color: #ddd;"
        "}"
        "QPushButton:hover {"
        "  background: #444;"
        "}"
    )

    window = MainWindow()
    window.show()

    sys.exit(app.exec())


if __name__ == "__main__":
    main()
