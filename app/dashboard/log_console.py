"""
Log Console Module for Aegis MLOps Control Center (Task 7.4).

Defines LogConsoleWidget providing live scrolling logs, level filtering, search, copy, and file export.
"""

import datetime
import os
from typing import Dict, Any, Optional
from PySide6.QtCore import Qt
from PySide6.QtGui import QTextCursor
from PySide6.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QPlainTextEdit,
    QLineEdit,
    QComboBox,
    QPushButton,
    QFileDialog,
    QApplication,
)

from app.dashboard.widgets import CardWidget, IconButton


class LogConsoleWidget(CardWidget):
    """
    Live Scrolling Execution Log Console with Search, Filtering, and Exporting.
    """

    def __init__(self, title: str = "Execution Log Console", parent: Optional[QWidget] = None):
        super().__init__(title=title, parent=parent)

        # Toolbar
        toolbar_layout = QHBoxLayout()

        self.search_input = QLineEdit()
        self.search_input.setPlaceholderText("Search logs...")
        self.search_input.textChanged.connect(self._filter_logs)

        self.level_combo = QComboBox()
        self.level_combo.addItems(["ALL", "INFO", "SUCCESS", "WARNING", "ERROR", "DEBUG"])
        self.level_combo.currentTextChanged.connect(self._filter_logs)

        self.copy_btn = IconButton("📋", "Copy", "Copy selected logs to clipboard")
        self.copy_btn.clicked.connect(self._copy_to_clipboard)

        self.clear_btn = IconButton("🗑️", "Clear", "Clear console")
        self.clear_btn.clicked.connect(self.clear_logs)

        self.export_btn = IconButton("📤", "Export", "Export logs to text file")
        self.export_btn.clicked.connect(self._export_logs)

        toolbar_layout.addWidget(self.search_input, stretch=2)
        toolbar_layout.addWidget(self.level_combo, stretch=1)
        toolbar_layout.addWidget(self.copy_btn)
        toolbar_layout.addWidget(self.clear_btn)
        toolbar_layout.addWidget(self.export_btn)

        # Console Text Display
        self.console_text = QPlainTextEdit()
        self.console_text.setReadOnly(True)
        self.console_text.setStyleSheet("""
            QPlainTextEdit {
                background-color: #11111b;
                color: #cdd6f4;
                font-family: 'Consolas', 'Courier New', monospace;
                font-size: 12px;
                border: 1px solid #313244;
                border-radius: 4px;
            }
        """)

        self.layout.addLayout(toolbar_layout)
        self.layout.addWidget(self.console_text)

        self._raw_log_entries = []

    def append_log(self, message: str, level: str = "INFO") -> None:
        """Appends log entry with timestamp and level color formatting."""
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        lvl = level.upper()
        entry = {"timestamp": timestamp, "level": lvl, "message": message}
        self._raw_log_entries.append(entry)

        color_map = {
            "INFO": "#74c7ec",
            "SUCCESS": "#a6e3a1",
            "WARNING": "#f9e2af",
            "ERROR": "#f38ba8",
            "DEBUG": "#a6adc8",
        }
        color = color_map.get(lvl, "#cdd6f4")
        formatted = f"[{timestamp}] [{lvl}] {message}"
        self.console_text.appendHtml(f"<span style='color: {color};'>[{timestamp}] [{lvl}] {message}</span>")
        self.console_text.moveCursor(QTextCursor.End)

    def clear_logs(self) -> None:
        """Clears console display and memory log list."""
        self.console_text.clear()
        self._raw_log_entries.clear()

    def _filter_logs(self) -> None:
        """Re-applies filter criteria from search input and level dropdown."""
        query = self.search_input.text().lower()
        selected_level = self.level_combo.currentText()

        self.console_text.clear()
        color_map = {
            "INFO": "#74c7ec",
            "SUCCESS": "#a6e3a1",
            "WARNING": "#f9e2af",
            "ERROR": "#f38ba8",
            "DEBUG": "#a6adc8",
        }

        for entry in self._raw_log_entries:
            if selected_level != "ALL" and entry["level"] != selected_level:
                continue
            if query and query not in entry["message"].lower() and query not in entry["level"].lower():
                continue
            color = color_map.get(entry["level"], "#cdd6f4")
            self.console_text.appendHtml(
                f"<span style='color: {color};'>[{entry['timestamp']}] [{entry['level']}] {entry['message']}</span>"
            )

    def _copy_to_clipboard(self) -> None:
        """Copies console text content to system clipboard."""
        clipboard = QApplication.clipboard()
        if clipboard:
            clipboard.setText(self.console_text.toPlainText())

    def _export_logs(self) -> None:
        """Exports log console text to user-selected text file."""
        path, _ = QFileDialog.getSaveFileName(self, "Export Log Console", "results/console_log.txt", "Text Files (*.txt);;All Files (*)")
        if path:
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
            with open(path, "w", encoding="utf-8") as f:
                f.write(self.console_text.toPlainText())
