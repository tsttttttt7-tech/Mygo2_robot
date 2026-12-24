"""The card for the needle sensor: choose the USB port, connect, see the state."""
from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import (QComboBox, QGroupBox, QHBoxLayout, QLabel,
                             QPushButton, QVBoxLayout)

import style
from config import USB_PORT
from usb_needle import list_ports

DOTS = {"off": style.FG_DIM, "busy": "#d28e05",
        "streaming": "#0aac23", "problem": "#eb6263"}


class PortBox(QComboBox):
    """Looks for plugged-in boards each time it is opened."""
    AUTO = "Find the board by itself"

    def __init__(self):
        super().__init__()
        self.addItem(self.AUTO, None)
        if USB_PORT:
            self.addItem(USB_PORT, USB_PORT)
            self.setCurrentIndex(1)

    def showPopup(self):
        chosen = self.currentData()
        self.clear()
        self.addItem(self.AUTO, None)
        ports = list_ports()
        if chosen and chosen not in [p[0] for p in ports]:
            ports.append((chosen, "not plugged in", False))
        for port, description, is_esp in ports:
            note = "ESP32" if is_esp else description
            self.addItem(f"{port}   ({note})", port)
        self.setCurrentIndex(max(0, self.findData(chosen) if chosen else 0))
        super().showPopup()


class SensorPanel(QGroupBox):
    _status = pyqtSignal(str, str)          # from the USB thread to the GUI

    def __init__(self, needle):
        super().__init__("Needle sensor (USB cable)")
        self._needle = needle
        self._port = PortBox()
        self._port.setMinimumWidth(230)
        self._connect = QPushButton("Connect")
        self._connect.setObjectName(style.FILLED_BTN)
        self._connect.clicked.connect(self._on_connect)
        self._dot = QLabel("●")
        self._text = QLabel("Not connected")
        self._text.setWordWrap(True)
        self._text.setMinimumWidth(330)

        top = QHBoxLayout()
        top.setSpacing(8)
        top.addWidget(self._port, stretch=1)
        top.addWidget(self._connect)
        bottom = QHBoxLayout()
        bottom.setSpacing(8)
        bottom.addWidget(self._dot)
        bottom.addWidget(self._text, stretch=1)
        box = QVBoxLayout(self)
        box.setSpacing(10)
        box.addLayout(top)
        box.addLayout(bottom)

        self._status.connect(self._show)
        needle.on_status = self._status.emit
        self._show("off", "Not connected")

    def connect_now(self):
        self._needle.start(self._port.currentData())

    def _on_connect(self):
        if self._needle.running:
            self._needle.stop()
        else:
            self.connect_now()

    def _show(self, kind, text):
        self._dot.setStyleSheet(f"color: {DOTS[kind]}; font-size: 15pt;")
        self._text.setText(text)
        on = kind != "off"
        self._connect.setText("Connect" if not on else
                              "Stop" if kind == "busy" else "Disconnect")
        self._port.setEnabled(not on)
