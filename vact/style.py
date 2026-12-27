"""The app's dark theme: one place for every color, applied two ways —
a Qt stylesheet (QSS) for widgets, and pyqtgraph's global config for plots.
The tissue colors and names are here too.

Palette:
    BG        #1E1E1E   app / window background
    SURFACE   #262626   card / panel surface (one step lighter than BG)
    SURFACE2  #2E2E2E   inset surface (plot backing, inputs)
    FG        #E6E6E6   primary text
    FG_DIM    #9A9A9A   secondary text / axis labels
    ACCENT    #4C9EDA   accent (active toggle, waveform, focus)
    ACCENT_FG #0E0E0E   text on accent
    LINE      #3A3A3A   hairline borders on cards / buttons

Call `apply_theme(app)` once, right after creating the QApplication and
before building any window/plot widget.
"""
import pyqtgraph as pg
from PyQt6.QtCore import QPointF
from PyQt6.QtGui import QColor, QPainter, QPen
from PyQt6.QtWidgets import QComboBox

BG        = "#1E1E1E"
SURFACE   = "#262626"
SURFACE2  = "#2E2E2E"
FG        = "#E6E6E6"
FG_DIM    = "#9A9A9A"
ACCENT    = "#4C9EDA"
ACCENT_FG = "#0E0E0E"
LINE      = "#3A3A3A"

# --- Tissue colors ------------------------------------------------------------
# Fixed order: Tissue 1 is always the first color, and so on. Neighbours in this
# list stay distinguishable for color-blind users on this dark background, and
# every tissue also shows its number, so color is never the only cue.
TISSUE_COLORS = ("#338ced", "#e76624", "#00a888", "#d28e05",
                 "#e24d8b", "#0aac23", "#9887ef", "#eb6263")
N_TISSUE_COLORS = len(TISSUE_COLORS)
QUIET_COLOR = "#7A7A7A"
WRONG_COLOR = "#FF3B30"         # here the method shows something else than the label
BAND_STRENGTH = 0.24            # how strong the soft tissue background is (0-1)


def tissue_color(label):
    """0 (and below) = quiet, 1.. = tissue number."""
    if label <= 0:
        return QUIET_COLOR
    return TISSUE_COLORS[label - 1] if label <= N_TISSUE_COLORS else FG_DIM


def tissue_name(label):
    return "" if label < 0 else "Quiet" if label == 0 else f"Tissue {label}"


def band_color(label):
    """The tissue color mixed into the plot background."""
    def rgb(hex_color):
        return [int(hex_color[i:i + 2], 16) for i in (1, 3, 5)]
    mix = [round(BAND_STRENGTH * c + (1.0 - BAND_STRENGTH) * b)
           for c, b in zip(rgb(tissue_color(label)), rgb(SURFACE2))]
    return "#%02x%02x%02x" % tuple(mix)

FILLED_BTN = "filledButton"     # objectName -> accent-filled button


def build_stylesheet() -> str:
    return f"""
    QMainWindow, QWidget {{
        background: {BG};
        color: {FG};
        font-size: 10.5pt;
    }}
    QLabel {{ background: transparent; color: {FG}; }}
    QLabel#sectionTitle {{ color: {FG_DIM}; font-weight: 600; }}

    /* Default button: subtle surface, hairline border, rounded. */
    QPushButton {{
        background: {SURFACE};
        color: {FG};
        border: 1px solid {LINE};
        border-radius: 8px;
        padding: 7px 14px;
        min-height: 18px;
    }}
    QPushButton:hover   {{ background: {SURFACE2}; border-color: #4A4A4A; }}
    QPushButton:pressed {{ background: #202020; }}
    QPushButton:checked {{
        background: {ACCENT};
        color: {ACCENT_FG};
        border-color: {ACCENT};
        font-weight: 600;
    }}
    QPushButton:disabled {{ color: {FG_DIM}; border-color: {LINE}; }}

    /* Accent-filled action buttons (Record, Save, ...). */
    QPushButton#{FILLED_BTN} {{
        background: {ACCENT};
        color: {ACCENT_FG};
        border: 1px solid {ACCENT};
        font-weight: 600;
    }}
    QPushButton#{FILLED_BTN}:hover {{ background: #5CA9E2; }}

    /* Cards / grouping frames. */
    QGroupBox {{
        background: {SURFACE};
        border: 1px solid {LINE};
        border-radius: 12px;
        margin-top: 14px;
        padding: 12px;
        font-weight: 600;
    }}
    QGroupBox::title {{
        subcontrol-origin: margin;
        left: 14px;
        padding: 2px 6px;
        color: {FG_DIM};
    }}

    /* A framed display panel (around the plots). */
    QFrame#panelCard {{
        background: {SURFACE};
        border: 1px solid {LINE};
        border-radius: 12px;
    }}

    QComboBox, QDoubleSpinBox, QSpinBox {{
        background: {SURFACE2};
        color: {FG};
        border: 1px solid {LINE};
        border-radius: 8px;
        padding: 5px 10px;
        min-height: 18px;
    }}
    QComboBox::drop-down {{ border: none; width: 22px; }}
    QComboBox QAbstractItemView {{
        background: {SURFACE2};
        color: {FG};
        border: 1px solid {LINE};
        selection-background-color: {ACCENT};
        selection-color: {ACCENT_FG};
        border-radius: 6px;
    }}

    QSlider {{ background: transparent; }}
    QSlider::groove:horizontal {{
        background: {SURFACE2}; border: 1px solid {LINE};
        height: 5px; border-radius: 3px;
    }}
    QSlider::sub-page:horizontal {{ background: {ACCENT}; border-radius: 3px; }}
    QSlider::handle:horizontal {{
        background: {FG}; width: 14px; margin: -5px 0; border-radius: 7px;
    }}

    QCheckBox {{ color: {FG}; background: transparent; }}
    QCheckBox::indicator {{
        border: 1px solid {LINE};
        background: {SURFACE2};
        border-radius: 4px;
        width: 15px; height: 15px;
    }}
    QCheckBox::indicator:checked {{ background: {ACCENT}; border-color: {ACCENT}; }}

    QTextEdit {{
        background: {SURFACE2};
        color: {FG};
        border: 1px solid {LINE};
        border-radius: 8px;
    }}

    QMessageBox, QFileDialog {{ background: {BG}; color: {FG}; }}
    QScrollBar:vertical, QScrollBar:horizontal {{ background: {BG}; border: none; }}
    QScrollBar::handle {{ background: {LINE}; border-radius: 4px; }}
    QScrollBar::handle:hover {{ background: #4A4A4A; }}
    """


class DropDown(QComboBox):
    """A list with a small arrow. The mouse wheel does not change it by accident."""

    def paintEvent(self, event):
        super().paintEvent(event)
        x, y = self.width() - 16.0, self.height() / 2.0
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QPen(QColor(FG_DIM), 1.6))
        painter.drawPolyline([QPointF(x - 4, y - 2), QPointF(x, y + 2),
                              QPointF(x + 4, y - 2)])
        painter.end()

    def wheelEvent(self, event):
        event.ignore()


def style_plot(plot):
    """Consistent look for a pyqtgraph PlotItem: dim axes on a slightly lighter
    surface. No grid lines: drawing them would take a third of all painting."""
    plot.getViewBox().setBackgroundColor(SURFACE2)
    for name in ("left", "bottom"):
        axis = plot.getAxis(name)
        axis.setPen(pg.mkPen(LINE))
        axis.setTextPen(pg.mkPen(FG_DIM))


def apply_theme(app):
    """Call once, right after QApplication(...) and before any window/plot
    widget is built."""
    app.setStyleSheet(build_stylesheet())
    pg.setConfigOption("background", SURFACE2)
    pg.setConfigOption("foreground", FG_DIM)
    pg.setConfigOption("antialias", True)
