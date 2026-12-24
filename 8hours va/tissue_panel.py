"""The card on the right: which tissue is the needle in now, and which tissues
have been found so far. It doubles as the color legend of the timeline."""
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (QCheckBox, QFrame, QGridLayout, QHBoxLayout,
                             QLabel, QPushButton, QSlider, QVBoxLayout,
                             QWidget)

import style
from config import (CONTACT_SENSITIVITY, TISSUE_FIND_LAYERS, TISSUE_MAX,
                    TISSUE_SENSITIVITY)


def _swatch(size):
    box = QLabel()
    box.setFixedSize(size, size)
    return box


def _paint(box, label, filled=True):
    color = style.tissue_color(label)
    fill = color if filled else "transparent"
    box.setStyleSheet(f"background: {fill}; border: 2px solid {color};"
                      " border-radius: 4px;")


def _add_slider(box, left, right, start, tip, action):
    """A slider from -3 to +3 in half steps, with a few words at both ends."""
    slider = QSlider(Qt.Orientation.Horizontal)
    slider.setRange(-6, 6)
    slider.setPageStep(2)
    slider.setValue(int(round(2 * start)))
    slider.setToolTip(tip)
    slider.valueChanged.connect(lambda v: action(v / 2.0))
    ends = QHBoxLayout()
    for text, side in ((left, Qt.AlignmentFlag.AlignLeft),
                       (right, Qt.AlignmentFlag.AlignRight)):
        end = QLabel(text)
        end.setStyleSheet(f"color: {style.FG_DIM};")
        ends.addWidget(end, alignment=side)
    box.addLayout(ends)
    box.addWidget(slider)


class TissuePanel(QFrame):
    def __init__(self, tissue, on_new_session):
        super().__init__()
        self._tissue = tissue
        self._showing = None
        self.setObjectName("panelCard")
        self.setFixedWidth(260)

        title = QLabel("Tissue now")
        title.setObjectName("sectionTitle")
        self._now_swatch = _swatch(30)
        self._now = QLabel()
        self._now.setStyleSheet("font-size: 21pt; font-weight: 700;")
        now_row = QHBoxLayout()
        now_row.setSpacing(12)
        now_row.addWidget(self._now_swatch)
        now_row.addWidget(self._now, stretch=1)
        self._hint = QLabel()
        self._hint.setWordWrap(True)
        self._hint.setMinimumHeight(48)
        self._hint.setAlignment(Qt.AlignmentFlag.AlignTop)
        self._hint.setStyleSheet(f"color: {style.FG_DIM};")

        found = QLabel("Found so far")
        found.setObjectName("sectionTitle")
        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(8)
        grid.setColumnStretch(1, 1)
        self._rows = {}
        self._listed = {}                        # number -> text on screen
        for number in range(1, TISSUE_MAX + 1):
            row = QWidget()
            row.setStyleSheet("background: transparent;")
            line = QHBoxLayout(row)
            line.setContentsMargins(0, 0, 0, 0)
            box, name, info = _swatch(16), QLabel(), QLabel()
            _paint(box, number)
            name.setText(style.tissue_name(number))
            info.setStyleSheet(f"color: {style.FG_DIM};")
            line.addWidget(box)
            line.addWidget(name)
            line.addStretch()
            line.addWidget(info)
            row.hide()
            grid.addWidget(row, number, 0, 1, 2)
            self._rows[number] = (row, info)

        layers = QCheckBox("Find layers inside one insertion")
        layers.setChecked(TISSUE_FIND_LAYERS)
        layers.setToolTip("On: the tissue may change while the needle goes "
                          "deeper.\nOff: every insertion gets exactly one tissue.")
        layers.toggled.connect(tissue.find_layers)
        self._new = QPushButton("New session")
        self._new.setToolTip("Forget all tissues and start numbering from 1 again")
        self._new.clicked.connect(on_new_session)
        relearn = QPushButton("Re-learn quiet")
        relearn.setToolTip("Hold the needle still in the air and press this if "
                           "silence is shown as a tissue. The tissues are kept.")
        relearn.clicked.connect(tissue.relearn_quiet)

        box = QVBoxLayout(self)
        box.setContentsMargins(14, 10, 14, 14)
        box.setSpacing(8)
        box.addWidget(title)
        box.addLayout(now_row)
        box.addWidget(self._hint)
        box.addSpacing(6)
        box.addWidget(found)
        box.addLayout(grid)
        box.addStretch()
        _add_slider(box, "Fewer tissues", "More tissues", TISSUE_SENSITIVITY,
                    "One tissue got two numbers: move left.\n"
                    "Two tissues share one number: move right.\n"
                    "Everything heard so far is regrouped at once.",
                    tissue.sensitivity)
        _add_slider(box, "Clear contact", "Faint contact, too",
                    CONTACT_SENSITIVITY,
                    "Moving the needle in the air is shown as a tissue: move "
                    "left.\nSoft tissue is shown as quiet: move right.\n"
                    "Works from now on.", tissue.hearing)
        box.addSpacing(4)
        box.addWidget(layers)
        box.addWidget(self._new)
        box.addWidget(relearn)
        self.refresh(0, streaming=False)

    def lock_session(self, recording):
        """No new session while recording: the saved table needs one numbering."""
        self._new.setEnabled(not recording)

    def refresh(self, now, streaming):
        """`now` = sample number being heard."""
        ready, tissues = self._tissue.status()
        label = int(self._tissue.labels_at([now])[0]) if streaming else -1
        if not streaming:
            text, hint = "–", "Plug in the needle, or replay a recording."
        elif not ready:
            text, hint = "Listening…", ("Learning what quiet sounds like. "
                                        "Keep the needle still in the air.")
        elif label <= 0:
            text, hint = "Quiet", "No contact, or the needle is not moving."
        else:
            text, hint = style.tissue_name(label), ""
        if (text, hint) != self._showing:
            self._showing = (text, hint)
            self._now.setText(text)
            self._hint.setText(hint)
            _paint(self._now_swatch, label, filled=label > 0)
        listed = {n: f"{times}×   {seconds:.1f} s"
                  for n, (seconds, times) in tissues.items()}
        if listed != self._listed:
            self._listed = listed
            for number, (row, info) in self._rows.items():
                info.setText(listed.get(number, ""))
                row.setVisible(number in listed)
