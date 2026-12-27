"""The card on the right: which tissue is the needle in now, and which tissues
have been found so far. It doubles as the color legend of the timeline."""
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QKeySequence, QShortcut
from PyQt6.QtWidgets import (QCheckBox, QFrame, QGridLayout, QHBoxLayout,
                             QLabel, QPushButton, QVBoxLayout, QWidget)

import style
from config import LAYER_BY_BUTTON, TISSUE_FIND_LAYERS, TISSUE_MAX
from tissue_methods import METHODS

METHOD_TEXT = {"vact": "1  VACT", "va": "2  VA", "rocket": "3  ROCKET picture filters",
               "bayes": "4  Bayesian change points"}
METHOD_TIP = ("Which method decides about the tissues? VACT did best on new sessions, the "
              "others are\na second opinion. All four run all the time, so everything on the screen "
              "gets the colors of the other method at once,\nalso while the picture is "
              "frozen. The numbers (Tissue 1, 2 ...) belong to each method alone.\n"
              "The keys 1 to 4 do the same as this list, unless labeling is on.")
SHORT = {"vact": "VACT", "va": "VA", "rocket": "ROCKET", "bayes": "Bayesian"}


def _swatch(size):
    box = QLabel()
    box.setFixedSize(size, size)
    return box


def _paint(box, label, filled=True):
    color = style.tissue_color(label)
    fill = color if filled else "transparent"
    box.setStyleSheet(f"background: {fill}; border: 2px solid {color};"
                      " border-radius: 4px;")


class TissuePanel(QFrame):
    method_changed = pyqtSignal()

    def __init__(self, tissue, on_new_session, on_relearn_quiet):
        super().__init__()
        self._tissue = tissue
        self._showing = None
        self._held = {}
        self.setObjectName("panelCard")
        self.setFixedWidth(260)

        which = QLabel("Method")
        which.setObjectName("sectionTitle")
        self._method = style.DropDown()
        for name in METHODS:
            self._method.addItem(METHOD_TEXT[name], name)
        self._method.setToolTip(METHOD_TIP)
        self._method.setCurrentIndex(METHODS.index(tissue.method))
        self._method.currentIndexChanged.connect(self._on_method)
        self._keys = [QShortcut(QKeySequence(str(k + 1)), self, activated=lambda k=k:
                                self._method.setCurrentIndex(k))
                      for k in range(len(METHODS))]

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

        # what a person says (only while labeling)
        self._person = QWidget()
        self._person.setStyleSheet("background: transparent;")
        rows = QGridLayout(self._person)
        rows.setContentsMargins(0, 0, 0, 4)
        rows.setVerticalSpacing(2)
        desired = QLabel("Desired")
        desired.setObjectName("sectionTitle")
        self._held_swatch, self._held_name = _swatch(16), QLabel()
        held = QHBoxLayout()
        held.setSpacing(8)
        held.addWidget(self._held_swatch)
        held.addWidget(self._held_name, stretch=1)
        rows.addWidget(desired, 0, 0)
        rows.addLayout(held, 0, 1, 1, 2)
        agree = QLabel("Agrees with you")
        agree.setObjectName("sectionTitle")
        agree.setToolTip("Share of your labeled time in which the method shows the tissue\n"
                         "that belongs to your label. The numbers may differ: only the\n"
                         "same things must get the same number.")
        rows.setRowMinimumHeight(1, 24)
        rows.addWidget(agree, 1, 0, 1, 3, Qt.AlignmentFlag.AlignBottom)
        self._agree = {}
        for i, name in enumerate(METHODS):               # 94 %
            self._agree[name] = QLabel()                 # VA
            self._agree[name].setStyleSheet("font-weight: 600;")
            who = QLabel(SHORT[name])
            who.setStyleSheet(f"color: {style.FG_DIM};")
            rows.addWidget(self._agree[name], 2, i)
            rows.addWidget(who, 3, i)
            rows.setColumnStretch(i, 1)
        self._person.hide()

        found = QLabel("Found so far")
        found.setObjectName("sectionTitle")
        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(8)
        grid.setColumnStretch(1, 1)
        self._rows, self._names = {}, {}
        self._listed = {}                        # number -> text on screen
        for number in range(1, TISSUE_MAX + 1):
            row = QWidget()
            row.setStyleSheet("background: transparent;")
            line = QHBoxLayout(row)
            line.setContentsMargins(0, 0, 0, 0)
            box, name, info = _swatch(16), QLabel(), QLabel()
            _paint(box, number)
            name.setText(self._called(number))
            info.setStyleSheet(f"color: {style.FG_DIM};")
            line.addWidget(box)
            line.addWidget(name)
            line.addStretch()
            line.addWidget(info)
            row.hide()
            grid.addWidget(row, number, 0, 1, 2)
            self._rows[number] = (row, info)
            self._names[number] = name

        layers = QCheckBox("Find layers inside one insertion")
        layers.setChecked(TISSUE_FIND_LAYERS)
        layers.setToolTip("On: the tissue may change while the needle goes "
                          "deeper.\nOff: every insertion gets exactly one tissue.")
        layers.toggled.connect(tissue.find_layers)
        button = QCheckBox("BOOT button = new layer")
        button.setChecked(LAYER_BY_BUTTON)
        button.setToolTip("On: press BOOT on the needle board when the needle enters "
                          "a new layer.\nFrom the first press in an insertion on, only "
                          "your presses are borders there.\nOff: a press only draws "
                          "a white line.")
        button.toggled.connect(tissue.button_is_layer)
        self._new = QPushButton("New session")
        self._new.setToolTip("Forget all tissues and start numbering from 1 again")
        self._new.clicked.connect(on_new_session)
        relearn = QPushButton("Re-learn quiet")
        relearn.setToolTip("Hold the needle still in the air and press this if "
                           "silence is shown as a tissue. The tissues are kept.")
        relearn.clicked.connect(on_relearn_quiet)

        box = QVBoxLayout(self)
        box.setContentsMargins(14, 10, 14, 14)
        box.setSpacing(8)
        box.addWidget(which)
        box.addWidget(self._method)
        box.addSpacing(6)
        box.addWidget(title)
        box.addLayout(now_row)
        box.addWidget(self._hint)
        box.addSpacing(6)
        box.addWidget(self._person)
        box.addWidget(found)
        box.addLayout(grid)
        box.addStretch()
        box.addWidget(layers)
        box.addWidget(button)
        box.addWidget(self._new)
        box.addWidget(relearn)
        self.refresh(0, streaming=False)
        self.show_person(None, {})

    def _called(self, number):
        return self._tissue.name(number) or style.tissue_name(number)

    def _on_method(self):
        self._tissue.method = self._method.currentData()
        for number, text in self._names.items():
            text.setText(self._called(number))
        self.method_changed.emit()

    # --- labels of a person ---------------------------------------------------------
    def labeling(self, on, shown):
        """on: the number keys are labels now, not methods. shown: there are labels."""
        for key in self._keys:
            key.setEnabled(not on)
        self._person.setVisible(shown)

    def show_person(self, held, scores):
        """held: the tissue whose key is down, or None. scores: {method: Score or None}"""
        _paint(self._held_swatch, held or 0, filled=held is not None)
        self._held_name.setText("–" if held is None else f"T{held}")
        for name, text in self._agree.items():
            score = scores.get(name)
            text.setText("–" if score is None else f"{100 * score.right:.0f} %")
        score = scores.get(self._tissue.method)          # Tissue 2 = T3
        for number, text in self._names.items():
            label = score.same.get(number) if score else None
            text.setText(self._called(number) + (f" = T{label}" if label else ""))

    def lock_session(self, recording):
        """No new session while recording: the saved table needs one numbering."""
        self._new.setEnabled(not recording)

    def _found(self, now, method=None):
        ready, tissues = self._tissue.status(method)
        return ready, tissues, int(self._tissue.labels_at([now], method)[0])

    def refresh(self, now, streaming):
        """`now` = sample number being heard."""
        self._show(streaming, *self._found(now))

    def hold(self, now):
        """The picture is frozen: keep what every method has found up to here."""
        self._held = {m: self._found(now, m) for m in METHODS}

    def show_held(self):
        """Another method was chosen while the picture is frozen."""
        if self._held:
            self._show(True, *self._held[self._tissue.method])

    def _show(self, streaming, ready, tissues, label):
        """label: the tissue now."""
        if not streaming:
            label = -1
            text, hint = "–", "Plug in the needle, or replay a recording."
        elif not ready:
            text, hint = "Listening…", ("Learning what quiet sounds like. "
                                        "Keep the needle still in the air.")
        elif label <= 0:
            text, hint = "Quiet", "No contact, or the needle is not moving."
        else:
            text, hint = self._called(label), ""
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
