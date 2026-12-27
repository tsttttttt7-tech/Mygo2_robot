"""Turns the number keys into labels while labeling is on.

    press 1       the needle is in T1 from now on
    release 1     T1 ends
    Backspace     deletes the last label

The keys work wherever the window has its focus. A key that is still down when somebody
switches to another program counts as released, because nobody would tell us.
"""
import unicodedata

from PyQt6.QtCore import QEvent, QObject, Qt, pyqtSignal
from PyQt6.QtWidgets import QApplication

from config import TISSUE_MAX

COMMAND = (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.MetaModifier
           | Qt.KeyboardModifier.AltModifier)


def number_of(event):
    """1 to 8 for a number key, also on an Arabic keyboard, else None."""
    key = event.key()
    for sign in (event.text(), chr(key) if 0 < key < 0x10FFFF else ""):
        if len(sign) == 1 and unicodedata.decimal(sign, 0) in range(1, TISSUE_MAX + 1):
            return unicodedata.decimal(sign)
    return None


class LabelKeys(QObject):
    changed = pyqtSignal()               # a label began, ended or was deleted

    def __init__(self, window, labels, moment):
        """labels: LiveLabels. moment(): the sample a key that moves now stands for."""
        super().__init__(window)
        self._window, self._labels, self._moment = window, labels, moment
        self._on = False

    @property
    def on(self):
        return self._on

    @on.setter
    def on(self, on):
        app = QApplication.instance()
        if on and not self._on:
            app.installEventFilter(self)
        elif not on and self._on:
            app.removeEventFilter(self)
            self._let_go()
        self._on = on

    def _let_go(self):
        if self._labels.now is not None:
            self._labels.release_all(self._moment())
            self.changed.emit()

    def eventFilter(self, thing, event):
        kind = event.type()
        if kind == QEvent.Type.WindowDeactivate and thing is self._window:
            self._let_go()
        if kind not in (QEvent.Type.KeyPress, QEvent.Type.KeyRelease) \
                or not self._window.isActiveWindow():
            return False
        press = kind == QEvent.Type.KeyPress
        if event.modifiers() & COMMAND:      # a command like Cmd+Q, not a label. (While
            self._let_go()                   # Cmd is down, macOS does not tell about
            return False                     # other keys that are released)
        delete = event.key() in (Qt.Key.Key_Backspace, Qt.Key.Key_Delete)
        tissue = number_of(event)
        if tissue is None and not delete:
            return False
        if event.isAutoRepeat():             # it is only being held down
            return True
        if delete and press:
            self._labels.undo(self._moment())
        elif tissue and press:
            self._labels.press(tissue, self._moment())
        elif tissue:
            self._labels.release(tissue, self._moment())
        self.changed.emit()
        return True
