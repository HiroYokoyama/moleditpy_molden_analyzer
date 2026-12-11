"""Keep the analyzer windows light whatever the OS theme.

The analyzer windows are designed for a light palette: in dark mode the
operating system's dark palette turned them black and left text white on light
backgrounds. A palette set on the main window alone does not reach its widgets,
because Qt's Windows 11 style registers dark per-class palettes, which take
precedence over inheritance. So every widget in the window, and in each
analysis dialog parented to it, is given the light palette itself.
"""

from PySide6.QtCore import QEvent, QObject
from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QWidget

FIXED_WINDOW = "#f3f3f3"
FIXED_TEXT = "#000000"
FIXED_DISABLED_TEXT = "#787878"
# Style-sheet colors are not taken from the palette, so text that a widget's
# own style sheet leaves uncolored needs a rule of its own.
FIXED_STYLESHEET = (
    f"QWidget {{ color: {FIXED_TEXT}; }}"
    f" QWidget:disabled {{ color: {FIXED_DISABLED_TEXT}; }}"
)


def fixed_palette() -> QPalette:
    """The light palette the analyzer windows always use."""
    palette = QPalette(QColor(FIXED_WINDOW))
    for group in (QPalette.ColorGroup.Active, QPalette.ColorGroup.Inactive):
        for role, color in (
            (QPalette.ColorRole.WindowText, FIXED_TEXT),
            (QPalette.ColorRole.Text, FIXED_TEXT),
            (QPalette.ColorRole.ButtonText, FIXED_TEXT),
            (QPalette.ColorRole.Button, "#ffffff"),
            (QPalette.ColorRole.Highlight, "#0067c0"),
            (QPalette.ColorRole.Link, "#003e92"),
        ):
            palette.setColor(group, role, QColor(color))
    for role, color in (
        (QPalette.ColorRole.Base, "#ffffff"),
        (QPalette.ColorRole.AlternateBase, "#f7f7f7"),
        (QPalette.ColorRole.HighlightedText, "#ffffff"),
        (QPalette.ColorRole.ToolTipBase, "#ffffdc"),
        (QPalette.ColorRole.ToolTipText, FIXED_TEXT),
        (QPalette.ColorRole.PlaceholderText, FIXED_DISABLED_TEXT),
    ):
        palette.setColor(role, QColor(color))
    return palette


class FixedTheme(QObject):
    """Gives a window, and every widget later polished inside it, the fixed palette.

    Create it once the window's own widgets exist. Its style-sheet rules are
    prepended, so the window's own rules still win where they overlap.
    """

    def __init__(self, root):
        super().__init__(root)
        self._palette = fixed_palette()
        self._root = root
        self._sheet = f"{FIXED_STYLESHEET} {root.styleSheet()}"
        self._restyled = False
        root.setStyleSheet(self._sheet)
        root.installEventFilter(self)
        root.setPalette(self._palette)
        self._apply_tree(root)

    def _apply_tree(self, widget):
        for child in widget.findChildren(QWidget):
            self._apply(child)

    def _apply(self, widget):
        widget.installEventFilter(self)
        # A widget with its own style sheet takes its colors from it; a palette
        # set here would override them.
        if not widget.styleSheet():
            widget.setPalette(self._palette)

    def eventFilter(self, obj, event):  # pylint: disable=invalid-name
        """Theme each widget as it is polished, so later dialogs are covered too."""
        if obj is self._root and event.type() == QEvent.Type.Show:
            if not self._restyled:
                # Widgets polished against the window's earlier style sheet keep
                # its colors until the sheet is cleared and set again once shown.
                self._restyled = True
                self._root.setStyleSheet("")
                self._root.setStyleSheet(self._sheet)
        elif event.type() == QEvent.Type.ChildPolished:
            child = event.child()
            if isinstance(child, QWidget):
                self._apply(child)
                self._apply_tree(child)
        return False
