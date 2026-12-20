"""Tests for fixed_theme.py (light palette and eventFilter enforcement)."""

import unittest
from unittest.mock import MagicMock

from . import gui_harness

FT = gui_harness.load_isolated("fixed_theme")


class _FakeWidget(FT.QWidget):
    """Minimal QWidget subclass that tracks styleSheet, palette, and eventFilter."""

    def __init__(self, sheet="", children=()):
        super().__init__()
        self._sheet = sheet
        self._children = list(children)
        self.palettes = []
        self.sheets = []
        self.filters = []

    def styleSheet(self):
        return self._sheet

    def setStyleSheet(self, sheet):
        self._sheet = sheet
        self.sheets.append(sheet)

    def setPalette(self, pal):
        self.palettes.append(pal)

    def installEventFilter(self, flt):
        self.filters.append(flt)

    def findChildren(self, _cls):
        return list(self._children)


class TestFixedPalette(unittest.TestCase):
    def test_fixed_palette_sets_active_inactive_and_general_roles(self):
        pal = FT.fixed_palette()
        # 2 groups * 6 roles + 6 general roles = 18 setColor calls.
        self.assertEqual(pal.setColor.call_count, 18)


class TestFixedTheme(unittest.TestCase):
    def test_init_styles_root_and_applies_palette_to_unstyled_children(self):
        plain_child = _FakeWidget(sheet="")
        styled_child = _FakeWidget(sheet="color: red;")
        root = _FakeWidget(
            sheet="QDialog { background: white; }", children=[plain_child, styled_child]
        )

        theme = FT.FixedTheme(root)

        self.assertIn(FT.FIXED_STYLESHEET, root.styleSheet())
        self.assertIn("QDialog { background: white; }", root.styleSheet())
        self.assertEqual(root.filters, [theme])
        self.assertEqual(len(root.palettes), 1)
        # Plain child gets palette; already-styled child keeps its stylesheet colors.
        self.assertEqual(plain_child.filters, [theme])
        self.assertEqual(len(plain_child.palettes), 1)
        self.assertEqual(styled_child.filters, [theme])
        self.assertEqual(styled_child.palettes, [])

    def test_show_event_restyles_root_only_once(self):
        root = _FakeWidget(sheet="")
        theme = FT.FixedTheme(root)
        root.sheets.clear()

        show_ev = MagicMock()
        show_ev.type.return_value = FT.QEvent.Type.Show

        self.assertFalse(theme.eventFilter(root, show_ev))
        self.assertEqual(root.sheets, ["", theme._sheet])

        # Second Show event is a no-op.
        root.sheets.clear()
        self.assertFalse(theme.eventFilter(root, show_ev))
        self.assertEqual(root.sheets, [])

    def test_child_polished_event_themes_widget_and_descendants_only(self):
        root = _FakeWidget(sheet="")
        theme = FT.FixedTheme(root)

        grandchild = _FakeWidget(sheet="")
        child = _FakeWidget(sheet="", children=[grandchild])
        ev = MagicMock()
        ev.type.return_value = FT.QEvent.Type.ChildPolished
        ev.child.return_value = child

        self.assertFalse(theme.eventFilter(root, ev))
        self.assertEqual(child.filters, [theme])
        self.assertEqual(len(child.palettes), 1)
        self.assertEqual(grandchild.filters, [theme])
        self.assertEqual(len(grandchild.palettes), 1)

        # Non-QWidget child is ignored safely.
        non_widget = object()
        ev.child.return_value = non_widget
        self.assertFalse(theme.eventFilter(root, ev))


if __name__ == "__main__":
    unittest.main()
