"""
tests/test_new_document.py

Opening another file starts a new document in MoleditPy: unsaved work is offered for
saving, the old document is cleared, and undo stops at the structure just opened.
Cancel leaves the window, its file and MoleditPy's document alone.
"""

import importlib.util
import os
import sys
import tempfile
import types
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.dirname(__file__))
import gui_harness
from test_init import StubContext
from test_init import _init_mod as INIT

PACKAGE = "molden_analyzer"
DIALOG = "MoldenAnalyzerDialog"
OPEN = "_open_molden_file"
LOADER = "load_molden_parser"
EXTENSION = ".molden"

G = gui_harness.load_isolated("gui")


def _document_module():
    path = os.path.join(os.path.dirname(__file__), "..", PACKAGE, "document.py")
    spec = importlib.util.spec_from_file_location("document_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


D = _document_module()


class Host:
    """MoleditPy's document as far as opening a file touches it."""

    def __init__(self, keep_document=False):
        self.keep_document = keep_document
        self.log = []
        self.unsaved = True
        self.on_reset = []
        self.init_manager = types.SimpleNamespace(current_file_path="old.pmeprj")
        self.state_manager = types.SimpleNamespace(
            check_unsaved_changes=self._check,
            reset_undo_stack=self._reset_undo_stack,
            update_window_title=lambda: None,
        )
        self.edit_actions_manager = types.SimpleNamespace(clear_all=self._clear_all)

    def _check(self):
        self.log.append("ask")
        return not self.keep_document

    def _clear_all(self, skip_check=False):
        assert skip_check, "the user would be asked twice"
        self.log.append("clear")
        self.init_manager.current_file_path = None
        for handler in self.on_reset:
            handler()

    def _reset_undo_stack(self):
        self.log.append("history")
        self.unsaved = True  # as the real one does

    def set_has_unsaved_changes(self, value):
        self.unsaved = value


class TestDocument(unittest.TestCase):
    def test_the_same_file_under_another_spelling(self):
        self.assertTrue(D.is_same_file("a.out", os.path.abspath("a.out")))
        self.assertFalse(D.is_same_file("a.out", "b.out"))

    def test_a_file_a_molecule_or_a_drawing_is_a_document(self):
        def host(path=None, mol=None, atoms=()):
            return types.SimpleNamespace(
                init_manager=types.SimpleNamespace(current_file_path=path),
                view_3d_manager=types.SimpleNamespace(current_mol=mol),
                state_manager=types.SimpleNamespace(
                    data=types.SimpleNamespace(atoms=atoms)
                ),
            )

        self.assertFalse(D.has_document(host()))
        self.assertFalse(D.has_document(None))
        for document in ({"path": "a.pmeprj"}, {"mol": object()}, {"atoms": (1,)}):
            self.assertTrue(D.has_document(host(**document)), document)

    def test_no_file_is_the_same_as_none(self):
        self.assertFalse(D.is_same_file("a.out", ""))
        self.assertFalse(D.is_same_file("a.out", None))

    def test_a_host_without_a_document_is_left_alone(self):
        for host in (None, object()):
            self.assertTrue(D.confirm_new_document(host))
            D.clear_document(host)
            D.start_history(host)

    def test_the_opened_structure_counts_as_saved(self):
        host = Host()
        D.start_history(host)
        self.assertEqual(host.log, ["history"])
        self.assertFalse(host.unsaved)


class TestLoadInWindow(unittest.TestCase):
    """load_file() of the open analyzer window."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.old, self.new = (
            os.path.join(folder.name, name + EXTENSION) for name in ("old", "new")
        )
        for path in (self.old, self.new):
            with open(path, "w", encoding="utf-8") as handle:
                handle.write("read by a stand-in")
        self.dlg = getattr(G, DIALOG)(
            MagicMock(), MagicMock(data={}), self.old, MagicMock()
        )
        self.old_parser = self.dlg.parser
        self.parser = MagicMock(data={})
        self.draw = self.patch(self.dlg, "load_structure_3d")
        self.patch(self.dlg, "update_file_info_labels")
        self.patch(self.dlg, "update_button_states")
        self.patch(G, "notify")
        self.box = self.patch(G, "QMessageBox")
        self.load = self.patch(G, LOADER, return_value=self.parser)

    def patch(self, target, name, **kwargs):
        patcher = patch.object(target, name, **kwargs)
        self.addCleanup(patcher.stop)
        return patcher.start()

    def host(self, **kwargs):
        host = self.dlg.mw = Host(**kwargs)
        self.draw.side_effect = lambda **_kwargs: host.log.append(
            ("draw", host.init_manager.current_file_path)
        )
        return host

    def test_another_file_replaces_the_document(self):
        host = self.host()
        self.dlg.load_file(self.new)
        self.assertEqual(host.log, ["ask", "clear", ("draw", self.new), "history"])
        self.assertFalse(host.unsaved)
        self.assertIs(self.dlg.parser, self.parser)

    def test_cancel_keeps_everything(self):
        host = self.host(keep_document=True)
        child = MagicMock()
        self.dlg.mo_dlg = child
        self.dlg.load_file(self.new)
        self.assertEqual(host.log, ["ask"])
        self.assertEqual(host.init_manager.current_file_path, "old.pmeprj")
        self.assertIs(self.dlg.parser, self.old_parser)
        self.assertEqual(self.dlg.file_path, self.old)
        child.close.assert_not_called()

    def test_reading_the_same_file_again_keeps_the_document(self):
        host = self.host()
        self.dlg.reload_file()
        self.assertEqual(host.log, [("draw", self.old)])
        self.assertIs(self.dlg.parser, self.parser)

    def test_a_cancelled_or_failed_read_keeps_the_document(self):
        for outcome in ({"return_value": None}, {"side_effect": OSError("no")}):
            with self.subTest(outcome=outcome):
                host = self.host()
                self.load.configure_mock(**{"side_effect": None, **outcome})
                with patch.object(G, "logging"):
                    self.dlg.load_file(self.new)
                self.assertNotIn("clear", host.log)
                self.assertEqual(host.init_manager.current_file_path, "old.pmeprj")
                self.assertIs(self.dlg.parser, self.old_parser)

    def test_the_reset_does_not_close_the_window_that_opens_the_file(self):
        host = self.host()
        context = StubContext()
        context.get_main_window = lambda: host
        context.get_window = lambda _name: self.dlg
        self.patch(self.dlg, "close")
        host.on_reset.append(lambda: INIT._on_document_reset(context))
        with patch.dict(
            sys.modules,
            {
                f"{INIT.__package__}.utils": types.SimpleNamespace(
                    clear_atom_color_overrides=MagicMock()
                )
            },
        ):
            self.dlg.load_file(self.new)
            self.dlg.close.assert_not_called()
            self.assertFalse(self.dlg.opening)
            # File > New still does.
            INIT._on_document_reset(context)
        self.dlg.close.assert_called_once()


class TestOpenFromHost(unittest.TestCase):
    """MoleditPy's Import menu, command line and drag and drop."""

    def setUp(self):
        self.path = os.path.abspath("new" + EXTENSION)
        self.window = MagicMock()
        self.dialog = MagicMock(return_value=self.window)
        self.load = MagicMock(return_value=MagicMock())
        self.host = Host()
        self.window.load_structure_3d.side_effect = lambda **_kwargs: (
            self.host.log.append("draw")
        )
        self.context = StubContext()
        self.context.moleditpy_version = "5.4.0"
        self.context.get_main_window = lambda: self.host
        self.windows = {}
        self.context.get_window = self.windows.get
        self.context.register_window = self.windows.__setitem__
        for patcher in (
            patch.dict(sys.modules, self.modules()),
            patch.object(INIT, "QApplication", create=True),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def modules(self):
        def sync(mw, path, _context=None):
            mw.log.append("name")
            mw.init_manager.current_file_path = path

        package = INIT.__package__
        return {
            f"{package}.document": D,
            f"{package}.gui": types.SimpleNamespace(**{DIALOG: self.dialog}),
            f"{package}.loading": types.SimpleNamespace(
                **{LOADER: self.load}, LoadBusy=RuntimeError
            ),
            f"{package}.utils": types.SimpleNamespace(
                clear_atom_color_overrides=MagicMock(), sync_main_window_file=sync
            ),
        }

    def open(self):
        return getattr(INIT, OPEN)(self.path, self.context)

    def existing(self, file_path, closes=True):
        window = self.windows["analyzer"] = MagicMock()
        window.file_path = file_path

        def close():
            if closes:
                self.windows.pop("analyzer", None)
            return closes

        window.close.side_effect = close
        return window

    def test_the_document_is_replaced_before_it_gets_its_name(self):
        self.assertIs(self.open(), True)
        self.assertEqual(self.host.log, ["ask", "clear", "name", "draw", "history"])
        self.assertFalse(self.host.unsaved)
        self.assertEqual(self.host.init_manager.current_file_path, self.path)

    def test_cancel_keeps_the_open_window_and_its_file(self):
        self.host.keep_document = True
        window = self.existing(os.path.abspath("old" + EXTENSION))
        self.assertIs(self.open(), False)
        self.assertEqual(self.host.log, ["ask"])
        self.assertEqual(self.host.init_manager.current_file_path, "old.pmeprj")
        window.close.assert_not_called()
        self.dialog.assert_not_called()

    def test_a_window_that_stays_open_keeps_the_document(self):
        self.existing(os.path.abspath("old" + EXTENSION), closes=False)
        self.assertIs(self.open(), False)
        self.assertEqual(self.host.log, ["ask"])

    def test_the_same_file_opened_again_keeps_the_document(self):
        self.existing(self.path)
        self.assertIs(self.open(), True)
        self.assertEqual(self.host.log, ["name", "draw"])

    def opener(self):
        patcher = patch.object(INIT, "_is_molden_file", return_value=True)
        patcher.start()
        self.addCleanup(patcher.stop)
        openers = {}
        self.context.register_file_opener = lambda ext, callback, priority=0: (
            openers.__setitem__(ext, callback)
        )
        INIT.initialize(self.context)
        return openers[EXTENSION]

    def assert_kept(self):
        opener = self.opener()
        self.assertIs(opener(self.path), False)
        # Before 5.2.0 a host takes False as opened, and would name the document.
        self.context.moleditpy_version = "5.1.0"
        with self.assertRaises(ValueError):
            opener(self.path)
        self.assertEqual(self.host.init_manager.current_file_path, "old.pmeprj")
        self.assertNotIn("clear", self.host.log)

    def test_the_opener_tells_the_host_that_the_document_was_kept(self):
        self.host.keep_document = True
        self.assert_kept()

    def test_a_cancelled_read_does_not_rename_the_document(self):
        self.load.return_value = None
        self.assert_kept()

    def test_the_opener_reports_an_opened_file(self):
        self.assertIs(self.opener()(self.path), True)

    def test_a_failed_read_at_the_start_is_not_passed_on(self):
        # The next opener for the extension would be asked about a False.
        self.host.init_manager.current_file_path = None
        self.load.return_value = None
        self.assertIsNone(self.opener()(self.path))


if __name__ == "__main__":
    unittest.main()
