"""Electron density, spin density and electrostatic potential window."""

import glob
import logging
import os
import tempfile
import uuid
import zipfile

import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QProgressDialog,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
)

from ._qt_callbacks import connect_queued
from .density import (
    ClippedSurfaceError,
    DensityEngine,
    IncompleteOrbitalsError,
    fingerprint,
    orbital_norms,
    reaches_edge,
)
from .density_source import UnknownChargesError, molecular_charge, occupied
from .mo_analysis import _RUNNING_WORKERS, MODialog, to_canonical_coefficients
from .mo_engine import (
    CANCELLED,
    CalcWorker,
    read_generation_settings,
)
from .settings import load_section, save_section

try:
    from .esp_view import (
        ACTOR,
        COLORMAPS,
        PotentialWorker,
        clear_potential,
        density_surface,
        draw_potential,
    )
    from .vis import CubeVisualizer
except ImportError:  # no pyvista: the window opens but draws nothing
    ACTOR = "density_potential"
    COLORMAPS = ("jet_r",)
    PotentialWorker = clear_potential = density_surface = draw_potential = None
    CubeVisualizer = None

HARTREE_TO_KCAL = 627.5094740631
ELECTRON, SPIN, POTENTIAL = "electron_density", "spin_density", "potential"
#: The potential has a density of its own, as its grid is set separately.
CUBES = {ELECTRON: ELECTRON, SPIN: SPIN, POTENTIAL: "potential_density"}
_UNREADABLE = "The saved cube file could not be read. Press Regenerate."
KINDS = (
    (ELECTRON, "Electron density"),
    (SPIN, "Spin density"),
    (POTENTIAL, "Electrostatic potential (ESP)"),
)
_NOTES = {
    ELECTRON: "Density of all orbitals in the file, weighted by their occupations.",
    SPIN: "Alpha minus beta density.",
    POTENTIAL: "Potential of nuclei and electrons on the isosurface of the electron "
    "density.",
}
_COMMON = {"style": "Surface", "smooth": True, "grid": 60, "margin": 4.0}
#: Settings of each kind; isovalues in e/Bohr^3.
DEFAULTS = {
    ELECTRON: {**_COMMON, "iso": 0.02, "opacity": 0.5, "color_p": "#2e8b8b"},
    SPIN: {
        **_COMMON,
        "iso": 0.005,
        "opacity": 0.5,
        "color_p": "#ff0000",
        "color_n": "#0000ff",
    },
    POTENTIAL: {**_COMMON, "iso": 0.002, "opacity": 0.5, "cmap": COLORMAPS[0]},
}
_PREFIX = "density_iso"
_ACTORS = (f"{_PREFIX}_p", f"{_PREFIX}_n", ACTOR)
_SAME_ATOM = 0.01  # Angstrom
_ELSEWHERE = (
    "The 3D view shows another structure. The picture comes back with the one that the "
    "density belongs to."
)
_CLIPPED = (
    "\nThe surface is cut off by the grid. Increase the margin and press Regenerate."
)


def same_geometry(mol, coords):
    """Whether the RDKit molecule *mol* has its atoms at *coords* (Angstrom)."""
    if mol is None or mol.GetNumConformers() == 0:
        return False
    positions = np.asarray(mol.GetConformer().GetPositions(), dtype=float)
    expected = np.asarray(coords, dtype=float)
    return positions.shape == expected.shape and bool(
        np.allclose(positions, expected, rtol=0.0, atol=_SAME_ATOM)
    )


class DensityDialog(QDialog):
    """Computes and draws one density or the potential, each with its own settings."""

    # The basis set and the cube folder are those of the orbital window.
    get_engine = MODialog.get_engine
    get_cube_path = MODialog.get_cube_path
    _coefficient_factors = MODialog._coefficient_factors

    def __init__(self, parent):
        super().__init__(parent)
        self.parent_dlg = parent
        self.setWindowTitle("Electron Density / ESP")
        self.resize(430, 420)
        self.settings_file = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "settings.json"
        )
        self.settings = {kind: dict(values) for kind, values in DEFAULTS.items()}
        saved = load_section(self.settings_file, "density_settings")
        for kind, values in self.settings.items():
            if isinstance(saved, dict) and isinstance(saved.get(kind), dict):
                values.update({k: v for k, v in saved[kind].items() if k in values})
        self.kind = ELECTRON
        self.results = {}  # kind -> cube path, or the dict of a potential
        self.worker = None
        self.progress_dialog = None
        self._is_closing = False
        self._result = ("", None)  # text and grid of what is drawn
        self._cancelled = False
        self._charge = 0  # of the molecule, for the potential
        self._refused_iso = None
        self._loading = False
        self._hidden = False  # while the 3D view shows another structure
        self._drawn = []  # names of the actors on screen
        self._coords = {}  # of the structure that each result belongs to
        self._build()
        self._load_controls()
        self.timer = QTimer(self)
        self.timer.setInterval(250)
        self.timer.timeout.connect(self.follow_host)
        self.timer.start()

    # -- window ------------------------------------------------------------

    def _build(self):
        layout = QVBoxLayout(self)
        row = QHBoxLayout()
        row.addWidget(QLabel("Show:"))
        self.combo_kind = QComboBox()
        self.kinds = [
            (kind, label)
            for kind, label in KINDS
            if kind != SPIN or self._has_beta_orbitals()
        ]
        self.combo_kind.addItems([label for _kind, label in self.kinds])
        self.combo_kind.currentIndexChanged.connect(self.on_kind_selected)
        row.addWidget(self.combo_kind, 1)
        layout.addLayout(row)
        self.lbl_note = QLabel("")
        self.lbl_note.setWordWrap(True)
        layout.addWidget(self.lbl_note)

        display = QGroupBox("Display")
        form = QFormLayout(display)
        self.spin_iso = self._spin(0.0001, 10.0, 4, 0.001)
        # Later, so that a click that took the focus is seen first.
        self.spin_iso.editingFinished.connect(
            lambda: QTimer.singleShot(0, self._isovalue_entered)
        )
        form.addRow("Isovalue (e/Bohr³):", self.spin_iso)
        self.spin_opacity = self._spin(0.0, 1.0, 2, 0.1)
        form.addRow("Opacity:", self.spin_opacity)
        style = QHBoxLayout()
        self.combo_style = QComboBox()
        self.combo_style.addItems(["Surface", "Wireframe", "Points"])
        self.combo_style.currentTextChanged.connect(self.redraw)
        self.check_smooth = QCheckBox("Smooth shading")
        self.check_smooth.toggled.connect(self.redraw)
        style.addWidget(self.combo_style)
        style.addWidget(self.check_smooth)
        form.addRow("Style:", style)

        colors = QHBoxLayout()
        self.btn_color_p = QPushButton("Positive")
        self.btn_color_p.setAutoDefault(False)
        self.btn_color_p.clicked.connect(lambda: self._pick_color("color_p"))
        self.btn_color_n = QPushButton("Negative")
        self.btn_color_n.setAutoDefault(False)
        self.btn_color_n.clicked.connect(lambda: self._pick_color("color_n"))
        colors.addWidget(self.btn_color_p)
        colors.addWidget(self.btn_color_n)
        self.lbl_colors = QLabel("Color:")
        form.addRow(self.lbl_colors, colors)

        self.combo_cmap = QComboBox()
        self.combo_cmap.addItems(list(COLORMAPS))
        self.combo_cmap.currentTextChanged.connect(self.redraw)
        self.lbl_cmap = QLabel("Color map:")
        form.addRow(self.lbl_cmap, self.combo_cmap)
        limits = QHBoxLayout()
        self.spin_vmin = self._spin(-1000.0, 1000.0, 4, 0.005)
        self.spin_vmax = self._spin(-1000.0, 1000.0, 4, 0.005)
        self.btn_fit = QPushButton("Fit to Surface")
        self.btn_fit.setAutoDefault(False)
        self.btn_fit.clicked.connect(self.fit_range)
        self.lbl_limits = QLabel("Min / max (a.u.):")
        for widget in (self.spin_vmin, self.spin_vmax, self.btn_fit):
            limits.addWidget(widget)
        form.addRow(self.lbl_limits, limits)
        layout.addWidget(display)

        grid = QGroupBox("Calculation")
        form = QFormLayout(grid)
        self.spin_pts = QSpinBox()
        self.spin_pts.setRange(20, 200)
        self.spin_pts.setSuffix(" pts")
        form.addRow("Grid resolution (x, y, z):", self.spin_pts)
        self.spin_margin = QDoubleSpinBox()
        self.spin_margin.setRange(1.0, 20.0)
        self.spin_margin.setSuffix(" Å")
        form.addRow("Margin:", self.spin_margin)
        layout.addWidget(grid)

        self.spin_pts.valueChanged.connect(self._show_result)
        self.spin_margin.valueChanged.connect(self._show_result)
        self.lbl_result = QLabel("")
        self.lbl_result.setWordWrap(True)
        layout.addWidget(self.lbl_result)
        layout.addStretch()
        buttons = QHBoxLayout()
        self.btn_calculate = QPushButton("Calculate && Show")
        # Enter in a number field must not start a calculation as well.
        self.btn_calculate.setAutoDefault(False)
        self.btn_calculate.clicked.connect(self.calculate)
        self.btn_regenerate = QPushButton("Regenerate")
        self.btn_regenerate.setAutoDefault(False)
        self.btn_regenerate.setToolTip(
            "Calculate again with the grid above, replacing the saved result."
        )
        self.btn_regenerate.clicked.connect(self.regenerate)
        close = QPushButton("Close")
        close.setAutoDefault(False)
        close.clicked.connect(self.close)
        buttons.addWidget(self.btn_calculate)
        buttons.addWidget(self.btn_regenerate)
        buttons.addStretch()
        buttons.addWidget(close)
        layout.addLayout(buttons)

    def _spin(self, low, high, decimals, step):
        spin = QDoubleSpinBox()
        spin.setDecimals(decimals)
        spin.setRange(low, high)
        spin.setSingleStep(step)
        spin.setKeyboardTracking(False)
        spin.valueChanged.connect(self.redraw)
        return spin

    @property
    def _data(self):
        return self.parent_dlg.parser.data

    def _has_beta_orbitals(self):
        orbitals = (self._data.get("mo_coeffs") or {}).values()
        return any(orbital.get("spin") == "beta" for orbital in orbitals)

    # -- settings ----------------------------------------------------------

    def _load_controls(self):
        """Fill the controls from the settings of the current kind."""
        values = self.settings[self.kind]
        self._loading = True
        try:
            self.spin_iso.setValue(float(values["iso"]))
            self.spin_opacity.setValue(float(values["opacity"]))
            self.combo_style.setCurrentText(str(values["style"]))
            self.check_smooth.setChecked(bool(values["smooth"]))
            self.spin_pts.setValue(int(values["grid"]))
            self.spin_margin.setValue(float(values["margin"]))
            if values.get("cmap") in COLORMAPS:
                self.combo_cmap.setCurrentText(values["cmap"])
        except (TypeError, ValueError) as e:
            logging.warning("Density: bad value in the saved settings: %s", e)
        finally:
            self._loading = False
        for key, button in (
            ("color_p", self.btn_color_p),
            ("color_n", self.btn_color_n),
        ):
            button.setVisible(key in values)
            button.setEnabled(key in values)
            if key in values:
                button.setStyleSheet(f"background-color: {values[key]}; color: white;")
        self.btn_color_p.setText("Positive" if self.kind == SPIN else "Change...")
        self.lbl_colors.setVisible(self.kind != POTENTIAL)
        for widget in (
            self.lbl_cmap,
            self.combo_cmap,
            self.lbl_limits,
            self.spin_vmin,
            self.spin_vmax,
            self.btn_fit,
        ):
            widget.setVisible(self.kind == POTENTIAL)
        self.lbl_note.setText(_NOTES[self.kind])

    def _store_controls(self):
        """Keep the controls' values as the settings of the current kind."""
        values = self.settings[self.kind]
        values.update(
            iso=self.spin_iso.value(),
            opacity=self.spin_opacity.value(),
            style=self.combo_style.currentText(),
            smooth=self.check_smooth.isChecked(),
            grid=self.spin_pts.value(),
            margin=self.spin_margin.value(),
        )
        if self.kind == POTENTIAL:
            values["cmap"] = self.combo_cmap.currentText()
        save_section(self.settings_file, "density_settings", self.settings)

    def on_kind_selected(self, index):
        """Switch to the settings, and to the picture if there is one, of a kind."""
        self._store_controls()
        self.kind = self.kinds[index][0]
        self._load_controls()
        self._show_result("")
        self._clear()
        self._hidden = False
        self.redraw()

    def _pick_color(self, key):
        color = QColorDialog.getColor(QColor(self.settings[self.kind][key]), self)
        if color.isValid():
            self.settings[self.kind][key] = color.name()
            self._store_controls()
            self._load_controls()
            self.redraw()

    # -- calculation -------------------------------------------------------

    def _busy(self):
        try:
            return self.worker is not None and self.worker.isRunning() is True
        except RuntimeError:
            return False

    def regenerate(self, _checked=False):
        """Compute what is selected again, whatever is saved."""
        self.calculate(again=True)

    def calculate(self, _checked=False, again=False):
        """Draw what is selected, computed first unless it is saved."""
        if self._busy():
            return
        kind = self.kind
        title = dict(KINDS)[kind]
        if CubeVisualizer is None:
            QMessageBox.warning(self, title, "3D drawing needs pyvista.")
            return
        try:
            rows, weights = occupied(self._data, kind == SPIN)
        except IncompleteOrbitalsError as e:
            QMessageBox.warning(self, title, str(e))
            return
        engine = self.get_engine()
        if engine is None:
            return
        if any(len(row) != engine.n_basis for row in rows):
            QMessageBox.warning(
                self,
                title,
                "The number of coefficients does not match the basis set, so the "
                "density would be wrong.",
            )
            return
        self._store_controls()
        factors = self._coefficient_factors(engine)
        matrix = np.column_stack(
            [to_canonical_coefficients(engine, row) * factors for row in rows]
        )
        path = self._cube_file(CUBES[kind])
        digest = fingerprint(
            engine, matrix, weights, self._data["atoms"], self._data["coords"]
        )
        self._refused_iso = None
        reusable = not again and self._cube_reusable(path, digest)
        # Also for a saved density, which an earlier version may not have checked.
        if not self._normalised(engine, matrix, title):
            return
        if kind == POTENTIAL:
            try:
                self._charge = molecular_charge(self._data, engine, matrix, weights)
            except UnknownChargesError as e:
                QMessageBox.warning(self, title, str(e))
                return
        # Moved into place when complete, so a stopped run leaves the saved result.
        part = f"{path}.{uuid.uuid4().hex[:8]}.part"
        worker = CalcWorker(
            DensityEngine(engine, matrix, weights),
            f"{'Spin' if kind == SPIN else 'Electron'} density [{digest}]",
            self.spin_pts.value(),
            self.spin_margin.value(),
            self._data["atoms"],
            self._data["coords"],
            matrix,
            part,
        )

        coords = np.array(self._data["coords"], dtype=float)

        def done():
            if kind == POTENTIAL:
                self._map_potential(path, (engine, matrix, weights), digest, again)
            else:
                self.results[kind] = path
                self._coords[kind] = coords
                self.redraw()

        if reusable:
            done()
        else:

            def calculated():
                try:
                    os.replace(part, path)
                except OSError as e:
                    logging.warning("Density: could not replace %s: %s", path, e)
                    QMessageBox.warning(self, title, f"Could not save {path}: {e}")
                    return
                done()

            self._run(worker, "Calculating the density...", calculated, part)

    def _normalised(self, engine, matrix, title):
        """Whether every orbital is normalised in the basis; tells the user if not."""
        norms = orbital_norms(engine, matrix)
        if np.abs(norms - 1.0).max() < 0.02:
            return True
        logging.warning(
            "Density: orbital norms from %.4f to %.4f", norms.min(), norms.max()
        )
        QMessageBox.warning(
            self,
            title,
            "The orbitals are not normalised in the basis set of this file, so the "
            "density would be wrong.",
        )
        return False

    def _cube_reusable(self, path, digest):
        """Whether *path* already holds this density, on any grid."""
        if not os.path.exists(path):
            return False
        try:
            with open(path, encoding="utf-8", errors="replace") as fh:
                return f"[{digest}]" in fh.readline()
        except OSError as e:
            logging.warning("Density: could not read %s: %s", path, e)
            return False

    def _grid_note(self, made):
        """The grid a result was *made* with, and how to get the one entered."""
        if not made or made["grid"] is None or made["margin"] is None:
            return ""
        note = f"\nGrid: {made['grid']} pts, margin {made['margin']:g} Å."
        if (
            made["grid"] != self.spin_pts.value()
            or abs(made["margin"] - self.spin_margin.value()) >= 1e-3
        ):
            note += " Press Regenerate to use the grid above."
        return note

    def _saved_potential(self, path, points, digest):
        """(vertices, values) saved for this density and contour, or None."""
        if not os.path.exists(path):
            return None
        try:
            with np.load(path, allow_pickle=False) as saved:
                if (
                    str(saved["digest"]) == digest
                    and np.array_equal(saved["charges"], self._charges())
                    and np.array_equal(saved["points"], points)
                    and "vertices" in saved  # not before they were moved
                ):
                    return saved["vertices"], saved["values"]
        except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile) as e:
            logging.warning("Density: could not read %s: %s", path, e)
        return None

    def _charges(self):
        return np.array(self._data["nuclear_charges"], dtype=float)

    def _save_potential(self, path, points, vertices, values, digest):
        try:
            np.savez(
                path,
                digest=digest,
                charges=self._charges(),
                points=points,
                vertices=vertices,
                values=values,
            )
        except OSError as e:
            logging.warning("Density: could not save %s: %s", path, e)

    def _cube_file(self, name):
        path = self.get_cube_path(name)
        if not path:
            return os.path.join(tempfile.gettempdir(), f"molden_{name}.cube")
        path = path.replace(f"_MO_{name}.cube", f"_{name}.cube")
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
        except OSError as e:
            logging.warning("Density: could not create the cube folder: %s", e)
        return path

    def _map_potential(self, path, source, digest, again=False):
        """Compute the potential on the isosurface of the density cube *path*."""
        isovalue = self.spin_iso.value()
        try:
            surface = density_surface(
                self.parent_dlg.mw,
                path,
                isovalue,
                source,
                self._data["atoms"],
                self._charges(),
                self._data["coords"],
            )
        except (TypeError, ValueError) as e:
            clipped = isinstance(e, ClippedSurfaceError)
            if not clipped:
                logging.warning("Density: reading the surface failed: %s", e)
            self._refused_iso = isovalue
            QMessageBox.warning(
                self, dict(KINDS)[POTENTIAL], str(e) if clipped else _UNREADABLE
            )
            return
        if surface is None:
            # Leaving the field for the message reports the same value again.
            self._refused_iso = isovalue
            QMessageBox.warning(
                self,
                dict(KINDS)[POTENTIAL],
                f"The electron density has no surface at the isovalue {isovalue:g}.",
            )
            return
        made = read_generation_settings(path)
        base = path[: -len("_density.cube")]
        store = f"{base}_{isovalue:g}.npz"
        if again:
            self._remove_potentials(base)

        contour = np.array(surface.points)

        def show(vertices, values):
            surface.points = vertices
            self._coords[POTENTIAL] = np.array(self._data["coords"], dtype=float)
            first = POTENTIAL not in self.results
            self.results[POTENTIAL] = {
                "path": path,
                "iso": isovalue,
                "surface": surface,
                "values": values,
                "source": source,
                "digest": digest,
                "made": made,
            }
            if first:  # a range set by hand stays for the next isovalue
                self.fit_range()
            else:
                self.redraw()

        saved = None
        if not again:
            saved = self._saved_potential(store, contour, digest)
        if saved is not None:
            show(*saved)
            return
        worker = PotentialWorker(
            source,
            self._data["nuclear_charges"],
            self._data["coords"],
            contour,
            isovalue,
            float(surface.field_data["spacing"][0]),
        )

        def done():
            self._save_potential(store, contour, worker.points, worker.values, digest)
            show(worker.points, worker.values)

        self._run(worker, "Calculating the electrostatic potential...", done)

    @staticmethod
    def _remove_potentials(base):
        """Remove what is saved for every isovalue, as the density is a new one."""
        for path in glob.glob(f"{glob.escape(base)}_[0-9]*.npz"):
            try:
                os.remove(path)
            except OSError as e:
                logging.warning("Density: could not remove %s: %s", path, e)

    def _isovalue_entered(self):
        """Another isovalue is another surface, so the potential is needed there."""
        pressed = (self.btn_calculate.isDown(), self.btn_regenerate.isDown())
        if self._is_closing or True in pressed:
            return  # the button that is being clicked uses the new isovalue
        result = self.results.get(POTENTIAL)
        if self.kind != POTENTIAL or result is None or self._busy():
            return
        if not np.array_equal(self._structure(), self._data["coords"]):
            return  # the output was reloaded, and "Calculate" starts from it
        if self.spin_iso.value() not in (result["iso"], self._refused_iso):
            self._map_potential(result["path"], result["source"], result["digest"])

    def _run(self, worker, text, done, part=None):
        """Run *worker* behind a progress dialog, then call *done*.

        *part* is a file it writes, removed if *done* has not moved it.
        """

        def ended():
            _RUNNING_WORKERS.discard(worker)
            if part is not None and os.path.exists(part):
                try:
                    os.remove(part)
                except OSError as e:
                    logging.warning("Density: could not remove %s: %s", part, e)

        self.worker = worker
        self._cancelled = False
        _RUNNING_WORKERS.add(worker)
        connect_queued(
            worker.finished,
            ended,
            cleanup=(worker.finished,),
        )
        if self.progress_dialog is None:
            self.progress_dialog = QProgressDialog(text, "Cancel", 0, 100, self)
            self.progress_dialog.setWindowModality(Qt.WindowModality.WindowModal)
            self.progress_dialog.setAutoClose(False)
            self.progress_dialog.setAutoReset(False)
            self.progress_dialog.canceled.connect(self._cancel)
            self.progress_dialog.show()
        self.progress_dialog.setLabelText(text)
        worker.progress_sig.connect(self.progress_dialog.setValue)

        def finished(success, message):
            if self._is_closing or self.worker is not worker:
                return
            self.worker = None
            if success and not self._cancelled:
                done()
            if self.worker is None:
                self._close_progress()
            if not success and message != CANCELLED:
                QMessageBox.warning(self, "Calculation failed", message)

        connect_queued(
            worker.finished_sig,
            finished,
            self,
            (bool, str),
            cleanup=(worker.finished,),
        )
        worker.start()

    def _cancel(self):
        self._cancelled = True
        if self.worker is not None:
            self.worker.cancel()

    def _close_progress(self):
        if self.progress_dialog is not None:
            dialog, self.progress_dialog = self.progress_dialog, None
            dialog.close()
            dialog.deleteLater()

    # -- drawing -----------------------------------------------------------

    def _structure(self):
        """Coordinates that the result shown was computed at.

        Reloading a running job replaces those of the output.
        """
        return self._coords.get(self.kind, self._data["coords"])

    def _shows_structure(self):
        """Whether the 3D view shows the structure that the result belongs to."""
        for name in ("freq_dlg", "traj_dlg"):
            window = getattr(self.parent_dlg, name, None)
            for state in ("is_playing", "_gif_saving"):
                if getattr(window, state, False) is True:
                    return False
        coords = np.asarray(self._structure(), dtype=float)
        # Some windows draw earlier structures without making them current.
        view = getattr(self.parent_dlg.mw, "view_3d_manager", None)
        drawn = getattr(view, "atom_positions_3d", None)
        if isinstance(drawn, np.ndarray) and not (
            drawn.shape == coords.shape
            and np.allclose(drawn, coords, rtol=0.0, atol=_SAME_ATOM)
        ):
            return False
        return same_geometry(getattr(self.parent_dlg.mw, "current_mol", None), coords)

    def _plotter(self):
        return getattr(self.parent_dlg.mw, "plotter", None)

    def _overlay_is_missing(self):
        """Whether MoleditPy removed what is drawn, by drawing the structure again."""
        actors = getattr(self._plotter(), "actors", {})
        return not all(name in actors for name in self._drawn)

    def follow_host(self):
        """Hide the picture of a structure that is not shown; restore a cleared one."""
        if self._is_closing or self._busy() or self.results.get(self.kind) is None:
            return
        try:
            if not self._shows_structure():
                self._hide()
            elif self._hidden or self._overlay_is_missing():
                self.redraw()
        except (RuntimeError, AttributeError, ValueError) as e:
            logging.warning("Density: could not draw the picture again: %s", e)

    def _hide(self):
        """Take the picture off another structure, and say why."""
        if not self._hidden:
            self._hidden = True
            self._clear()
            self._show_result(_ELSEWHERE)

    def fit_range(self, _checked=False):
        """Color range from the lowest to the highest value on the surface."""
        result = self.results.get(POTENTIAL)
        if result is None:
            return
        self._loading = True
        self.spin_vmin.setValue(float(result["values"].min()))
        self.spin_vmax.setValue(float(result["values"].max()))
        if self.spin_vmin.value() >= self.spin_vmax.value():  # a spherical atom
            self.spin_vmin.setValue(self.spin_vmin.value() - 1e-4)
            self.spin_vmax.setValue(self.spin_vmax.value() + 1e-4)
        self._loading = False
        self.redraw()

    def redraw(self, *_args):
        """Draw the last result of the current kind with the current settings."""
        result = self.results.get(self.kind)
        if self._loading or result is None:
            return
        if not self._shows_structure():
            self._hide()
            return
        self._hidden = False
        self._drawn = []  # a failure is not repeated by the timer
        self._draw(result)
        actors = getattr(self._plotter(), "actors", {})
        self._drawn = [name for name in _ACTORS if name in actors]

    def _draw(self, result):
        """Draw *result*, which is one of the current kind."""
        options = {
            "opacity": self.spin_opacity.value(),
            "style": self.combo_style.currentText().lower(),
            "smooth_shading": self.check_smooth.isChecked(),
        }
        if self.kind == POTENTIAL:
            self._draw_potential(result, options)
            return
        visualizer = CubeVisualizer(self.parent_dlg.mw)
        if not visualizer.load_file(result):
            self._show_result(_UNREADABLE)
            return
        values = self.settings[self.kind]
        visualizer.show_iso(
            self.spin_iso.value(),
            color_p=values["color_p"],
            color_n=values.get("color_n", values["color_p"]),
            name_prefix=_PREFIX,
            **options,
        )
        text = f"Cube file: {os.path.basename(result)}"
        grid = visualizer.current_grid
        density = np.abs(np.asarray(grid.point_data["values"], dtype=float))
        if reaches_edge(density, grid.dimensions, self.spin_iso.value()):
            text += _CLIPPED
        self._show_result(text, read_generation_settings(result))

    def _draw_potential(self, result, options):
        limits = (self.spin_vmin.value(), self.spin_vmax.value())
        if limits[0] >= limits[1]:
            self._show_result("The color minimum must be below the maximum.")
            return
        values = result["values"]
        draw_potential(
            self.parent_dlg.mw.plotter,
            result["surface"],
            values,
            limits,
            self.combo_cmap.currentText(),
            **options,
        )
        low, high = float(values.min()), float(values.max())
        self._show_result(
            f"On the {result['iso']:g} surface: {low:.4f} to {high:.4f} a.u. "
            f"({low * HARTREE_TO_KCAL:.1f} to {high * HARTREE_TO_KCAL:.1f} kcal/mol)"
            "\nMolecular charge, from the occupations: "
            f"{f'{self._charge:+d}' if self._charge else 0}",
            result["made"],
        )

    def _show_result(self, text=None, made=None):
        """Show *text* with the grid of the result, or refresh the note on the grid."""
        if isinstance(text, str):
            self._result = (text, made)
        text, made = self._result
        self.lbl_result.setText(text + self._grid_note(made))

    def _clear(self):
        """Remove what this window has drawn."""
        plotter = self._plotter()
        if plotter is None or clear_potential is None:
            return
        plotter.remove_actor(f"{_PREFIX}_p")
        plotter.remove_actor(f"{_PREFIX}_n")
        clear_potential(plotter)
        plotter.render()
        self._drawn = []

    def reject(self):
        """Route Esc through close() so closeEvent cleanup always runs."""
        # Esc must run closeEvent cleanup (QDialog.reject only hides)
        self.close()

    def closeEvent(self, event):
        """Stop the calculation, keep the settings and clear the 3D view."""
        self._is_closing = True
        self.timer.stop()
        self._cancel()
        self._close_progress()
        self._store_controls()
        try:
            self._clear()
        except (RuntimeError, AttributeError) as e:
            logging.debug("Density: the 3D view is already gone: %s", e)
        # accept(), not super(): QDialog.closeEvent would come back through close().
        event.accept()
