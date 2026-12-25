"""Worker and 3D drawing of the electrostatic potential on a density isosurface."""

import logging
import os

import numpy as np
import pyvista as pv
from PySide6.QtCore import QThread, Signal

from .esp import ElectrostaticPotential
from .mo_engine import CANCELLED
from .vis import BOHR_TO_ANG, CubeVisualizer

ACTOR = "density_potential"
BAR_TITLE = "V (a.u.)\n"  # the line break keeps it off the labels
#: Angstrom; a surface that stays this close to a nucleus is a shell in its core.
_CORE_RADIUS = 0.6
#: The choices of the Mapped Cube Viewer plugin; the first is red where negative.
COLORMAPS = (
    "jet_r", "jet", "rainbow_r", "rainbow", "bwr_r", "bwr", "seismic_r", "seismic",
    "coolwarm_r", "coolwarm", "viridis_r", "viridis", "plasma_r", "plasma",
    "magma_r", "magma", "inferno_r", "inferno",
)  # fmt: skip


class PotentialWorker(QThread):
    """Evaluates the potential at the points of a surface (Angstrom)."""

    progress_sig = Signal(int)
    finished_sig = Signal(bool, str)

    def __init__(self, engine, matrix, weights, charges, coords, points):
        super().__init__()
        self._arguments = (engine, matrix, weights, charges)
        self._nuclei = np.asarray(coords, dtype=float) / BOHR_TO_ANG
        self._points = np.asarray(points, dtype=float) / BOHR_TO_ANG
        self._is_cancelled = False
        self.values = None

    def cancel(self):
        """Stop at the next block of points."""
        self._is_cancelled = True

    def _progress(self, fraction):
        self.progress_sig.emit(int(100 * fraction))
        return not self._is_cancelled

    def run(self):
        """Compute the values, then report through finished_sig."""
        try:
            potential = ElectrostaticPotential(
                *self._arguments, self._nuclei, lambda: self._is_cancelled
            )
            workers = max(1, min(4, (os.cpu_count() or 2) - 1))
            self.values = potential.evaluate(self._points, self._progress, workers)
        except InterruptedError:
            self.finished_sig.emit(False, CANCELLED)
            return
        # worker-thread top level: an escaping exception would kill the thread silently
        except Exception as e:  # pylint: disable=broad-exception-caught
            logging.exception("MO: the electrostatic potential failed")
            self.finished_sig.emit(False, str(e))
            return
        done = self.values is not None
        self.finished_sig.emit(done, "" if done else CANCELLED)


def outside_cores(points, region, coords):
    """Mask of *points* without the small shells inside the core of an ECP atom.

    The valence density falls below the isovalue near such a nucleus, where the
    potential is large and would set the color range of the visible surface.
    *region* numbers the connected piece of each point.
    """
    labels = np.unique(region)
    pieces = [points[region == label] for label in labels]
    low = np.array([p.min(axis=0) for p in pieces])
    high = np.array([p.max(axis=0) for p in pieces])
    keep = np.ones(len(points), dtype=bool)
    for k, piece in enumerate(pieces):
        enclosed = ((low < low[k]) & (high > high[k])).all(axis=1).any()
        if enclosed and any(
            np.linalg.norm(piece - centre, axis=1).max() < _CORE_RADIUS
            for centre in np.asarray(coords, dtype=float)
        ):
            keep[region == labels[k]] = False
    return keep


def outer_surface(surface, coords):
    """The triangles of *surface* that are not inside the core of an atom."""
    parts = surface.connectivity()
    points = np.asarray(parts.points, dtype=float)
    keep = outside_cores(points, np.asarray(parts.point_data["RegionId"]), coords)
    if keep.all():
        return surface
    triangles = np.asarray(parts.faces).reshape(-1, 4)[:, 1:]
    triangles = (np.cumsum(keep) - 1)[triangles[keep[triangles].all(axis=1)]]
    sizes = np.full((len(triangles), 1), 3)
    return pv.PolyData(points[keep], np.hstack([sizes, triangles]))


def density_surface(mw, path, isovalue, coords):
    """The isosurface of the density cube *path* in Angstrom, or None if empty.

    Raises ValueError when the file is not a complete cube.
    """
    visualizer = CubeVisualizer(mw)
    if not visualizer.load_file(path):
        raise ValueError(f"{path} is not a readable cube file")
    surface = visualizer.current_grid.contour([isovalue], scalars="values")
    return outer_surface(surface, coords) if surface.n_points > 0 else None


def draw_potential(plotter, surface, values, limits, cmap, **options):
    """Draw *surface* colored by *values* between the two *limits*."""
    clear_potential(plotter)
    surface.point_data["V"] = values
    plotter.add_mesh(
        surface,
        scalars="V",
        cmap=cmap,
        clim=list(limits),
        name=ACTOR,
        scalar_bar_args={
            "title": BAR_TITLE,
            "fmt": "%.3f",
            "n_labels": 5,
            "width": 0.7,
            "position_x": 0.15,
        },
        **options,
    )
    plotter.render()


def clear_potential(plotter):
    """Remove the surface and its color bar."""
    plotter.remove_actor(ACTOR)
    try:
        plotter.remove_scalar_bar(BAR_TITLE)
    except (KeyError, IndexError, StopIteration):
        logging.debug("No color bar of the potential to remove")
