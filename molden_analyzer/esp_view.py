"""Worker and 3D drawing of the electrostatic potential on a density isosurface."""

import logging
import os

import numpy as np
import pyvista as pv
from PySide6.QtCore import QThread, Signal

from .density import ClippedSurfaceError, ValenceDensity, reaches_edge
from .esp import ElectrostaticPotential
from .mo_engine import CANCELLED
from .vis import BOHR_TO_ANG, CubeVisualizer

ACTOR = "density_potential"
BAR_TITLE = "V (a.u.)\n"  # the line break keeps it off the labels
#: The choices of the Mapped Cube Viewer plugin; the first is red where negative.
COLORMAPS = (
    "jet_r", "jet", "rainbow_r", "rainbow", "bwr_r", "bwr", "seismic_r", "seismic",
    "coolwarm_r", "coolwarm", "viridis_r", "viridis", "plasma_r", "plasma",
    "magma_r", "magma", "inferno_r", "inferno",
)  # fmt: skip


class PotentialWorker(QThread):
    """Moves *points* (Angstrom) onto the isosurface, then evaluates the potential.

    *spacing* is that of the grid the points come from. After the run, *points* are
    where the *values* belong.
    """

    progress_sig = Signal(int)
    finished_sig = Signal(bool, str)

    def __init__(self, source, charges, coords, points, isovalue, spacing):
        super().__init__()
        self._source = source
        self._charges = charges
        self._nuclei = np.asarray(coords, dtype=float) / BOHR_TO_ANG
        self._isovalue = isovalue
        self._spacing = spacing / BOHR_TO_ANG
        self._is_cancelled = False
        self.points = np.asarray(points, dtype=float)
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
            wfn = ValenceDensity(
                self._source, (), (), self._nuclei, lambda: self._is_cancelled
            )
            points = _onto_isosurface(
                self.points / BOHR_TO_ANG, wfn, self._isovalue, self._spacing
            )
            self.points = points * BOHR_TO_ANG
            potential = ElectrostaticPotential(
                *self._source,
                self._charges,
                self._nuclei,
                lambda: self._is_cancelled,
            )
            workers = max(1, min(4, (os.cpu_count() or 2) - 1))
            self.values = potential.evaluate(points, self._progress, workers)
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


def _outward_gradient_flux(points, faces, wfn):
    """Flux of grad(rho) outward across a closed triangulated component.

    Positive for a hollow low-density cavity (rho < iso inside, rho > iso
    outside) and negative for an outer molecular surface (rho > iso inside).
    Independent of triangle winding because signed volume orients the normals.
    """
    v0 = points[faces[:, 0]]
    v1 = points[faces[:, 1]]
    v2 = points[faces[:, 2]]
    normals = np.cross(v1 - v0, v2 - v0)
    centroids = (v0 + v1 + v2) / 3.0
    origin = centroids.mean(axis=0)
    signed_vol = float(np.einsum("ij,ij->i", centroids - origin, normals).sum())
    if signed_vol == 0.0:
        return None
    if signed_vol < 0.0:
        normals = -normals
    _, grad = wfn.gradient(centroids / BOHR_TO_ANG)
    return float(np.einsum("ij,ij->i", grad, normals).sum())


def outside_cores(points, region, coords, *, wfn=None, isovalue=None, faces=None):
    """Mask of *points* excluding enclosed cavities inside an ECP atom core.

    *points* and *coords* are in Angstrom; *region* labels connected pieces.
    When *wfn* is provided, only enclosed components that surround a
    ``wfn.missing_cores()`` nucleus (with ``rho < isovalue`` when given) and
    exhibit an outward density gradient (low-density interior) are removed.
    Without *wfn*, any component strictly enclosed by another component's
    bounding box and containing a nuclear coordinate is treated as a core shell.
    """
    labels = np.unique(region)
    if len(labels) <= 1:
        return np.ones(len(points), dtype=bool)
    centers = np.asarray(coords, dtype=float).reshape(-1, 3)
    if len(centers) == 0:
        return np.ones(len(points), dtype=bool)

    if wfn is not None:
        coreless = wfn.missing_cores()
        if not coreless:
            return np.ones(len(points), dtype=bool)
        if isovalue is not None:
            rho_nuclei = wfn.density(wfn.coords)
            coreless = [idx for idx in coreless if rho_nuclei[idx] < isovalue]
            if not coreless:
                return np.ones(len(points), dtype=bool)
        target_centers = centers[coreless]
    else:
        target_centers = centers

    pieces = [points[region == label] for label in labels]
    low = np.array([p.min(axis=0) for p in pieces])
    high = np.array([p.max(axis=0) for p in pieces])
    keep = np.ones(len(points), dtype=bool)
    face_arr = (
        np.asarray(faces, dtype=int).reshape(-1, 3) if faces is not None else None
    )

    for k, piece in enumerate(pieces):
        enclosed = ((low < low[k]) & (high > high[k])).all(axis=1).any()
        if not enclosed:
            continue
        inside_mask = ((target_centers >= low[k]) & (target_centers <= high[k])).all(
            axis=1
        )
        if not inside_mask.any():
            continue
        if wfn is not None:
            label = labels[k]
            flux = None
            if face_arr is not None:
                piece_faces = face_arr[(region[face_arr] == label).all(axis=1)]
                if len(piece_faces) > 0:
                    flux = _outward_gradient_flux(points, piece_faces, wfn)
            if flux is None:
                ref = target_centers[inside_mask].mean(axis=0)
                _, grad = wfn.gradient(piece / BOHR_TO_ANG)
                flux = float(np.einsum("ij,ij->i", grad, piece - ref).mean())
            if flux <= 0.0:
                continue
        keep[region == labels[k]] = False
    return keep


def outer_surface(surface, coords, *, wfn=None, isovalue=None):
    """The triangles of *surface* that are not enclosed inside an atom core."""
    if surface.n_cells > 0 and not surface.is_all_triangles:
        surface = surface.triangulate()
    parts = surface.connectivity()
    points = np.asarray(parts.points, dtype=float)
    triangles = np.asarray(parts.faces).reshape(-1, 4)[:, 1:]
    keep = outside_cores(
        points,
        np.asarray(parts.point_data["RegionId"]),
        coords,
        wfn=wfn,
        isovalue=isovalue,
        faces=triangles,
    )
    if keep.all():
        return surface
    triangles = (np.cumsum(keep) - 1)[triangles[keep[triangles].all(axis=1)]]
    if len(triangles) == 0:
        return pv.PolyData()
    sizes = np.full((len(triangles), 1), 3)
    return pv.PolyData(points[keep], np.hstack([sizes, triangles]))


def _core_hole_radius(wfn, center, isovalue):
    """Radius (Bohr) of the density hole that an ECP leaves around *center*, or None.

    None if the density at the nucleus reaches *isovalue* or the hole is not closed.
    """
    axis = np.array([-1.0, 0.0, 1.0])
    directions = np.stack(np.meshgrid(axis, axis, axis), axis=-1).reshape(-1, 3)
    directions = directions[np.abs(directions).sum(axis=1) > 0]
    directions /= np.linalg.norm(directions, axis=1)[:, None]
    radii = np.arange(0.0, 4.0, 0.02)
    rays = center + radii[:, None, None] * directions
    above = wfn.density(rays.reshape(-1, 3)).reshape(len(radii), -1) >= isovalue
    if above[0].any() or not above.any(axis=0).all():
        return None
    return float(radii[above.argmax(axis=0)].max())


def _grid_positions(low, spacing, shape, index):
    """Coordinates of the grid points with the flat indices *index*, x fastest."""
    return low + spacing * np.stack(np.unravel_index(index, shape, "F"), axis=1)


def _fill_core_holes(rho, low, spacing, shape, wfn, isovalue):
    """Raise the density inside the holes of missing ECP cores to *isovalue*.

    A hole of about one voxel yields a tiny closed piece that cannot be told from a
    real surface afterwards, so it must not reach the contour filter. *rho* has x
    running fastest; *low* and *spacing* (Bohr) are the corner and the steps.
    """
    for index in wfn.missing_cores():
        center = wfn.coords[index]
        radius = _core_hole_radius(wfn, center, isovalue)
        if radius is None:
            continue
        reach = 1.5 * radius
        first = np.floor((center - reach - low) / spacing).astype(int)
        last = np.ceil((center + reach - low) / spacing).astype(int) + 1
        box = [np.arange(max(0, i), min(n, j)) for i, j, n in zip(first, last, shape)]
        near = np.ravel_multi_index(np.meshgrid(*box, indexing="ij"), shape, order="F")
        near = near.ravel()
        points = _grid_positions(low, spacing, shape, near)
        apart = np.linalg.norm(points - center, axis=1)
        inside = (apart <= reach) & (rho[near] < isovalue)
        near, points = near[inside], points[inside]
        # Inside the hole, the density stays low all the way from the nucleus.
        share = np.linspace(0.0, 1.0, 41)[:, None, None]
        rays = center + share * (points - center)
        along = wfn.density(rays.reshape(-1, 3)).reshape(len(share), -1)
        rho[near[(along < isovalue).all(axis=0)]] = 2.0 * isovalue


def _onto_isosurface(points, wfn, isovalue, spacing):
    """Move the vertices of the contour (Bohr) onto the isosurface.

    The contour filter interpolates linearly between grid points, but the density decays
    exponentially, so its vertices lie outside of the isosurface, unevenly, which shifts
    the potential. Two Newton steps on ln(rho) along the gradient remove that. A vertex
    that would leave its voxel is not moved.
    """
    moved = points.copy()
    for _ in range(2):
        rho, gradient = wfn.gradient(moved)
        slope = np.einsum("ij,ij->i", gradient, gradient)
        good = (rho > 0.0) & (slope > 0.0)
        step = np.zeros_like(rho)
        step[good] = np.log(isovalue / rho[good]) * rho[good] / slope[good]
        moved += step[:, None] * gradient
    far = ~(np.linalg.norm(moved - points, axis=1) <= spacing)
    moved[far] = points[far]
    return moved


def density_surface(mw, path, isovalue, source, atoms, charges, coords):
    """The isosurface of the density cube *path* in Angstrom, or None if empty.

    *source* is the (engine, matrix, weights) the cube was computed from. Raises
    ClippedSurfaceError when the surface does not fit in the grid, and ValueError when
    the file is not a complete cube.
    """
    visualizer = CubeVisualizer(mw)
    if not visualizer.load_file(path):
        raise ValueError(f"{path} is not a readable cube file")
    grid = visualizer.current_grid
    rho = np.array(grid.point_data["values"], dtype=float)
    if reaches_edge(rho, grid.dimensions, isovalue):
        raise ClippedSurfaceError(
            f"The surface at the isovalue {isovalue:g} does not fit in the grid. "
            "Increase the margin and press Regenerate."
        )
    wfn = ValenceDensity(
        source, atoms, charges, np.asarray(coords, dtype=float) / BOHR_TO_ANG
    )
    shape = tuple(int(n) for n in grid.dimensions)
    low, high = np.asarray(grid.points[[0, -1]], dtype=float) / BOHR_TO_ANG
    spacing = (high - low) / (np.array(shape) - 1)
    _fill_core_holes(rho, low, spacing, shape, wfn, isovalue)
    grid.point_data["values"] = rho
    surface = grid.contour([isovalue], scalars="values")
    if surface.n_points == 0:
        return None
    surface = outer_surface(surface, coords, wfn=wfn, isovalue=isovalue)
    if surface.n_points == 0:
        return None
    surface.field_data["spacing"] = [spacing.max() * BOHR_TO_ANG]
    return surface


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
