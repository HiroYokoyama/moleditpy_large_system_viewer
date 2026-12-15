"""A sampled van der Waals envelope for the selected atoms."""

import math

import numpy as np

from .settings import SURFACE_COLOR, hex_to_rgb

_SPACING = 0.65  # Å at full detail
_MAX_GRID_POINTS = 2_000_000


def surface_field(positions, radii):
    """Sample the union of atom spheres as a zero isosurface on a bounded grid."""
    radius = float(radii.max())
    low = positions.min(axis=0).astype(np.float64) - radius
    high = positions.max(axis=0).astype(np.float64) + radius
    extent = high - low
    spacing = max(_SPACING, float(extent.max()) / (_MAX_GRID_POINTS // 25))
    dims = tuple(math.ceil(length / spacing) + 5 for length in extent)
    while math.prod(dims) > _MAX_GRID_POINTS:
        spacing *= 1.25
        dims = tuple(math.ceil(length / spacing) + 5 for length in extent)

    origin = low - 2 * spacing
    grid = (positions - origin) / spacing
    field = np.full(math.prod(dims), (radius + 2 * spacing) ** 2, dtype=np.float32)
    nx, ny, _ = dims
    for atom_radius in np.unique(radii):
        group = grid[radii == atom_radius]
        reach = math.ceil(atom_radius / spacing + 0.5)
        axis = np.arange(-reach, reach + 1)
        offsets = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1)
        offsets = offsets.reshape(-1, 3)
        batch_size = max(1, 180_000 // len(offsets))
        scaled_radius_sq = (atom_radius / spacing) ** 2
        for start in range(0, len(group), batch_size):
            centers = group[start : start + batch_size]
            nearest = np.rint(centers).astype(np.int64)
            cells = nearest[:, None, :] + offsets
            # Coarse grids still capture spheres smaller than a single voxel.
            local_radius_sq = np.maximum(
                scaled_radius_sq, np.sum((centers - nearest) ** 2, axis=1) + 0.01
            )
            delta = cells - centers[:, None, :]
            values = (
                np.einsum("...i,...i->...", delta, delta) - local_radius_sq[:, None]
            ) * spacing**2
            x, y, z = np.moveaxis(cells, -1, 0)
            np.minimum.at(field, (x + nx * (y + ny * z)).ravel(), values.ravel())
    return origin, spacing, dims, -field


class Surface:
    def __init__(self, indices, radii, look, opacity, color=None):
        from vtkmodules.vtkCommonDataModel import vtkImageData
        from vtkmodules.vtkFiltersCore import vtkFlyingEdges3D
        from vtkmodules.vtkRenderingCore import vtkActor, vtkPolyDataMapper

        self._indices = indices
        self._radii = radii
        self._grid = vtkImageData()
        contour = vtkFlyingEdges3D()
        contour.SetInputData(self._grid)
        contour.SetValue(0, 0.0)
        contour.ComputeScalarsOff()
        contour.ComputeNormalsOn()
        mapper = vtkPolyDataMapper()
        mapper.SetInputConnection(contour.GetOutputPort())
        mapper.ScalarVisibilityOff()
        self.actor = vtkActor()
        self.actor.SetMapper(mapper)
        prop = self.actor.GetProperty()
        prop.SetColor(*hex_to_rgb(color or SURFACE_COLOR))
        prop.SetInterpolationToPhong()
        prop.SetSpecular(look.get("specular", 0.2))
        prop.SetSpecularPower(look.get("specular_power", 20.0))
        prop.SetLighting(look.get("lighting", True))
        prop.SetOpacity(float(opacity))

    def update(self, positions):
        from vtkmodules.util.numpy_support import numpy_to_vtk

        coords = positions[self._indices]
        valid = np.isfinite(coords).all(axis=1)
        self.actor.SetVisibility(bool(valid.any()))
        if not valid.any():
            return
        origin, spacing, dims, values = surface_field(coords[valid], self._radii[valid])
        self._grid.SetOrigin(*origin)
        self._grid.SetSpacing(spacing, spacing, spacing)
        self._grid.SetDimensions(*dims)
        self._grid.GetPointData().SetScalars(numpy_to_vtk(values, deep=True))
