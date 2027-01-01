"""Text and the colour scale drawn over the 3D view.

They are 2D actors of the host plotter, so screenshots, the GIF export and MoleditPy's
3D image export contain them.  Every text has an outline in the opposite tone and stays
readable on any background, also when a transparent image is put on another page.
"""

import math

from . import ribbon_values
from .settings import hex_to_rgb

_FONT = 11  # points at VTK's reference size; the text scales with the view
_PS_PER_UNIT = {"fs": 1e-3, "ps": 1.0, "ns": 1e3}
_HALO = tuple((x, y) for x in (-1, 0, 1) for y in (-1, 0, 1) if x or y)

# The colour scale in fractions of the view: at the right, clear of the axes widget.
_BAR_LEFT, _BAR_RIGHT = 0.935, 0.960
_BAR_BOTTOM, _BAR_TOP = 0.32, 0.68
_TITLE_BOTTOM = 0.72
_SWATCH_BOTTOM, _SWATCH_TOP = 0.245, 0.270


# ------------------------------------------------------------------------ time


def _decimals(value, smallest=6):
    """Decimals that show a step of this size, at most two digits of an uneven one."""
    value = abs(value)
    if not value:
        return 0
    for digits in range(smallest):
        unit = 10.0**-digits
        if abs(round(value, digits) - value) <= 1e-3 * value or unit <= value / 10:
            return digits
    return smallest


class TimeFormat:
    """One unit and number of decimals for all frames, so the text does not jump."""

    def __init__(self, time, n_frames):
        """time(i) is the time of frame i in ps, or None."""
        ends = sorted({0, min(1, n_frames - 1), max(0, n_frames - 2), n_frames - 1})
        known = {i: t for i in ends if (t := time(i)) is not None}
        largest = max((abs(t) for t in known.values()), default=0.0)
        self.unit = (
            "ns" if largest >= 1000 else "ps" if largest >= 1 or not largest else "fs"
        )
        scale = _PS_PER_UNIT[self.unit]
        steps = [
            known[i + 1] - known[i]
            for i in (0, n_frames - 2)
            if i in known and i + 1 in known
        ]
        steps = [s for s in steps if s] or list(known.values())
        self.decimals = max((_decimals(s / scale) for s in steps), default=0)

    def text(self, time_ps):
        value = round(time_ps / _PS_PER_UNIT[self.unit], self.decimals) + 0.0
        return f"{value:.{self.decimals}f} {self.unit}"


# ---------------------------------------------------------------------- actors


def _vtk():
    import vtkmodules.vtkRenderingFreeType  # draws the text
    import vtkmodules.vtkRenderingOpenGL2  # noqa: F401
    from vtkmodules.vtkCommonCore import vtkPoints, vtkUnsignedCharArray
    from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData
    from vtkmodules.vtkRenderingCore import (
        vtkActor2D,
        vtkCoordinate,
        vtkPolyDataMapper2D,
        vtkTextActor,
    )

    return {
        "vtkPoints": vtkPoints,
        "vtkUnsignedCharArray": vtkUnsignedCharArray,
        "vtkCellArray": vtkCellArray,
        "vtkPolyData": vtkPolyData,
        "vtkActor2D": vtkActor2D,
        "vtkCoordinate": vtkCoordinate,
        "vtkPolyDataMapper2D": vtkPolyDataMapper2D,
        "vtkTextActor": vtkTextActor,
    }


def tones(background):
    """(text, outline) colours for a background, black or white like the axis labels."""
    r, g, b = hex_to_rgb(background)
    dark = 0.299 * r + 0.587 * g + 0.114 * b < 0.5
    black, white = (0.0, 0.0, 0.0), (1.0, 1.0, 1.0)
    return (white, black) if dark else (black, white)


class Label:
    """A text with its outline at a point of the view (fractions from bottom left)."""

    def __init__(self, x, y, background, align="left", valign="center", offset=(0, 0)):
        vtk = _vtk()
        front, back = tones(background)
        self.actors = []
        for dx, dy in (*_HALO, (0, 0)):
            actor = vtk["vtkTextActor"]()
            actor.SetTextScaleModeToViewport()
            anchor = vtk["vtkCoordinate"]()
            anchor.SetCoordinateSystemToNormalizedViewport()
            anchor.SetValue(x, y)
            place = actor.GetPositionCoordinate()
            place.SetCoordinateSystemToViewport()
            place.SetReferenceCoordinate(anchor)
            place.SetValue(offset[0] + dx, offset[1] + dy)
            prop = actor.GetTextProperty()
            prop.SetFontFamilyToArial()
            prop.SetBold(True)
            prop.SetFontSize(_FONT)
            prop.SetColor(*(back if dx or dy else front))
            getattr(
                prop,
                {
                    "left": "SetJustificationToLeft",
                    "right": "SetJustificationToRight",
                }[align],
            )()
            getattr(
                prop,
                {
                    "top": "SetVerticalJustificationToTop",
                    "center": "SetVerticalJustificationToCentered",
                    "bottom": "SetVerticalJustificationToBottom",
                }[valign],
            )()
            self.actors.append(actor)

    def set_text(self, text):
        for actor in self.actors:
            actor.SetInput(text or " ")  # VTK warns about an empty text
            actor.SetVisibility(bool(text))

    @property
    def text(self):
        actor = self.actors[-1]
        return actor.GetInput() if actor.GetVisibility() else ""


def _mapped(vtk, poly):
    mapper = vtk["vtkPolyDataMapper2D"]()
    mapper.SetInputData(poly)
    place = vtk["vtkCoordinate"]()
    place.SetCoordinateSystemToNormalizedViewport()
    mapper.SetTransformCoordinate(place)
    actor = vtk["vtkActor2D"]()
    actor.SetMapper(mapper)
    return actor


def _bar(vtk, bottom, top, colors):
    """A bar filled from bottom to top through these colours."""
    points = vtk["vtkPoints"]()
    rgb = vtk["vtkUnsignedCharArray"]()
    rgb.SetNumberOfComponents(3)
    steps = len(colors)
    for k, color in enumerate(colors):
        y = bottom + (top - bottom) * k / max(1, steps - 1)
        for x in (_BAR_LEFT, _BAR_RIGHT):
            points.InsertNextPoint(x, y, 0.0)
            rgb.InsertNextTuple3(*color)
    cells = vtk["vtkCellArray"]()
    for k in range(steps - 1):
        cells.InsertNextCell(4)
        for point in (2 * k, 2 * k + 1, 2 * k + 3, 2 * k + 2):
            cells.InsertCellPoint(point)
    poly = vtk["vtkPolyData"]()
    poly.SetPoints(points)
    poly.SetPolys(cells)
    poly.GetPointData().SetScalars(rgb)
    return _mapped(vtk, poly)


def _frame(vtk, bottom, top, color, width):
    points = vtk["vtkPoints"]()
    for x, y in (
        (_BAR_LEFT, bottom),
        (_BAR_RIGHT, bottom),
        (_BAR_RIGHT, top),
        (_BAR_LEFT, top),
    ):
        points.InsertNextPoint(x, y, 0.0)
    cells = vtk["vtkCellArray"]()
    cells.InsertNextCell(5)
    for point in (0, 1, 2, 3, 0):
        cells.InsertCellPoint(point)
    poly = vtk["vtkPolyData"]()
    poly.SetPoints(points)
    poly.SetLines(cells)
    actor = _mapped(vtk, poly)
    actor.GetProperty().SetColor(*color)
    actor.GetProperty().SetLineWidth(width)
    return actor


def color_scale(values, background, missing=False):
    """Actors of the scale: bar, title with the unit, range, and "no value" if needed."""
    vtk = _vtk()
    front, back = tones(background)
    actors = []

    def boxed(bottom, top, colors):
        actors.append(_frame(vtk, bottom, top, back, 4.0))
        actors.append(_bar(vtk, bottom, top, colors))
        actors.append(_frame(vtk, bottom, top, front, 1.0))

    def label(x, y, text, **place):
        item = Label(x, y, background, align="right", **place)
        item.set_text(text)
        actors.extend(item.actors)

    boxed(_BAR_BOTTOM, _BAR_TOP, ribbon_values.SCALE)
    label(_BAR_RIGHT, _TITLE_BOTTOM, values.title, valign="bottom")
    for fraction, text in values.ticks():
        y = _BAR_BOTTOM + fraction * (_BAR_TOP - _BAR_BOTTOM)
        label(_BAR_LEFT, y, text, offset=(-8, 0))
    if missing:
        boxed(_SWATCH_BOTTOM, _SWATCH_TOP, (ribbon_values.NO_VALUE,) * 2)
        label(
            _BAR_LEFT,
            0.5 * (_SWATCH_BOTTOM + _SWATCH_TOP),
            "no value",
            offset=(-8, 0),
        )
    return actors


def time_label(background):
    return Label(0.02, 0.98, background, valign="top")


def finite(value):
    """The value, or None when it is no usable number."""
    return value if value is not None and math.isfinite(value) else None
