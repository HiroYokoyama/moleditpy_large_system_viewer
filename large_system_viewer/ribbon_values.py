"""Values per residue that another plugin gives to the ribbon (hub.set_ribbon_values).

The values belong to one session and go away with it; they are no setting.  A residue
takes the value of its CA atom, and one without a value keeps a neutral colour.
"""

import math
from dataclasses import dataclass

try:
    import numpy as np
except ImportError:  # pragma: no cover - numpy is a host dependency
    np = None

MODE = "values"  # the ribbon colour mode while values are shown
# Blue, light gray, orange: told apart with every common colour vision deficiency.
SCALE = ((44, 105, 176), (221, 221, 221), (230, 97, 0))
NO_VALUE = (96, 96, 96)
_LABEL_LENGTH = 40


@dataclass
class RibbonValues:
    values: "np.ndarray"  # float64 [n_atoms], NaN where there is no value
    label: str
    unit: str
    low: float  # smallest and largest value of a CA atom
    high: float
    minimum: float | None = None  # a range set by hand; None for the automatic one
    maximum: float | None = None
    shown: bool = True  # False while another "Colour by" is chosen

    @property
    def title(self):
        return f"{self.label} ({self.unit})" if self.unit else self.label

    @property
    def automatic(self):
        return self.minimum is None and self.maximum is None

    @property
    def range(self):
        """(low, high) of the colour scale; an end that is not set is automatic."""
        low = self.low if self.minimum is None else self.minimum
        high = self.high if self.maximum is None else self.maximum
        if high > low:
            return low, high
        margin = 0.5 * abs(low) or 0.5  # one value only, or an end beyond the data
        if self.maximum is not None:
            return high - margin, high
        if self.minimum is not None:
            return low, low + margin
        return low - margin, high + margin

    def set_range(self, minimum=None, maximum=None):
        low, high = _number(minimum), _number(maximum)
        if low is not None and high is not None and not high > low:
            raise ValueError("the maximum must be larger than the minimum")
        self.minimum, self.maximum = low, high

    def ticks(self):
        """(fraction, text) of the scale labels; an end that cuts values says so."""
        low, high = self.range
        decimals = 2 - math.floor(math.log10(high - low))

        def text(value):
            if decimals > 5 or max(abs(low), abs(high)) >= 1e5:
                return f"{value:.3g}"
            return f"{round(value, max(0, decimals)) + 0.0:.{max(0, decimals)}f}"

        return (
            (0.0, ("≤ " if self.low < low else "") + text(low)),
            (0.5, text(0.5 * (low + high))),
            (1.0, ("≥ " if self.high > high else "") + text(high)),
        )

    def rgb(self, atoms):
        """uint8 colours of these atoms (indices into the structure)."""
        values = self.values[atoms]
        low, high = self.range
        known = np.isfinite(values)
        out = np.empty((len(values), 3), dtype=np.uint8)
        out[:] = NO_VALUE
        out[known] = scale_rgb((values[known] - low) / (high - low))
        return out


def scale_rgb(fractions):
    """Colours of the scale at positions 0 to 1; outside it the colour of the end."""
    stops = np.linspace(0.0, 1.0, len(SCALE))
    table = np.asarray(SCALE, dtype=np.float64)
    channels = [np.interp(fractions, stops, table[:, k]) for k in range(3)]
    return np.stack(channels, axis=-1).round().astype(np.uint8)


def _number(value):
    if value is None:
        return None
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("the range must be finite")
    return value


def _text(value):
    return " ".join(str(value or "").split())[:_LABEL_LENGTH]


def create(system, values, label, unit="", minimum=None, maximum=None):
    """RibbonValues for a structure; ValueError says why the values do not fit it."""
    values = np.array(values, dtype=np.float64)
    if values.shape != (system.n_atoms,):
        raise ValueError(
            f"{values.size} values were given for a structure of {system.n_atoms} atoms"
        )
    label = _text(label)
    if not label:
        raise ValueError("the values have no name")
    values[~np.isfinite(values)] = np.nan
    guides = system.ribbon_guides()
    if not guides.any():
        raise ValueError("the structure has no protein residues for a ribbon")
    known = values[guides & np.isfinite(values)]
    if not len(known):
        raise ValueError("no CA atom has a value")
    out = RibbonValues(
        values, label, _text(unit), float(known.min()), float(known.max())
    )
    out.set_range(minimum, maximum)
    return out
