"""The displayed system and its frames."""

import logging
import os
from collections import OrderedDict

try:
    import numpy as np
except ImportError:  # pragma: no cover - numpy is a host dependency
    np = None

MODE_HYBRID = "hybrid"  # the host molecule is the committed frame
MODE_VIEW_ONLY = "view_only"  # too large for the host; drawn by the plugin alone
MODE_CONFORMERS = "conformers"  # an existing host molecule; conformers are the frames

logger = logging.getLogger(__name__)

_CACHE_FRAMES = 8


class Session:
    def __init__(
        self,
        system,
        frames,
        mode,
        path=None,
        mol=None,
        trajectory_path=None,
        whole=False,
        compact=False,
    ):
        self.system = system
        self.frames = frames
        self.mode = mode
        self.path = path
        self.trajectory_path = trajectory_path  # coordinates read by another plugin
        self.mol = mol  # host molecule (None in view-only mode)
        self.index = 0
        self.committed_index = 0
        self.detached = False
        self.stored = None  # coordinates last written into the host molecule
        self.selections = {}  # named selections over this session's topology
        self.ribbon_values = None  # RibbonValues from another plugin
        self.whole = bool(whole)  # keep bonded molecules whole across the box
        self._whole_plan = None
        self.compact = bool(compact)  # every molecule at its image nearest the center
        self._compact_plan = None
        self._home = None  # center in the first frame
        self._cache = OrderedDict()

    @property
    def n_frames(self):
        return self.frames.n_frames

    @property
    def n_atoms(self):
        return self.system.n_atoms

    @property
    def title(self):
        if self.path and self.trajectory_path:
            return (
                f"{os.path.basename(self.path)} + "
                f"{os.path.basename(self.trajectory_path)}"
            )
        if self.path:
            return os.path.basename(self.path)
        return "current molecule"

    @property
    def can_play(self):
        return self.n_frames > 1 and not self.detached

    def frame(self, index):
        """(positions float32 [N, 3], box or None) for a frame, cached."""
        return self._shown(index)[:2]

    def center(self, index=None):
        """Center of the compact cell of a frame, or None when it is not compact."""
        return self._shown(self.index if index is None else index)[2]

    def _shown(self, index):
        """(positions, box, center) as displayed."""
        index = int(index) % max(self.n_frames, 1)
        hit = self._cache.get(index)
        if hit is not None:
            self._cache.move_to_end(index)
            return hit
        positions, box = self.frames.read_frame(index)
        center = None
        if box is not None and (self.whole or self.compact):
            positions = self._make_whole(positions, box)
        if box is not None and self.compact:
            positions, center = self._make_compact(positions, box, index)
        value = (positions, box, center)
        self._cache[index] = value
        if len(self._cache) > _CACHE_FRAMES:
            self._cache.popitem(last=False)
        return value

    def set_whole(self, whole):
        """Turn molecule repair on or off; True when that changes the frames."""
        whole = bool(whole)
        if whole == self.whole:
            return False
        self.whole = whole
        self._cache.clear()
        return True

    def set_compact(self, compact):
        """Turn the compact cell on or off; True when that changes the frames."""
        compact = bool(compact)
        if compact == self.compact:
            return False
        self.compact = compact
        self._cache.clear()
        return True

    def _make_compact(self, positions, box, index):
        from .compact import CompactPlan

        if self._compact_plan is None:
            self._compact_plan = CompactPlan(self.system)
        plan = self._compact_plan
        if self._home is None and index != 0 and len(plan.solute):
            first, first_box = self.frames.read_frame(0)
            if first_box is not None:
                first = self._make_whole(first, first_box)
                self._home = plan.apply(first, first_box, self.origin())[1]
        positions, center = plan.apply(positions, box, self.origin(), self._home)
        if self._home is None and index == 0:
            self._home = center
        return positions, center

    def _make_whole(self, positions, box):
        from . import pbc

        bonds = self.system.bonds
        if not pbc.crosses_box(positions, box, bonds):
            return positions
        if self._whole_plan is None:  # built on the first split frame only
            self._whole_plan = pbc.WholePlan(self.n_atoms, bonds)
        return pbc.make_whole(positions, box, self._whole_plan)

    def frame_title(self, index=None):
        """The frame's own title from the file (XYZ comment, SDF name), or ""."""
        try:
            return self.frames.title(self.index if index is None else index)
        except Exception:
            logger.debug("reading the frame title failed", exc_info=True)
            return ""

    def positions(self, index=None):
        return self.frame(self.index if index is None else index)[0]

    def box(self, index=None):
        return self.frame(self.index if index is None else index)[1]

    def origin(self):
        """The corner the session's cell starts from, or None for zero."""
        return self.frames.default_origin

    def swap_conformers(self):
        """Give the original first conformer the place of the frame shown now.

        The shown frame goes into the first conformer, so without this it would be
        there twice and the first one lost. The previous exchange is undone first.
        """
        conformers = list(self.mol.GetConformers())
        if len(conformers) != self.n_frames:
            return
        for place, source in (
            (self.committed_index, self.committed_index),
            (self.index, 0),
        ):
            positions = self.positions(source).astype(np.float64)
            conformers[place].SetPositions(positions)

    def remember_host(self, positions):
        """Record the coordinates just written into the host molecule."""
        self.stored = None if positions is None else np.array(positions, np.float32)

    def host_matches_commit(self, mol):
        """False when the host changed the coordinates since the last commit (3D edit).

        Compared with what was written into the host, not with the frame read again,
        because the frame itself changes when molecules are made whole.
        """
        if mol is None or not mol.GetNumConformers():
            return True
        committed = (
            self.stored
            if self.stored is not None
            else self.positions(self.committed_index)
        )
        current = mol.GetConformer().GetPositions()
        if current.shape != committed.shape:
            return False
        return bool(np.allclose(current, committed, atol=1e-3))

    def close(self):
        try:
            self.frames.close()
        except Exception:  # pragma: no cover - best effort
            logger.debug("closing frames failed", exc_info=True)
        self._cache.clear()
