"""Keeping bonded molecules whole across the periodic box.

MD programs often write atoms wrapped into the box, so a molecule on the boundary is
split and its bonds would be drawn across the whole box.  Each frame is repaired
along the bond graph: every atom is moved to the periodic image nearest to the atom
it is bonded to, breadth first from one root atom per molecule.  The plan (the BFS
levels) depends only on the bonds and is built once; a frame with no bond across the
box is returned unchanged without copying.
"""

from collections import deque

try:
    import numpy as np
except ImportError:  # pragma: no cover - numpy is a host dependency
    np = None


class WholePlan:
    """BFS levels of the bond graph: ``levels[k] = (parents, children)``."""

    def __init__(self, n_atoms, bonds):
        bonds = np.asarray(bonds, dtype=np.int64).reshape(-1, 2)
        self.bonds = bonds
        self.levels = _levels(int(n_atoms), bonds) if len(bonds) else []

    @property
    def empty(self):
        return not self.levels


def _levels(n_atoms, bonds):
    a = np.concatenate([bonds[:, 0], bonds[:, 1]])
    b = np.concatenate([bonds[:, 1], bonds[:, 0]])
    order = np.argsort(a, kind="stable")
    neighbours = b[order].tolist()
    starts = np.searchsorted(a[order], np.arange(n_atoms + 1)).tolist()
    depth = [-1] * n_atoms
    parent = [-1] * n_atoms
    for root in np.unique(bonds).tolist():
        if depth[root] >= 0:
            continue
        depth[root] = 0
        queue = deque([root])
        while queue:
            atom = queue.popleft()
            for other in neighbours[starts[atom] : starts[atom + 1]]:
                if depth[other] < 0:
                    depth[other] = depth[atom] + 1
                    parent[other] = atom
                    queue.append(other)
    depth = np.asarray(depth)
    parent = np.asarray(parent)
    children = np.nonzero(depth > 0)[0]
    if not len(children):
        return []
    by_depth = children[np.argsort(depth[children], kind="stable")]
    bounds = np.searchsorted(depth[by_depth], np.arange(1, depth.max() + 2))
    return [
        (parent[by_depth[lo:hi]], by_depth[lo:hi])
        for lo, hi in zip(bounds[:-1], bounds[1:])  # noqa: RUF007 - Python 3.9
        if hi > lo
    ]


def crosses_box(positions, box, bonds):
    """True when some bond is longer than half a cell vector (split by the box)."""
    if box is None or not len(bonds):
        return False
    inv = np.linalg.inv(np.asarray(box, dtype=np.float64))
    d = positions[bonds[:, 1]].astype(np.float64) - positions[bonds[:, 0]]
    return bool(np.any(np.abs(d @ inv) > 0.5))


def make_whole(positions, box, plan):
    """Positions with every bonded molecule whole; the input when nothing is split."""
    if box is None or plan is None or plan.empty:
        return positions
    box = np.asarray(box, dtype=np.float64)
    try:
        inv = np.linalg.inv(box)
    except np.linalg.LinAlgError:
        return positions
    if not crosses_box(positions, box, plan.bonds):
        return positions
    out = positions.astype(np.float64, copy=True)
    for parents, children in plan.levels:
        shift = np.round((out[children] - out[parents]) @ inv)
        moved = np.any(shift != 0.0, axis=1)
        if moved.any():
            out[children[moved]] -= shift[moved] @ box
    return out.astype(positions.dtype, copy=False)
