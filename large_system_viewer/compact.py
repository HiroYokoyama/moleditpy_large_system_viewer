"""Compact display of a periodic box: every molecule at its image nearest to the center.

MD programs store any triclinic box, a rhombic dodecahedron included, as three vectors,
which drawn as they are give a tilted parallelepiped.  The same box around a center is
the set of points nearer to it than to any of its images: the Wigner-Seitz cell of the
vectors.  Here molecules are moved into that cell by whole box vectors, and its edges
are calculated from the vectors, so no box shape is a special case.

All of it rests on a reduced basis of the same lattice: in three dimensions the planes
that bound the cell then belong to vectors with coefficients -1, 0 or 1.
"""

from itertools import combinations, product

try:
    import numpy as np
except ImportError:  # pragma: no cover - numpy is a host dependency
    np = None

from . import elements

_MAX_SOLUTE = 100  # molecules kept together; more of them are treated as a solution
_MAX_POINTS = 400  # atoms of the solute compared to find which molecules touch

# One of each pair v, -v of the lattice vectors that can bound the cell
_HALF = [c for c in product((-1, 0, 1), repeat=3) if c > (0, 0, 0)]


def _norm2(vectors):
    return np.einsum("...i,...i", vectors, vectors)


def reduce_basis(box):
    """Integer matrix M such that M @ box is a Minkowski-reduced basis of the lattice."""
    box = np.asarray(box, dtype=np.float64)
    m = np.eye(3, dtype=np.int64)
    changed = True
    while changed:
        changed = False
        m = m[np.argsort(_norm2(m @ box), kind="stable")]
        for i in (1, 2):
            # Subtract the combination of the shorter vectors that leaves the least.
            lower = m[:i]
            coefficients = np.linalg.lstsq((lower @ box).T, m[i] @ box, rcond=None)[0]
            near = np.round(coefficients).astype(np.int64)
            steps = np.array(list(product((-1, 0, 1), repeat=i)), dtype=np.int64)
            trials = m[i] - (near + steps) @ lower
            lengths = _norm2(trials @ box)
            best = int(np.argmin(lengths))
            if lengths[best] < _norm2(m[i] @ box) * (1.0 - 1e-9):
                m[i] = trials[best]
                changed = True
                break
    return m


class Cell:
    """The Wigner-Seitz cell of three box vectors (rows), around the origin."""

    def __init__(self, box):
        self.box = np.asarray(box, dtype=np.float64)
        self.to_box = reduce_basis(self.box)
        self.basis = self.to_box @ self.box
        self.inverse = np.linalg.inv(self.basis)
        self._coefficients = np.array(_HALF, dtype=np.int64)
        self._vectors = self._coefficients @ self.basis
        self._duals = (self._vectors / _norm2(self._vectors)[:, None]).T

    def images(self, vectors):
        """Box-vector counts (int [N, 3]) to add so that each vector is the shortest."""
        vectors = np.asarray(vectors, dtype=np.float64)
        counts = -np.round(vectors @ self.inverse).astype(np.int64)
        rest = vectors + counts @ self.basis
        rows = np.arange(len(vectors))
        # Rounding alone is wrong near the corners of a tilted cell. A vector is the
        # shortest one exactly when it is inside every plane of the cell, and each
        # step through a plane makes it shorter, so this ends.
        while len(rows):
            along = rest[rows] @ self._duals
            k = np.argmax(np.abs(along), axis=1)
            steps = along[np.arange(len(rows)), k]
            outside = np.abs(steps) > 0.5 + 1e-9
            rows, k, steps = rows[outside], k[outside], np.round(steps[outside])
            move = -steps.astype(np.int64)[:, None] * self._coefficients[k]
            counts[rows] += move
            rest[rows] += move @ self.basis
        return counts @ self.to_box

    def outline(self):
        """(vertices [V, 3], edges [(i, j), ...]) of the cell around the origin."""
        normals = np.concatenate([self._vectors, -self._vectors])
        lengths = np.sqrt(_norm2(normals))
        normals = normals / lengths[:, None]
        distances = lengths / 2.0
        scale = float(distances.min())
        a, b, c = np.array(list(combinations(range(len(normals)), 3))).T
        bc = np.cross(normals[b], normals[c])
        det = _norm2_pair(normals[a], bc)
        solid = np.abs(det) > 1e-7
        a, b, c, bc, det = a[solid], b[solid], c[solid], bc[solid], det[solid]
        points = (
            distances[a, None] * bc
            + distances[b, None] * np.cross(normals[c], normals[a])
            + distances[c, None] * np.cross(normals[a], normals[b])
        ) / det[:, None]
        gaps = points @ normals.T - distances
        inside = gaps.max(axis=1) < 1e-6 * scale
        points = points[inside]
        on_plane = gaps[inside] > -1e-5 * scale
        # Coordinates rounded in the file split a corner where four faces meet into
        # several very close ones, which are one corner again here.
        vertices, planes = [], []
        while len(points):
            same = _norm2(points - points[0]) < (2e-3 * scale) ** 2
            vertices.append(points[same].mean(axis=0))
            planes.append(on_plane[same].any(axis=0))
            points, on_plane = points[~same], on_plane[~same]
        planes = np.array(planes, dtype=np.int64)
        shared = planes @ planes.T
        edges = [
            (i, j)
            for i, j in combinations(range(len(vertices)), 2)
            if shared[i, j] >= 2 and _is_edge(planes, i, j)
        ]
        return np.array(vertices), edges


def _norm2_pair(a, b):
    return np.einsum("ij,ij->i", a, b)


def _is_edge(planes, i, j):
    """True when no third corner lies on all the planes that i and j share."""
    common = planes[i] * planes[j]
    return int((planes @ common == common.sum()).sum()) == 2


class CompactPlan:
    """The molecules of a system, and those the cell is centered on.

    The center is the protein or nucleic acid, all of its chains; without one, the
    largest molecule that exists once; without that too, the center of the box.
    Other molecules with no more copies than the solute, such as bound ligands, stay
    beside it but do not move the center.  Water and single atoms never belong to it.
    """

    def __init__(self, system):
        n = system.n_atoms
        self.molecule = _molecules(n, system.bonds)  # molecule number of each atom
        self.sizes = np.bincount(self.molecule)
        self.solute, n_core = self._find_solute(system)
        self.core_atoms = np.nonzero(np.isin(self.molecule, self.solute[:n_core]))[0]
        self._prepare_contacts(system)

    def _sum(self, values):
        return np.bincount(self.molecule, weights=values, minlength=len(self.sizes))

    def _find_solute(self, system):
        """(molecules from the largest one of the core, number of them in the core)."""
        z = system.numbers.astype(np.float64)
        kinds = np.column_stack([self.sizes, *(self._sum(z**p) for p in (1, 2, 3))])
        _, kind, copies = np.unique(
            kinds, axis=0, return_inverse=True, return_counts=True
        )
        copies = copies[kind.reshape(-1)]
        water = (kinds[:, 1] == 10) & (kinds[:, 2] == 66)  # one O, two H
        other = (self.sizes > 1) & ~water
        core = self._biopolymers(system) & other
        if not core.any():
            single = np.nonzero(other & (copies == 1))[0]
            core[single[np.argsort(-self.sizes[single], kind="stable")[:1]]] = True
        core = np.nonzero(core)[0]
        if not 0 < len(core) <= _MAX_SOLUTE:
            return np.empty(0, dtype=np.int64), 0
        core = core[np.argsort(-self.sizes[core], kind="stable")]
        beside = other & (copies <= len(core))
        beside[core] = False
        beside = np.nonzero(beside)[0]
        if len(core) + len(beside) > _MAX_SOLUTE:
            beside = beside[:0]
        return np.concatenate([core, beside]), len(core)

    def _biopolymers(self, system):
        """Molecules of more than one residue with an amino acid or a nucleotide."""
        found = np.zeros(len(self.sizes), dtype=bool)
        if system.resnames is None or system.resids is None:
            return found
        known = {
            name: elements.is_biopolymer(name.strip().upper())
            for name in set(system.resnames)
        }
        polymer = np.fromiter(
            (known[name] for name in system.resnames), bool, system.n_atoms
        )
        found[self.molecule[polymer]] = True
        resids = np.asarray(system.resids, dtype=np.int64)
        low = np.full(len(self.sizes), np.iinfo(np.int64).max)
        high = np.full(len(self.sizes), np.iinfo(np.int64).min)
        np.minimum.at(low, self.molecule, resids)
        np.maximum.at(high, self.molecule, resids)
        return found & (high > low)

    def _prepare_contacts(self, system):
        """Pairs of sampled solute atoms, sorted by their pair of molecules."""
        self._pairs = None
        if len(self.solute) < 2:
            return
        share = max(_MAX_POINTS // len(self.solute), 1)
        atoms, owner = [], []
        for number, molecule in enumerate(self.solute):
            own = np.nonzero(self.molecule == molecule)[0]
            heavy = own[system.numbers[own] > 1]
            own = heavy if len(heavy) else own
            take = np.linspace(0, len(own) - 1, min(share, len(own))).round()
            atoms.append(own[take.astype(np.int64)])
            owner.append(np.full(len(take), number))
        atoms, owner = np.concatenate(atoms), np.concatenate(owner)
        p, q = np.triu_indices(len(atoms), 1)
        apart = owner[p] != owner[q]
        p, q = p[apart], q[apart]
        key = owner[p] * len(self.solute) + owner[q]
        order = np.argsort(key, kind="stable")
        key = key[order]
        starts = np.nonzero(np.r_[True, key[1:] != key[:-1]])[0]
        group = np.repeat(np.arange(len(starts)), np.diff(np.r_[starts, len(key)]))
        self._pairs = (atoms[p[order]], atoms[q[order]], starts, group)
        self._pair_molecules = np.array(divmod(key[starts], len(self.solute))).T

    def _assemble(self, positions, cell):
        """Box-vector counts of the solute molecules that put them side by side.

        Each molecule takes the image with the most contacts, starting from the
        largest one, which stays where it is.  Contacts, unlike the distance between
        centers, do not change when the whole complex turns.
        """
        counts = np.zeros((len(self.solute), 3), dtype=np.int64)
        if self._pairs is None:
            return counts
        first, second, starts, group = self._pairs
        d = positions[second].astype(np.float64) - positions[first]
        images = -np.round(d @ cell.inverse).astype(np.int64)
        r2 = np.maximum(_norm2(d + images @ cell.basis), 1e-6)
        near = r2 < 4.0 * np.minimum.reduceat(r2, starts)[group]
        # One integer per (pair of molecules, image): far faster to sort than rows
        span = int(np.abs(images).max()) + 1
        digits = images[near] + span
        base = 2 * span + 1
        key = group[near]
        for axis in range(3):
            key = key * base + digits[:, axis]
        _, first_row, which = np.unique(key, return_index=True, return_inverse=True)
        votes = np.column_stack([group[near], images[near]])[first_row]
        weights = np.bincount(which.reshape(-1), weights=r2[near] ** -3.0)
        n = len(self.solute)
        contact = np.zeros((n, n))
        image = np.zeros((n, n, 3), dtype=np.int64)
        for (pair, *shift), weight in zip(votes.tolist(), weights.tolist()):
            i, j = self._pair_molecules[pair]
            if weight > contact[i, j]:
                contact[i, j] = contact[j, i] = weight
                image[i, j] = shift
                image[j, i] = np.negative(shift)
        placed = np.zeros(n, dtype=bool)
        placed[0] = True
        while not placed.all():
            open_pairs = np.where(placed[:, None] & ~placed[None, :], contact, -1.0)
            i, j = np.unravel_index(int(np.argmax(open_pairs)), (n, n))
            counts[j] = counts[i] + image[i, j]
            placed[j] = True
        return counts @ cell.to_box

    def centers(self, positions):
        """Mean position of the atoms of every molecule."""
        sums = [self._sum(positions[:, k]) for k in range(3)]
        return np.column_stack(sums) / self.sizes[:, None]

    def apply(self, positions, box, origin=None, home=None):
        """(moved positions, center of the cell) for a frame with whole molecules.

        ``home`` is the center in the first frame: the solute is shown at the image
        nearest to it, so it does not jump when the file wraps it back into the box.
        """
        cell = Cell(box)
        counts = np.zeros((len(self.sizes), 3), dtype=np.int64)
        if len(self.solute):
            own = self._assemble(positions, cell)
            counts[self.solute] = own
            moved = counts[self.molecule[self.core_atoms]] @ cell.box
            center = (positions[self.core_atoms] + moved).mean(axis=0)
            if home is not None:
                back = cell.images((center - home)[None])[0]
                counts[self.solute] += back
                center = center + back @ cell.box
        else:
            start = np.zeros(3) if origin is None else np.asarray(origin, np.float64)
            center = start + cell.box.sum(axis=0) / 2.0
        free = np.ones(len(self.sizes), dtype=bool)
        free[self.solute] = False
        counts[free] = cell.images(self.centers(positions)[free] - center)
        rows = np.nonzero(counts.any(axis=1)[self.molecule])[0]
        if not len(rows):
            return positions, center
        out = positions.astype(np.float64, copy=True)
        out[rows] += (counts @ cell.box)[self.molecule[rows]]
        return out.astype(positions.dtype, copy=False), center


def _molecules(n_atoms, bonds):
    """Number of the bonded molecule of every atom, 0 to the count - 1."""
    label = np.arange(n_atoms)
    bonds = np.asarray(bonds, dtype=np.int64).reshape(-1, 2)
    a, b = bonds[:, 0], bonds[:, 1]
    while len(a):
        # Hook the larger root of each bond to the smaller one, then flatten.
        ra, rb = label[a], label[b]
        apart = ra != rb
        if not apart.any():
            break
        a, b, ra, rb = a[apart], b[apart], ra[apart], rb[apart]
        np.minimum.at(label, np.maximum(ra, rb), np.minimum(ra, rb))
        while True:
            flat = label[label]
            if np.array_equal(flat, label):
                break
            label = flat
    return np.unique(label, return_inverse=True)[1].reshape(-1)
