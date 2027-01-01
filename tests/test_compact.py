"""The compact display of a periodic box (Wigner-Seitz cell around the solute)."""

from itertools import product

import pytest

np = pytest.importorskip("numpy")

from large_system_viewer import compact, formats, settings
from large_system_viewer.session import MODE_VIEW_ONLY, Session
from large_system_viewer.system import System

L = 30.0
DODECAHEDRON = np.array([[L, 0, 0], [0, L, 0], [L / 2, L / 2, L / np.sqrt(2)]])
OCTAHEDRON = np.array(
    [
        [L, 0, 0],
        [L / 3, L * 2 * np.sqrt(2) / 3, 0],
        [-L / 3, L * np.sqrt(2) / 3, L * np.sqrt(6) / 3],
    ]
)
HEXAGONAL = np.array([[L, 0, 0], [L / 2, L * np.sqrt(3) / 2, 0], [0, 0, 40.0]])
RECTANGULAR = np.diag([30.0, 35.0, 40.0])
TILTED = np.array([[20.0, 0, 0], [57.0, 23.0, 0], [-71.0, 64.0, 19.0]])
BOXES = {
    "dodecahedron": DODECAHEDRON,
    "octahedron": OCTAHEDRON,
    "hexagonal": HEXAGONAL,
    "rectangular": RECTANGULAR,
    "tilted": TILTED,
}


@pytest.fixture(params=BOXES.values(), ids=BOXES.keys())
def box(request):
    return request.param


def _volume(points, edges):
    """Volume of a convex cell around the origin, from its faces."""
    neighbours = {k: set() for k in range(len(points))}
    for i, j in edges:
        neighbours[i].add(j)
        neighbours[j].add(i)
    faces = set()
    for i, near in neighbours.items():
        for j, k in product(near, near):
            if j < k:
                normal = np.cross(points[j] - points[i], points[k] - points[i])
                normal /= np.linalg.norm(normal)
                height = points @ normal
                if height[i] < 0:
                    normal, height = -normal, -height
                if height.max() < height[i] + 1e-6:
                    on = np.nonzero(height > height[i] - 1e-6)[0]
                    faces.add(tuple(on.tolist()))
    total = 0.0
    for face in faces:
        corners = points[list(face)]
        middle = corners.mean(axis=0)
        u = corners[0] - middle
        u /= np.linalg.norm(u)
        normal = np.cross(u, corners[1] - middle)
        for other in corners[2:]:
            trial = np.cross(u, other - middle)
            if np.linalg.norm(trial) > np.linalg.norm(normal):
                normal = trial
        normal /= np.linalg.norm(normal)
        angle = np.arctan2(
            (corners - middle) @ np.cross(normal, u), (corners - middle) @ u
        )
        ring = corners[np.argsort(angle)]
        twice = np.cross(ring, np.roll(ring, -1, axis=0)).sum(axis=0)
        total += abs(twice @ middle) / 6.0
    return total, len(faces)


@pytest.mark.parametrize(
    ("name", "counts"),
    [
        ("dodecahedron", (14, 24, 12)),
        ("octahedron", (24, 36, 14)),
        ("hexagonal", (12, 18, 8)),
        ("rectangular", (8, 12, 6)),
    ],
)
def test_outline_of_named_shapes(name, counts):
    points, edges = compact.Cell(BOXES[name]).outline()
    volume, faces = _volume(points, edges)
    assert (len(points), len(edges), faces) == counts
    assert volume == pytest.approx(abs(np.linalg.det(BOXES[name])), rel=1e-6)


def test_outline_of_a_tilted_box_has_the_volume_of_the_box():
    points, edges = compact.Cell(TILTED).outline()
    volume, faces = _volume(points, edges)
    assert len(points) - len(edges) + faces == 2
    assert volume == pytest.approx(abs(np.linalg.det(TILTED)), rel=1e-6)


def test_outline_survives_the_rounding_of_a_gro_file():
    points, edges = compact.Cell(np.round(DODECAHEDRON, 4)).outline()
    assert (len(points), len(edges)) == (14, 24)


def test_rectangular_outline_is_the_box_itself():
    points, _edges = compact.Cell(RECTANGULAR).outline()
    assert np.allclose(np.abs(points), [15.0, 17.5, 20.0])


def test_reduced_basis_spans_the_same_lattice(box):
    m = compact.reduce_basis(box)
    assert m.dtype.kind == "i" and abs(round(np.linalg.det(m))) == 1


def test_images_are_the_nearest_of_a_brute_force_search(box):
    rng = np.random.default_rng(1)
    vectors = rng.uniform(-60, 60, (400, 3))
    cell = compact.Cell(box)
    counts = cell.images(vectors)
    assert counts.dtype.kind == "i"
    found = np.linalg.norm(vectors + counts @ box, axis=1)
    near = vectors - np.round(vectors @ np.linalg.inv(cell.basis)) @ cell.basis
    shifts = np.array(list(product(range(-3, 4), repeat=3))) @ cell.basis
    best = np.linalg.norm(near[:, None] + shifts, axis=2).min(axis=1)
    assert np.allclose(found, best)


def test_rounding_alone_would_be_wrong_for_the_dodecahedron():
    rng = np.random.default_rng(2)
    vectors = rng.uniform(-30, 30, (400, 3))
    rounded = vectors - np.round(vectors @ np.linalg.inv(DODECAHEDRON)) @ DODECAHEDRON
    counts = compact.Cell(DODECAHEDRON).images(vectors)
    found = np.linalg.norm(vectors + counts @ DODECAHEDRON, axis=1)
    assert (np.linalg.norm(rounded, axis=1) > found + 0.1).any()


# ---------------------------------------------------------------- molecules


def _chain(start, n, step=(1.5, 0.0, 0.0)):
    return np.asarray(start, float) + np.arange(n)[:, None] * np.asarray(step)


def _build(parts):
    """System and positions of (kind, coordinates) parts; each part is a molecule."""
    numbers, bonds, resnames, resids, positions = [], [], [], [], []
    for number, (kind, xyz) in enumerate(parts):
        first, n = len(numbers), len(xyz)
        numbers += [8, 1, 1] if kind == "SOL" else [11] if kind == "NA" else [6] * n
        if kind == "SOL":
            bonds += [(first, first + 1), (first, first + 2)]
        else:
            bonds += [(first + k, first + k + 1) for k in range(n - 1)]
        resnames += [kind] * n
        # A protein gets a residue per atom, everything else one residue
        resids += [k + 1 for k in range(n)] if kind == "ALA" else [number + 1] * n
        positions.append(np.asarray(xyz, float))
    system = System(
        numbers=np.array(numbers, dtype=np.uint8),
        bonds=np.array(bonds, dtype=np.int32).reshape(-1, 2),
        resnames=resnames,
        resids=np.array(resids, dtype=np.int32),
    )
    return system, np.concatenate(positions).astype(np.float32)


def _water(rng, box, n):
    at = rng.uniform(0, 1, (n, 3)) @ box
    return [("SOL", p + [[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0]]) for p in at]


def _wrapped(positions, box):
    fractions = positions.astype(float) @ np.linalg.inv(box)
    return ((fractions - np.floor(fractions)) @ box).astype(np.float32)


def _session(system, frames, box, **kwargs):
    frames = formats.ArrayFrames(
        np.asarray(frames, dtype=np.float32), default_box=box, default_origin=None
    )
    return Session(system, frames, MODE_VIEW_ONLY, path="run.gro", **kwargs)


def _longest_bond(system, positions):
    a, b = system.bonds.T
    return np.linalg.norm(positions[a] - positions[b], axis=1).max()


@pytest.mark.parametrize("whole", [True, False])
def test_frames_are_compact_around_the_protein(box, whole):
    rng = np.random.default_rng(3)
    system, positions = _build(
        [("ALA", _chain([1, 1, 1], 8)), ("NA", [[3, 3, 3]]), *_water(rng, box, 300)]
    )
    raw = _wrapped(positions, box)
    s = _session(system, [raw], box, whole=whole, compact=True)
    shown, shown_box = s.frame(0)
    assert np.array_equal(shown_box, box)  # the box of the file is not changed
    assert _longest_bond(system, shown) < 1.6
    shifts = (shown.astype(float) - raw) @ np.linalg.inv(box)
    assert np.allclose(shifts, np.round(shifts), atol=1e-5)
    plan, cell = s._compact_plan, compact.Cell(box)
    assert np.allclose(s.center(0), shown[:8].mean(axis=0), atol=1e-4)
    along = (plan.centers(shown) - s.center(0)) @ cell._duals
    assert np.abs(along).max() < 0.5 + 1e-5


def test_without_a_solute_the_center_is_that_of_the_box():
    rng = np.random.default_rng(4)
    system, positions = _build(_water(rng, DODECAHEDRON, 100))
    s = _session(system, [positions], DODECAHEDRON, compact=True)
    assert not len(_solute(s))
    assert np.allclose(s.center(0), DODECAHEDRON.sum(axis=0) / 2)


def _solute(session):
    session.frame(0)
    return session._compact_plan.solute


def test_the_largest_single_molecule_is_a_solute_too():
    rng = np.random.default_rng(5)
    ethanol = [("LIG", _chain([x, 5, 5], 3)) for x in (2, 12)]
    system, positions = _build(
        [*ethanol, ("DRG", _chain([5, 20, 5], 9)), *_water(rng, RECTANGULAR, 30)]
    )
    s = _session(system, [positions], RECTANGULAR, compact=True)
    assert _solute(s).tolist() == [2]
    assert np.allclose(s.center(0), positions[6:15].mean(axis=0), atol=1e-4)


def test_chains_and_ligand_stay_together_while_the_complex_turns():
    """Two chains and a ligand in contact, rotated and wrapped differently."""
    rng = np.random.default_rng(6)
    parts = [
        ("ALA", _chain([0, 0, 0], 12)),
        ("ALA", _chain([0, 4, 0], 10)),
        ("LIG", _chain([0, 8, 0], 4)),
    ]
    system, complex_ = _build([*parts, *_water(rng, DODECAHEDRON, 50)])
    n = 26
    frames = []
    for k in range(24):
        angle = 2 * np.pi * k / 24
        c, si = np.cos(angle), np.sin(angle)
        turn = np.array([[c, si, 0], [-si, c, 0], [0, 0, 1]])
        frame = complex_.copy()
        body = (complex_[:n] - complex_[:n].mean(axis=0)) @ turn
        frame[:n] = body + [14 + 0.5 * k, 12, 9]
        frames.append(_wrapped(frame, DODECAHEDRON))
    s = _session(system, frames, DODECAHEDRON, compact=True)
    centers = []
    for k in range(24):
        shown = s.frame(k)[0]
        for a, b in ((slice(0, 12), slice(12, 22)), (slice(12, 22), slice(22, 26))):
            d = np.linalg.norm(shown[a][:, None] - shown[b][None], axis=2)
            assert d.min() == pytest.approx(4.0, abs=1e-3)
        centers.append(s.center(k))
    assert np.linalg.norm(np.diff(centers, axis=0), axis=1).max() < 1.0


def test_a_frame_does_not_depend_on_the_order_of_reading():
    rng = np.random.default_rng(7)
    system, positions = _build(
        [("ALA", _chain([1, 1, 1], 8)), *_water(rng, DODECAHEDRON, 20)]
    )
    frames = [_wrapped(positions + 4.0 * k, DODECAHEDRON) for k in range(5)]
    forward = _session(system, frames, DODECAHEDRON, compact=True)
    for k in range(5):
        forward.frame(k)
    direct = _session(system, frames, DODECAHEDRON, compact=True)
    assert np.array_equal(direct.frame(4)[0], forward.frame(4)[0])


def test_off_by_default_and_reversible():
    assert settings.DEFAULTS["compact_cell"] is False
    rng = np.random.default_rng(8)
    system, positions = _build(_water(rng, DODECAHEDRON, 20))
    s = _session(system, [positions], DODECAHEDRON, whole=True)
    before = s.frame(0)[0]
    assert s.center(0) is None
    assert s.set_compact(True) and not s.set_compact(True)
    assert not np.array_equal(s.frame(0)[0], before)
    assert s.set_compact(False) and s.center(0) is None
    assert np.array_equal(s.frame(0)[0], before)


def test_frames_without_a_box_are_left_alone():
    system, positions = _build([("ALA", _chain([1, 1, 1], 8))])
    s = _session(system, [positions], None, compact=True)
    assert np.array_equal(s.frame(0)[0], positions) and s.center(0) is None


def test_molecule_numbers():
    bonds = [(5, 3), (3, 4), (0, 2), (4, 6), (6, 5)]
    assert compact._molecules(8, bonds).tolist() == [0, 1, 0, 2, 2, 2, 2, 3]
    assert compact._molecules(3, np.empty((0, 2))).tolist() == [0, 1, 2]


def test_scene_outline_follows_a_changing_box():
    from large_system_viewer.render import cell_corners, cell_outline

    points, edges = cell_outline(DODECAHEDRON)
    assert np.array_equal(points, cell_corners(DODECAHEDRON)) and len(edges) == 12
    center = np.array([1.0, 2.0, 3.0])
    points, edges = cell_outline(DODECAHEDRON, center=center)
    assert len(edges) == 24 and np.allclose(points.mean(axis=0), center)
