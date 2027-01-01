"""Keeping molecules whole across the periodic box."""

import sys
import types
from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")

from large_system_viewer import controller as ctl
from large_system_viewer import formats, host, pbc, settings
from large_system_viewer.session import MODE_CONFORMERS, MODE_HYBRID, Session

BOX = np.diag([10.0, 10.0, 10.0])


def _fake_store(log):
    """Like host.store_positions: the frame goes into the molecule's conformer."""

    def store(_mw, mol, positions):
        if mol is not None and mol.GetNumConformers():
            mol.GetConformer().SetPositions(np.asarray(positions, dtype=np.float64))
        log["stored"].append(positions.copy())

    return store


def water(o, h1, h2):
    return np.array([o, h1, h2], dtype=np.float32)


@pytest.fixture
def split_water():
    """One water whole, one split across the x face, one split across a corner."""
    pos = np.concatenate(
        [
            water([5, 5, 5], [5.96, 5, 5], [4.76, 5.93, 5]),
            water([9.8, 2, 2], [0.76 - 10 + 10, 2, 2], [9.56, 2.93, 2]),  # H1 wrapped
            water([0.2, 0.2, 9.9], [9.4, 0.2, 9.9], [0.2, 9.5, 0.6]),  # wrapped twice
        ]
    )
    bonds = np.array([[0, 1], [0, 2], [3, 4], [3, 5], [6, 7], [6, 8]])
    return pos, bonds


def test_plan_levels_follow_the_bond_graph():
    # A chain 0-1-2-3 and a star 4-(5,6,7); atom 8 unbonded.
    bonds = np.array([[0, 1], [1, 2], [2, 3], [4, 5], [4, 6], [7, 4]])
    plan = pbc.WholePlan(9, bonds)
    levels = [(p.tolist(), c.tolist()) for p, c in plan.levels]
    assert levels == [([0, 4, 4, 4], [1, 5, 6, 7]), ([1], [2]), ([2], [3])]
    assert not plan.empty
    assert pbc.WholePlan(3, np.zeros((0, 2), int)).empty


def test_make_whole_repairs_split_molecules(split_water):
    pos, bonds = split_water
    assert pbc.crosses_box(pos, BOX, bonds)
    out = pbc.make_whole(pos, BOX, pbc.WholePlan(9, bonds))
    lengths = np.linalg.norm(out[bonds[:, 1]] - out[bonds[:, 0]], axis=1)
    assert lengths.max() < 1.2
    assert out.dtype == np.float32
    np.testing.assert_allclose(out[:3], pos[:3])  # whole molecule untouched
    np.testing.assert_allclose(out[[3, 6]], pos[[3, 6]])  # roots stay in place
    # Every move is a whole number of box vectors.
    frac = (out - pos) @ np.linalg.inv(BOX)
    np.testing.assert_allclose(frac, np.round(frac), atol=1e-5)


def test_unsplit_frames_are_returned_as_is(split_water):
    pos, bonds = split_water
    whole = pbc.make_whole(pos, BOX, pbc.WholePlan(9, bonds))
    assert not pbc.crosses_box(whole, BOX, bonds)
    assert pbc.make_whole(whole, BOX, pbc.WholePlan(9, bonds)) is whole


def test_no_box_or_singular_box_is_a_no_op(split_water):
    pos, bonds = split_water
    plan = pbc.WholePlan(9, bonds)
    assert pbc.make_whole(pos, None, plan) is pos
    assert pbc.make_whole(pos, np.zeros((3, 3)), plan) is pos
    assert pbc.make_whole(pos, BOX, None) is pos
    assert not pbc.crosses_box(pos, None, bonds)


def test_triclinic_box():
    box = np.array([[10.0, 0, 0], [5.0, 8.66, 0], [0, 0, 10.0]])
    a = np.array([1.0, 1.0, 1.0])
    b = a + np.array([0.9, 0.3, 0.0])
    pos = np.array([a, b - box[1]], dtype=np.float32)  # b wrapped by -b
    out = pbc.make_whole(pos, box, pbc.WholePlan(2, np.array([[0, 1]])))
    np.testing.assert_allclose(out[1], b, atol=1e-5)


def test_long_chain_across_several_images():
    """A polymer longer than the box is unwrapped consistently along the chain."""
    n = 40
    true = np.zeros((n, 3))
    true[:, 0] = np.arange(n) * 1.0  # 39 A long in a 10 A box
    wrapped = true.copy()
    wrapped[:, 0] %= 10.0
    bonds = np.array([[i, i + 1] for i in range(n - 1)])
    out = pbc.make_whole(wrapped.astype(np.float32), BOX, pbc.WholePlan(n, bonds))
    np.testing.assert_allclose(out, true, atol=1e-5)


# ------------------------------------------------------------------ session


def _system(bonds, n):
    return SimpleNamespace(bonds=bonds, n_atoms=n, numbers=np.full(n, 8))


def test_session_repairs_file_frames(split_water):
    pos, bonds = split_water
    frames = formats.ArrayFrames(pos[None], default_box=BOX)
    s = Session(_system(bonds, 9), frames, MODE_HYBRID, path="a.gro", whole=True)
    out = s.positions(0)
    assert np.linalg.norm(out[4] - out[3]) < 1.2
    assert s.set_whole(True) is False  # unchanged
    assert s.set_whole(False) is True
    np.testing.assert_allclose(s.positions(0), pos)  # cache cleared, raw again


def test_session_plan_built_only_for_split_frames(split_water):
    pos, bonds = split_water
    whole = pbc.make_whole(pos, BOX, pbc.WholePlan(9, bonds))
    frames = formats.ArrayFrames(whole[None], default_box=BOX)
    s = Session(_system(bonds, 9), frames, MODE_HYBRID, path="a.gro", whole=True)
    s.positions(0)
    assert s._whole_plan is None


def test_session_without_box_is_untouched(split_water):
    pos, bonds = split_water
    frames = formats.ArrayFrames(pos[None])
    s = Session(_system(bonds, 9), frames, MODE_HYBRID, path="a.gro", whole=True)
    np.testing.assert_array_equal(s.positions(0), pos)
    assert s._whole_plan is None


def test_whole_is_off_unless_asked(split_water):
    pos, bonds = split_water
    frames = formats.ArrayFrames(pos[None], default_box=BOX)
    s = Session(_system(bonds, 9), frames, MODE_CONFORMERS)
    np.testing.assert_allclose(s.positions(0), pos)


# ------------------------------------------------------------------ controller


@pytest.fixture(autouse=True)
def _panel_stub(monkeypatch):
    try:
        import large_system_viewer.panel  # noqa: F401
    except ImportError:
        stub = types.ModuleType("large_system_viewer.panel")
        stub.ask_switch = lambda *a: (False, False)
        stub.show_panel = lambda c: None
        stub.panel_visible = lambda c: False
        stub.sync_toolbar = lambda c: None
        stub.close_panel = lambda c: None
        monkeypatch.setitem(sys.modules, "large_system_viewer.panel", stub)


GRO_WHOLE = """whole water in a 1 nm box
    6
    1SOL     OW    1   0.500   0.500   0.500
    1SOL    HW1    2   0.596   0.500   0.500
    1SOL    HW2    3   0.476   0.593   0.500
    2SOL     OW    4   0.980   0.200   0.200
    2SOL    HW1    5   1.056   0.200   0.200
    2SOL    HW2    6   0.956   0.293   0.200
   1.00000   1.00000   1.00000
"""


def _split_frames():
    """Two frames as an MD program writes them: atom 5 wrapped into the box."""
    whole = np.array(
        [
            [5.0, 5.0, 5.0],
            [5.96, 5.0, 5.0],
            [4.76, 5.93, 5.0],
            [9.8, 2.0, 2.0],
            [10.56, 2.0, 2.0],
            [9.56, 2.93, 2.0],
        ],
        dtype=np.float32,
    )
    split = whole.copy()
    split[4, 0] -= 10.0
    second = split.copy()
    second[:, 1] += 0.5
    return formats.ArrayFrames(np.array([split, second]), default_box=BOX)


@pytest.fixture
def ctrl(monkeypatch, tmp_path, qapp):
    pytest.importorskip("rdkit")
    from large_system_viewer import api

    log = {"stored": [], "loaded": []}
    for name, fn in {
        "current_style": lambda _mw: "ball_and_stick",
        "set_style": lambda _mw, s: None,
        "check_unsaved": lambda _mw: True,
        "is_headless": lambda: True,
        "clear_document": lambda _mw: None,
        "load_molecule": lambda _mw, m: log["loaded"].append(m),
        "finish_file": lambda _mw, p: None,
        "set_interaction_enabled": lambda _mw, e: None,
        "redraw": lambda _mw: None,
        "store_positions": _fake_store(log),
    }.items():
        monkeypatch.setattr(host, name, fn)
    monkeypatch.setattr(settings, "save", lambda values, path=None: None)
    mw = SimpleNamespace()
    api.register_reader(mw, ".fake", lambda path, n_atoms: _split_frames())
    context = SimpleNamespace(
        get_main_window=lambda: mw, show_status_message=lambda *a: None
    )
    c = ctl.Controller(context, values=dict(settings.DEFAULTS))
    for name in ("show_panel", "_render", "_reset_view_later", "_sync_panel"):
        monkeypatch.setattr(c, name, lambda *a, **k: None)
    monkeypatch.setattr(c, "_later", lambda fn, delay_ms=0: None)
    gro = tmp_path / "whole.gro"
    gro.write_text(GRO_WHOLE, encoding="utf-8")
    traj = tmp_path / "run.fake"
    traj.write_bytes(b"frames come from the registered reader")
    return c, log, str(gro), str(traj)


def _oh(positions):
    return float(np.linalg.norm(positions[4] - positions[3]))


def test_open_repairs_frame_zero_and_the_molecule_matches(ctrl):
    c, log, gro, traj = ctrl
    assert c.open_trajectory(gro, traj)
    s = c.session
    assert s.whole and _oh(s.positions(0)) < 1.2
    mol = log["loaded"][0]
    assert _oh(mol.GetConformer().GetPositions()) < 1.2
    assert s.host_matches_commit(mol)  # not detached by the repair
    c.step(1)
    assert not s.detached and s.index == 1 and _oh(log["stored"][-1]) < 1.2


def test_turning_the_setting_off_shows_raw_frames(ctrl):
    c, log, gro, traj = ctrl
    c.open_trajectory(gro, traj)
    c.set_value("whole_molecules", False)
    assert not c.session.whole and _oh(log["stored"][-1]) > 8
    assert not c.session.detached
    c.reset_keys(("whole_molecules",))
    assert c.session.whole and _oh(log["stored"][-1]) < 1.2


def test_new_sessions_follow_the_setting(ctrl):
    c, _log, gro, traj = ctrl
    c.values["whole_molecules"] = False
    c.open_trajectory(gro, traj)
    assert not c.session.whole and _oh(c.session.positions(0)) > 8


def test_restore_accepts_projects_saved_either_way(ctrl):
    from large_system_viewer.system import to_rdkit

    c, _log, gro, traj = ctrl
    data = {"path": gro, "trajectory": traj}
    raw = _split_frames().read(0)
    system, _frames = formats.open_structure(gro)
    saved_off = to_rdkit(system, raw)  # project saved with the setting off
    assert c._apply_restore(data, saved_off)
    assert not c.session.detached and not c.session.whole

    saved_on = to_rdkit(
        system, pbc.make_whole(raw, BOX, pbc.WholePlan(6, system.bonds))
    )
    assert c._apply_restore(data, saved_on)
    assert not c.session.detached and c.session.whole

    edited = to_rdkit(system, raw)
    edited.GetConformer().SetAtomPosition(0, (1.0, 1.0, 1.0))  # really edited
    assert c._apply_restore(data, edited)
    assert c.session.detached and c.session.whole


def test_compact_setting_and_projects_saved_either_way(ctrl, monkeypatch):
    from large_system_viewer import api
    from large_system_viewer.system import to_rdkit

    c, log, gro, traj = ctrl
    frames = _split_frames().read(0) + np.array([[0, 0, 0]] * 3 + [[10, 0, 0]] * 3)
    moved = formats.ArrayFrames(np.array([frames, frames + 0.5]), default_box=BOX)
    api.register_reader(c.mw, ".fake", lambda path, n_atoms: moved)
    assert c.open_trajectory(gro, traj)
    system, off = c.session.system, c.session.positions(0).copy()
    c.set_value("compact_cell", True)
    on = log["stored"][-1]
    assert c.session.compact and not np.allclose(on, off)
    assert not c.session.detached and _oh(on) < 1.2
    c.step(1)
    assert not c.session.detached

    later = []
    monkeypatch.setattr(c, "_later", lambda fn, delay_ms=0: later.append(fn))
    data = {"path": gro, "trajectory": traj}
    for setting, saved, expected in ((False, on, off), (True, off, on), (True, on, on)):
        c.values["compact_cell"] = setting
        assert c._apply_restore(data, to_rdkit(system, saved))
        assert not c.session.detached
        while later:  # what the host runs after loading the project
            later.pop(0)()
        assert c.session.compact is setting and not c.session.detached
        mol = c.session.mol
        assert np.allclose(mol.GetConformer().GetPositions(), expected, atol=1e-3)

    edited = to_rdkit(system, off)
    edited.GetConformer().SetAtomPosition(0, (1.0, 1.0, 1.0))
    assert c._apply_restore(data, edited)
    assert c.session.detached and c.session.compact


def test_setting_default_and_reset_group():
    assert settings.DEFAULTS["whole_molecules"] is True
    from large_system_viewer import panel

    assert "whole_molecules" in panel.GROUP_KEYS["box"]
    assert "compact_cell" in panel.GROUP_KEYS["box"]
