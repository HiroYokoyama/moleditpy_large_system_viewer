"""Bonds found again in every frame of a trajectory."""

from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("vtkmodules.vtkRenderingCore")
pytest.importorskip("rdkit")
pytest.importorskip("PySide6")

from large_system_viewer import controller as ctl
from large_system_viewer import formats, host, render, settings
from large_system_viewer.bonds import frame_bonds, perceive_bonds
from large_system_viewer.system import System

# H moves from the first O to the second one.
TRANSFER = "".join(
    f"3\nframe {k}\nO 0 0 0\nH {x} 0 0\nO 2.6 0 0\n"
    for k, x in enumerate((0.96, 1.0, 1.64))
)
SDF = """
  test

  3  2  0  0  0  0  0  0  0  0999 V2000
    0.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    1.2000    0.0000    0.0000 O   0  0  0  0  0  0  0  0  0  0  0  0
    0.0000    3.0000    0.0000 Na  0  0  0  0  0  0  0  0  0  0  0  0
  2  1  2  0
  1  3  1  0
M  END
$$$$
"""


@pytest.fixture
def ctrl(monkeypatch, qapp):
    """A controller with real files and real VTK scenes, but a fake host."""
    from vtkmodules.vtkRenderingCore import vtkRenderer

    renderer = vtkRenderer()
    plotter = SimpleNamespace(
        renderer=renderer,
        add_actor=lambda actor, **kw: renderer.AddViewProp(actor),
        remove_actor=lambda actor, **kw: renderer.RemoveViewProp(actor),
        render=lambda: None,
    )
    state = {"style": ctl.STYLE_NAME, "mol": None}
    context = SimpleNamespace(
        get_main_window=lambda: SimpleNamespace(),
        show_status_message=lambda *a: None,
    )
    c = ctl.Controller(context, values=dict(settings.DEFAULTS))

    def load(_mw, mol):
        state["mol"] = mol
        c._draw(mol)

    def store(_mw, mol, positions):
        mol.GetConformer().SetPositions(np.asarray(positions, dtype=np.float64))

    for name, fn in {
        "current_style": lambda _mw: state["style"],
        "set_style": lambda _mw, s: state.update(style=s),
        "check_unsaved": lambda _mw: True,
        "is_headless": lambda: True,
        "clear_document": lambda _mw: None,
        "load_molecule": load,
        "finish_file": lambda _mw, p: None,
        "set_interaction_enabled": lambda _mw, e: None,
        "set_picking_positions": lambda _mw, p: None,
        "enter_viewer_mode": lambda _mw, **k: None,
        "redraw": lambda _mw: c._draw(state["mol"]),
        "store_positions": store,
        "plotter": lambda _mw: plotter,
        "begin_scene": lambda _mw: renderer.RemoveAllViewProps(),
        "end_scene": lambda _mw, camera, reset_camera=False: None,
        "settings": lambda _mw: {},
        "cpk_colors": lambda _mw: {},
    }.items():
        monkeypatch.setattr(host, name, fn)
    monkeypatch.setattr(settings, "save", lambda values, path=None: None)
    for name in ("show_panel", "_reset_view_later", "_sync_panel"):
        monkeypatch.setattr(c, name, lambda *a, **k: None)
    monkeypatch.setattr(c, "_later", lambda fn, delay_ms=0: None)
    c.state_ = state
    return c


def _write(tmp_path, text, name="run.xyz"):
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return str(path)


def _drawn(c):
    """The bonds in the VTK molecule on screen, as (i, j, order)."""
    mol = c.scene.actors["atoms"].GetMapper().GetInput()
    found = set()
    for k in range(mol.GetNumberOfBonds()):
        bond = mol.GetBond(k)
        ends = sorted((bond.GetBeginAtomId(), bond.GetEndAtomId()))
        found.add((*ends, bond.GetOrder()))
    return found


def test_bonds_follow_the_reaction_only_with_the_option_on(ctrl, tmp_path):
    c = ctrl
    assert c.open_trajectory(_write(tmp_path, TRANSFER))
    c.show_frame(2, commit=False)
    assert _drawn(c) == {(0, 1, 1)}  # off: the first frame's bonds
    c.show_frame(0, commit=True)

    c.set_value("dynamic_bonds", True)
    assert _drawn(c) == {(0, 1, 1)}
    c.show_frame(2, commit=False)
    assert _drawn(c) == {(1, 2, 1)}
    c.show_frame(0, commit=False)
    assert _drawn(c) == {(0, 1, 1)}

    c.show_frame(2, commit=True)
    c.set_value("dynamic_bonds", False)
    assert _drawn(c) == {(0, 1, 1)}  # the file's bonds are back


def test_unchanged_bonds_keep_the_vtk_molecule_and_actor(ctrl, tmp_path):
    c = ctrl
    c.values["dynamic_bonds"] = True
    c.open_trajectory(_write(tmp_path, TRANSFER))
    actor = c.scene.actors["atoms"]
    mol = actor.GetMapper().GetInput()
    c.show_frame(1, commit=False)
    assert actor.GetMapper().GetInput() is mol
    assert mol.GetAtom(1).GetPosition()[0] == pytest.approx(1.0)
    c.show_frame(2, commit=False)
    assert c.scene.actors["atoms"] is actor
    moved = actor.GetMapper().GetInput()
    assert moved is not mol
    assert moved.GetAtom(1).GetPosition()[0] == pytest.approx(1.64)
    assert moved.GetVertexData().GetArray("radii").GetNumberOfTuples() == 3


def test_commit_and_redraw_keep_the_frame_bonds_but_not_in_the_host(ctrl, tmp_path):
    c = ctrl
    c.values["dynamic_bonds"] = True
    c.open_trajectory(_write(tmp_path, TRANSFER))
    c.show_frame(2, commit=True)
    c.refresh()
    assert not c.session.detached
    assert _drawn(c) == {(1, 2, 1)}
    mol = c.state_["mol"]
    ends = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds()]
    assert ends == [(0, 1)]


def test_an_edited_structure_shows_its_own_bonds(ctrl, tmp_path):
    c = ctrl
    c.values["dynamic_bonds"] = True
    c.open_trajectory(_write(tmp_path, TRANSFER))
    c.show_frame(2, commit=True)
    mol = c.state_["mol"]
    mol.GetConformer().SetAtomPosition(0, (0.0, 0.5, 0.0))
    c.refresh()
    assert c.session.detached
    assert _drawn(c) == {(0, 1, 1)}


def test_view_only_files_and_the_size_limit(ctrl, tmp_path):
    c = ctrl
    c.values.update(dynamic_bonds=True, host_link_limit=1)
    c.open_trajectory(_write(tmp_path, TRANSFER))
    assert c.session.mode == ctl.MODE_VIEW_ONLY
    c.show_frame(2, commit=False)
    assert _drawn(c) == {(1, 2, 1)}
    c.set_value("dynamic_bonds_limit", 2)
    assert _drawn(c) == {(0, 1, 1)}


@pytest.mark.parametrize("option", [False, True])
def test_no_search_when_it_is_off_or_no_bonds_are_drawn(
    ctrl, tmp_path, monkeypatch, option
):
    c = ctrl
    c.values["dynamic_bonds"] = option
    c.values["representation"] = "spacefill" if option else "ball_and_stick"
    c.open_trajectory(_write(tmp_path, TRANSFER))
    monkeypatch.setattr(
        ctl.bonds, "frame_bonds", lambda *a: pytest.fail("bonds were searched")
    )
    c.show_frame(2, commit=False)


def test_file_orders_and_undetectable_bonds_are_kept(tmp_path):
    system, frames = formats.open_structure(_write(tmp_path, SDF, "a.sdf"))
    assert system.fixed_bonds.tolist() == [[0, 2]]  # no distance test bonds sodium
    bonds, orders = frame_bonds(system, frames.read(0))
    assert dict(zip(map(tuple, bonds.tolist()), orders.tolist())) == {
        (0, 1): 2,
        (0, 2): 1,
    }
    apart = frames.read(0).copy()
    apart[1, 0] = 5.0
    assert frame_bonds(system, apart)[0].tolist() == [[0, 2]]


def test_pdb_keeps_only_the_conect_records_distance_misses(tmp_path):
    atom = "HETATM{:5d} {:<4s} LIG A   1    {:8.3f}{:8.3f}{:8.3f}  1.00  0.00          {:>2s}\n"
    text = (
        atom.format(1, " C1", 0, 0, 0, "C")
        + atom.format(2, " C2", 1.34, 0, 0, "C")
        + atom.format(3, "NA", 0, 3, 0, "NA")
        + "CONECT    1    2    2    3\nEND\n"
    )
    system, frames = formats.open_structure(_write(tmp_path, text, "a.pdb"))
    assert system.fixed_bonds.tolist() == [[0, 2]]
    bonds, orders = frame_bonds(system, frames.read(0))
    assert bonds.tolist() == [[0, 1], [0, 2]] and orders.tolist() == [2, 1]


def test_frame_bonds_match_the_file_where_nothing_reacts():
    rng = np.random.default_rng(1)
    xyz = rng.uniform(0, 12, (200, 3)).astype(np.float32)
    numbers = rng.choice([1, 6, 8], 200).astype(np.uint8)
    system = System(numbers=numbers, bonds=perceive_bonds(xyz, numbers))
    bonds, orders = frame_bonds(system, xyz)
    np.testing.assert_array_equal(bonds, system.bonds)
    assert (orders == 1).all()
    none, _ = frame_bonds(system, np.arange(600).reshape(200, 3) * 10.0)
    assert none.shape == (0, 2)


def test_settings_and_panel_group():
    from large_system_viewer import panel

    assert settings.DEFAULTS["dynamic_bonds"] is False
    assert {"dynamic_bonds", "dynamic_bonds_limit"} <= set(
        panel.GROUP_KEYS["structure"]
    )
    assert render.FastScene(None).draws_bonds is False
