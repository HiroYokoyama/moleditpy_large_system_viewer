"""Named selections, per-group actors, and 3D camera commands."""

from types import SimpleNamespace

import numpy as np
import pytest

from large_system_viewer import host, render, selections, settings
from large_system_viewer.system import System


@pytest.fixture
def system():
    return System(
        numbers=np.array([6, 15, 7, 8, 1, 1], dtype=np.uint8),
        bonds=np.array([[0, 1], [3, 4], [3, 5]], dtype=np.int32),
        names=["C1", "P", "N1", "OW", "HW1", "HW2"],
        resnames=["POPC", "POPC", "DA", "SOL", "SOL", "SOL"],
        resids=np.array([1, 1, 14, 22, 22, 22]),
        chains=["L", "L", "A", "W", "W", "W"],
    )


def test_select_compiles_residues_and_combines_conditions(system):
    lipids = selections.command(system, "resname popc,pope as Lipid bilayer")
    assert lipids.label == "Lipid bilayer"
    assert lipids.mask.tolist() == [True, True, False, False, False, False]
    nucleic = selections.command(system, "select chain a and resid 12-18 and element N")
    assert nucleic.mask.tolist() == [False, False, True, False, False, False]
    assert selections.command(system, "select water").mask.tolist() == [
        False,
        False,
        False,
        True,
        True,
        True,
    ]
    with pytest.raises(ValueError, match="No atoms"):
        selections.command(system, "select resname DNA")
    with pytest.raises(ValueError, match="ascending"):
        selections.command(system, "select resid 30-20")
    with pytest.raises(ValueError, match="does not contain"):
        selections.command(System(system.numbers, system.bonds), "select resname SOL")


def test_selected_styles_and_surface_follow_trajectory(system):
    pytest.importorskip("vtkmodules.vtkRenderingCore")
    from vtkmodules.vtkRenderingCore import vtkRenderer

    renderer = vtkRenderer()

    def add_actor(actor, **kwargs):
        renderer.AddViewProp(actor)

    plotter = SimpleNamespace(renderer=renderer, add_actor=add_actor)
    scene = render.FastScene(plotter)
    membrane = selections.command(system, "select resname POPC as Membrane")
    membrane.color = "#FFC040"
    water = selections.command(system, "select water as Solvent")
    water.representation = "surface"
    hidden = selections.command(system, "select name C1")
    hidden.visible = False
    water.opacity = 40
    water.color = "#4682B4"
    xyz = np.array(
        [[0, 0, 0], [1, 0, 0], [4, 0, 0], [8, 0, 0], [9, 0, 0], [8, 1, 0]],
        dtype=np.float32,
    )
    options = dict(settings.DEFAULTS, show_water=False)
    options.update(
        look=settings.appearance(options, {}, "ball_and_stick"),
        vdw=render.vdw_radii_table(),
        colors=render.color_table({}),
    )
    scene.build(system, xyz, None, options, selections=(membrane, water, hidden))
    assert scene.is_attached()
    assert set(scene.actors) == {
        "atoms",
        "selection_0",
        "selection_1",
    }
    assert scene.actors["atoms"].GetMapper().GetInput().GetNumberOfAtoms() == 1
    membrane_mapper = scene.actors["selection_0"].GetMapper()
    assert membrane_mapper.GetInput().GetNumberOfAtoms() == 2
    assert membrane_mapper.GetLookupTable().GetTableValue(6) == pytest.approx(
        (*settings.hex_to_rgb(membrane.color), 1)
    )
    assert membrane_mapper.GetBondColor() == (255, 192, 64)
    assert scene.actors["selection_1"].GetProperty().GetOpacity() == pytest.approx(0.4)
    assert scene.actors["selection_1"].GetProperty().GetColor() == pytest.approx(
        settings.hex_to_rgb(water.color)
    )
    surface = scene.actors["selection_1"].GetMapper()
    surface.Update()
    assert surface.GetInput().GetNumberOfPolys() > 0
    bounds = np.array(surface.GetInput().GetBounds())
    moved = np.array([2, 3, 4], dtype=np.float32)
    scene.update(xyz + moved)
    surface.Update()
    np.testing.assert_allclose(
        surface.GetInput().GetBounds(), bounds + np.repeat(moved, 2), atol=1e-5
    )
    water.visible = False
    plotter.remove_actor = lambda actor, **kw: renderer.RemoveViewProp(actor)
    scene.build(system, xyz, None, options, selections=(membrane, water, hidden))
    assert "selection_1" not in scene.actors
    water.visible = True
    scene.build(system, xyz, None, options, selections=(membrane, water, hidden))
    assert scene.actors["selection_1"].GetProperty().GetOpacity() == pytest.approx(0.4)


def test_session_saves_named_selection_choices(system, monkeypatch):
    from large_system_viewer import controller, formats
    from large_system_viewer.session import MODE_VIEW_ONLY, Session

    ctxt = SimpleNamespace(get_main_window=lambda: None)
    current = controller.Controller(ctxt, values=dict(settings.DEFAULTS))
    frames = formats.ArrayFrames(np.zeros((2, system.n_atoms, 3), dtype=np.float32))
    current.session = Session(system, frames, MODE_VIEW_ONLY, path="sample.gro")
    monkeypatch.setattr(current, "fast_active", lambda: True)
    monkeypatch.setattr(current, "_refresh_selections", lambda: None)
    current.select("select water as Solvent")
    current.set_selection_display("Solvent", "surface", False, 35, "#4682b4")
    other = current.select("select resname DA as Solvent")
    assert other.label == "Solvent (2)"
    assert current.select("select resname DA as Solvent") is other
    state = current.state()
    current.session = Session(system, frames, MODE_VIEW_ONLY, path="sample.gro")
    assert current._restore_selections(state)
    restored = current.named_selections["Solvent"]
    assert restored.representation == "surface"
    assert not restored.visible and restored.opacity == 35
    assert restored.color == "#4682B4"
    assert list(current.named_selections) == ["Solvent", "Solvent (2)"]
    assert current.select("select water as Solvent") is restored
    assert restored.visible and restored.representation == "surface"
    assert restored.mask.sum() == 3


def test_selection_rows_keep_independent_controls(qapp, system, monkeypatch, request):
    import shiboken6
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QColor
    from PySide6.QtWidgets import QColorDialog

    from large_system_viewer.controller import Controller
    from large_system_viewer.panel import SelectionPanel

    ctl = Controller(
        SimpleNamespace(get_main_window=lambda: None), values=dict(settings.DEFAULTS)
    )
    ctl.session = SimpleNamespace(system=system, selections={})
    monkeypatch.setattr(ctl, "fast_active", lambda: True)
    widget = SelectionPanel(ctl)
    # A parentless widget left for interpreter shutdown can crash Qt teardown.
    request.addfinalizer(lambda: shiboken6.delete(widget))
    monkeypatch.setattr(ctl, "_refresh_selections", widget.sync)
    for command in ("water as Solvent", "resname DA as DNA"):
        widget.command.setText(command)
        widget.command.returnPressed.emit()
    assert widget.groups.topLevelItemCount() == 2
    water = widget._rows["Solvent"]
    widget.groups.setCurrentItem(water)
    widget.style.setCurrentIndex(widget.style.findData("surface"))
    widget.opacity.setValue(35)
    monkeypatch.setattr(QColorDialog, "getColor", lambda *_args: QColor("#4682B4"))
    widget.color.click()
    assert widget.color.text() == "#4682B4"
    water.setCheckState(0, Qt.CheckState.Unchecked)
    assert not ctl.named_selections["Solvent"].visible
    assert ctl.named_selections["DNA"].visible
    water.setCheckState(0, Qt.CheckState.Checked)
    assert widget.style.currentData() == "surface" and widget.opacity.value() == 35
    assert ctl.named_selections["Solvent"].color == "#4682B4"
    widget.groups.setCurrentItem(widget._rows["DNA"])
    assert ctl.named_selections["DNA"].opacity == 100
    assert widget.opacity.text() == "100%" and widget.color.text() == "Default"
    widget.groups.setCurrentItem(water)
    widget.reset_color.click()
    assert ctl.named_selections["Solvent"].color is None
    assert ctl.named_selections["Solvent"].opacity == 35


@pytest.mark.parametrize(
    ("axis", "position", "up"),
    [
        ("x", (11, 2, 3), (0, 0, 1)),
        ("y", (1, 12, 3), (0, 0, 1)),
        ("z", (1, 2, 13), (0, 1, 0)),
    ],
)
def test_axis_and_projection_keep_the_same_focal_point(axis, position, up):
    camera = SimpleNamespace(
        distance=10, focal_point=(1, 2, 3), parallel_projection=False
    )
    plotter = SimpleNamespace(
        camera=camera,
        enable_parallel_projection=lambda: setattr(camera, "parallel_projection", True),
        disable_parallel_projection=lambda: setattr(
            camera, "parallel_projection", False
        ),
        render=lambda: None,
    )
    init = SimpleNamespace(settings={}, settings_dirty=False)
    mw = SimpleNamespace(
        view_3d_manager=SimpleNamespace(plotter=plotter), init_manager=init
    )
    assert host.toggle_parallel_projection(mw) is True
    # The host's own setting changes, so its redraw keeps the projection.
    assert init.settings["projection_mode"] == "Orthographic"
    assert init.settings_dirty and camera.parallel_projection
    assert host.view_from_axis(mw, axis)
    assert plotter.camera_position == (position, (1, 2, 3), up)
    assert host.toggle_parallel_projection(mw) is False
    assert init.settings["projection_mode"] == "Perspective"
    assert not camera.parallel_projection


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("", "Enter a selection"),
        ("resname POPC as", "name after 'as'"),
        ("resname POPC and", "each side of 'and'"),
        ("segment A", "Unknown selector"),
        ("resname", "Enter a value"),
        ("resname POPC,", "Enter a value"),
        ("element Xx", "element symbols"),
        ("resid twelve", "residue numbers"),
    ],
)
def test_select_reports_bad_expressions(system, text, message):
    with pytest.raises(ValueError, match=message):
        selections.command(system, text)


def test_select_all_and_element_and_atom_names(system):
    assert selections.command(system, "all").mask.all()
    assert selections.command(system, "element h").mask.tolist() == [
        False,
        False,
        False,
        False,
        True,
        True,
    ]
    assert selections.command(system, "name ow hw1").mask.sum() == 2
    assert selections.normalized_color("#4682b4") == "#4682B4"
    assert selections.normalized_color("steelblue") is None


def test_restore_skips_unusable_saved_selections(system):
    from large_system_viewer import controller, formats
    from large_system_viewer.session import MODE_VIEW_ONLY, Session

    current = controller.Controller(
        SimpleNamespace(get_main_window=lambda: None), values=dict(settings.DEFAULTS)
    )
    frames = formats.ArrayFrames(np.zeros((1, system.n_atoms, 3), dtype=np.float32))
    current.session = Session(system, frames, MODE_VIEW_ONLY, path="sample.gro")
    assert current._restore_selections({}) is False
    assert current._restore_selections({"selections": "water"}) is False
    data = {
        "selections": [
            "not a record",
            {"label": 3, "expression": "water"},
            {"label": "Gone", "expression": "resname DNA"},
            {
                "label": "Water",
                "expression": "water",
                "representation": "cartoon",
                "opacity": "50",
                "color": "blue",
            },
        ]
    }
    assert current._restore_selections(data) is True
    assert list(current.named_selections) == ["Water"]
    water = current.named_selections["Water"]
    assert water.representation == "default"
    assert water.opacity == 100 and water.color is None and water.visible


def test_plugin_reload_keeps_the_session_and_its_selections(system, monkeypatch):
    from large_system_viewer import controller, formats
    from large_system_viewer.session import MODE_VIEW_ONLY, Session

    def make():
        return controller.Controller(
            SimpleNamespace(get_main_window=lambda: None),
            values=dict(settings.DEFAULTS),
        )

    old = make()
    frames = formats.ArrayFrames(np.zeros((1, system.n_atoms, 3), dtype=np.float32))
    session = Session(system, frames, MODE_VIEW_ONLY, path="sample.gro")
    old.session = session
    water = selections.command(system, "water as Solvent")
    water.representation, water.visible, water.opacity = "surface", False, 30
    water.color = "#4682B4"
    session.selections["Solvent"] = water
    old._previous_style = "ball_and_stick"
    closed = []
    monkeypatch.setattr(old, "_close_session", lambda: closed.append(old.session))

    new = make()
    new.take_over_session(old)
    old.shutdown()

    assert new.session is session and old.session is None
    assert closed == [None]  # the earlier load did not close the shared frames
    assert new._previous_style == "ball_and_stick"
    moved = new.named_selections["Solvent"]
    assert moved is not water and moved.saved() == water.saved()
    assert moved.mask.tolist() == water.mask.tolist()


def test_selection_panel_shows_errors_without_adding_rows(qapp, system, request):
    import shiboken6

    from large_system_viewer.controller import Controller
    from large_system_viewer.panel import SelectionPanel

    ctl = Controller(
        SimpleNamespace(get_main_window=lambda: None), values=dict(settings.DEFAULTS)
    )
    widget = SelectionPanel(ctl)
    request.addfinalizer(lambda: shiboken6.delete(widget))
    widget.command.setText("water")
    widget.command.returnPressed.emit()  # no structure in the Fast style yet
    assert "Large System (Fast)" in widget.message.text()
    assert widget.groups.topLevelItemCount() == 0
    assert widget.command.text() == "water"
    assert not widget.display.isEnabled()


def test_ribbon_mode_draws_new_non_protein_groups_as_atoms(monkeypatch):
    from large_system_viewer import controller, formats
    from large_system_viewer.session import MODE_VIEW_ONLY, Session

    protein = System(
        numbers=np.array([7, 6, 6, 8, 6, 8, 1, 1], dtype=np.uint8),
        bonds=np.array([[0, 1], [1, 2], [2, 3], [5, 6], [5, 7]], dtype=np.int32),
        names=["N", "CA", "C", "O", "C1", "OW", "HW1", "HW2"],
        resnames=["ALA", "ALA", "ALA", "ALA", "LIG", "SOL", "SOL", "SOL"],
        resids=np.array([1, 1, 1, 1, 2, 3, 3, 3]),
        chains=["A"] * 5 + ["W"] * 3,
        hetatm=np.array([False] * 4 + [True] * 4),
    )
    current = controller.Controller(
        SimpleNamespace(get_main_window=lambda: None),
        values=dict(
            settings.DEFAULTS, representation="ribbon", ligand_style="licorice"
        ),
    )
    frames = formats.ArrayFrames(np.zeros((1, protein.n_atoms, 3), dtype=np.float32))
    current.session = Session(protein, frames, MODE_VIEW_ONLY, path="sample.pdb")
    monkeypatch.setattr(current, "fast_active", lambda: True)
    monkeypatch.setattr(current, "_refresh_selections", lambda: None)

    assert current.select("water").representation == "licorice"
    assert current.select("resname LIG").representation == "licorice"
    # Anything with ribbon atoms keeps following the system representation.
    assert current.select("chain A").representation == "default"
    assert current.select("all").representation == "default"

    current.values["representation"] = "spacefill"
    assert current.select("resname ALA").representation == "spacefill"
