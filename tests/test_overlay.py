"""The simulation time and the colour scale drawn over the 3D view."""

from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")

from large_system_viewer import formats, overlay, render, ribbon_values, settings


@pytest.mark.parametrize(
    ("times", "index", "expected"),
    [
        ([250.0 * k for k in range(201)], 50, "12.50 ns"),  # one unit and width
        ([250.0 * k for k in range(201)], 0, "0.00 ns"),
        ([50.0 * k for k in range(21)], 1, "0.05 ns"),
        ([10.0 * k for k in range(6)], 3, "30 ps"),
        ([0.5 * k for k in range(6)], 3, "1.5 ps"),
        ([0.0005 * k for k in range(6)], 3, "1.5 fs"),
        ([0.2 * k for k in range(10001)], 1, "0.0002 ns"),
        ([0.99999 * k for k in range(101)], 100, "100 ps"),  # DCD rounding
        ([5.0], 0, "5 ps"),
        ([0.0], 0, "0 ps"),
        ([None, 20.0, 30.0], 2, "30 ps"),
    ],
)
def test_time_text(times, index, expected):
    fmt = overlay.TimeFormat(lambda i: times[i], len(times))
    assert fmt.text(times[index]) == expected


def _values(values, **keywords):
    known = [v for v in values if np.isfinite(v)]
    return ribbon_values.RibbonValues(
        np.array(values, float), "RMSF", "Å", min(known), max(known), **keywords
    )


def test_scale_colours_and_neutral_residues():
    nan = float("nan")
    values = _values([0.0, 1.0, 2.0, nan, 5.0], maximum=2.0)
    low, middle, high = ribbon_values.SCALE
    assert values.rgb(np.arange(5)).tolist() == [
        list(low),
        list(middle),
        list(high),
        list(ribbon_values.NO_VALUE),
        list(high),
    ]
    # Cut ends are marked; the others show the value itself.
    assert values.ticks() == ((0.0, "0.00"), (0.5, "1.00"), (1.0, "≥ 2.00"))
    values.set_range(0.5)
    assert values.range == (0.5, 5.0) and values.ticks()[0][1] == "≤ 0.50"


@pytest.mark.parametrize(
    ("values", "keywords", "expected"),
    [
        ([2.0, 2.0], {}, (1.0, 3.0)),
        ([0.0], {}, (-0.5, 0.5)),
        ([1.0, 2.0], {"minimum": 4.0}, (4.0, 6.0)),
        ([1.0, 2.0], {"maximum": 0.5}, (0.0, 0.5)),
    ],
)
def test_the_range_is_never_empty(values, keywords, expected):
    assert _values(values, **keywords).range == expected


def test_ticks_of_large_and_small_ranges():
    texts = [t for _f, t in _values([0.0, 0.002]).ticks()]
    assert texts == ["0.00000", "0.00100", "0.00200"]
    assert [t for _f, t in _values([0.0, 250.0]).ticks()] == ["0", "125", "250"]
    assert _values([0.0, 2e6]).ticks()[2][1] == "2e+06"


def test_labels_contrast_with_the_background():
    black, white = (0.0,) * 3, (1.0,) * 3
    assert overlay.tones("#919191") == overlay.tones("#FFFFFF") == (black, white)
    assert overlay.tones("#101010") == (white, black)


# ----------------------------------------------------------------- in the scene

N_RESIDUES = 8


@pytest.fixture
def scene(tmp_path):
    """(scene, system, frames, options) of an extended chain with full backbones."""
    pytest.importorskip("vtkmodules.vtkRenderingCore")
    from vtkmodules.vtkRenderingCore import vtkRenderer

    lines = []
    for r in range(N_RESIDUES):
        up = 1.0 if r % 2 else -1.0
        for a, (name, x, y) in enumerate(
            (("N", 0, 0), ("CA", 1.2, 0.8), ("C", 2.4, 0), ("O", 2.5, -1.2))
        ):
            lines.append(
                f"ATOM  {4 * r + a + 1:5d}  {name:<3} ALA A{r + 1:4d}    "
                f"{3.6 * r + x:8.3f}{up * y:8.3f}{0:8.3f}  1.00  0.00           "
                f"{name[0]}"
            )
    path = tmp_path / "chain.pdb"
    path.write_text("\n".join(lines) + "\n", encoding="ascii")
    system, frames = formats.open_structure(str(path))
    renderer = vtkRenderer()
    plotter = SimpleNamespace(
        renderer=renderer, add_actor=lambda actor, **_k: renderer.AddViewProp(actor)
    )
    options = dict(settings.DEFAULTS, representation="ribbon")
    options["look"] = settings.appearance(options, {}, "ball_and_stick")
    options["vdw"] = np.full(119, 1.5)
    options["colors"] = np.full((119, 3), 0.5)
    options["host_settings"] = {"background_color": "#FFFFFF"}
    return render.FastScene(plotter), system, frames, options


def _ribbon_colors(scene):
    from vtkmodules.util.numpy_support import vtk_to_numpy

    poly = scene.actors["ribbon"].GetMapper().GetInput()
    points = vtk_to_numpy(poly.GetPoints().GetData())
    return points, vtk_to_numpy(poly.GetPointData().GetScalars())[:, :3]


def test_ribbon_takes_the_value_of_the_nearest_residue(scene):
    scene, system, frames, options = scene
    values = np.full(system.n_atoms, np.nan)
    ca = np.flatnonzero(system.ribbon_guides())
    assert len(ca) == N_RESIDUES
    values[ca] = np.arange(N_RESIDUES)
    values[ca[3]] = np.nan
    options["ribbon_color_mode"] = ribbon_values.MODE
    options["ribbon_values"] = given = ribbon_values.create(system, values, "RMSF")
    positions = frames.read(0)
    scene.build(system, positions, None, options)
    for moved in (positions, positions + np.float32(5.0)):  # also after a new frame
        scene.update(moved)
        points, rgb = _ribbon_colors(scene)
        nearest = render.nearest_guide(points, moved[ca])
        assert len(set(nearest.tolist())) >= N_RESIDUES - 2
        assert (rgb == given.rgb(ca[nearest])).all()
    scale = [name for name in scene.actors if name.startswith("scale_")]
    texts = _texts(scene, scale)
    assert {"RMSF", "0.00", "3.50", "7.00", "no value"} <= texts


def _texts(scene, names):
    actors = [scene.actors[name] for name in names]
    return {a.GetInput() for a in actors if hasattr(a, "GetTextProperty")}


def test_no_scale_without_values(scene):
    scene, system, frames, options = scene
    scene.build(system, frames.read(0), None, options)
    assert list(scene.actors) == ["ribbon"]


def test_time_label_follows_the_frames(scene):
    scene, system, frames, options = scene
    scene.build(system, frames.read(0), None, options)
    scene.set_time("", options)
    assert list(scene.actors) == ["ribbon"]  # nothing is drawn without a time
    scene.set_time("0.25 ns", options)
    labels = [name for name in scene.actors if name.startswith("time_")]
    assert labels and scene.is_attached()
    scene.set_time("0.50 ns", options)
    assert scene.time_text == "0.50 ns"
    assert [n for n in scene.actors if n.startswith("time_")] == labels
    scene.set_time("", options)
    assert scene.time_text == ""
