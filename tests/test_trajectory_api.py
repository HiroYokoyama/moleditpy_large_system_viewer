"""The trajectory API: reader registry, hub, external frames and controller wiring."""

import json
import sys
import types
from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")

from large_system_viewer import api, formats, host, settings
from large_system_viewer import controller as ctl
from large_system_viewer.session import MODE_HYBRID, MODE_VIEW_ONLY, Session

GRO = """water
    3
    1SOL     OW    1   0.000   0.000   0.000
    1SOL    HW1    2   0.096   0.000   0.000
    1SOL    HW2    3  -0.024   0.093   0.000
   1.00000   1.00000   1.00000
"""


class FakeFrames:
    """A reader's frame source: n frames moving along z, frame times 2 ps apart."""

    def __init__(self, n_atoms=3, n_frames=4, box=None, per_frame_box=False):
        self.n_atoms = n_atoms
        self.n_frames = n_frames
        self.default_box = box
        self.per_frame_box = per_frame_box
        self.closed = False

    def read_frame(self, index):
        pos = np.zeros((self.n_atoms, 3), dtype=np.float64)
        pos[:, 2] = index
        box = np.eye(3) * (20 + index) if self.per_frame_box else None
        return pos, box

    def title(self, index):
        return f"t= {2.0 * index:.3f} ps"

    def time(self, index):
        return 2.0 * index

    def close(self):
        self.closed = True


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


@pytest.fixture
def gro(tmp_path):
    path = tmp_path / "conf.gro"
    path.write_text(GRO, encoding="utf-8")
    return str(path)


@pytest.fixture
def traj(tmp_path):
    path = tmp_path / "traj.xtc"
    path.write_bytes(b"not read by the fake reader")
    return str(path)


@pytest.fixture
def mw():
    return SimpleNamespace()


@pytest.fixture
def ctrl(monkeypatch, mw):
    """A controller with every host call replaced; records what happened."""
    log = {"errors": [], "stored": [], "loaded": [], "style": "ball_and_stick"}
    monkeypatch.setattr(host, "current_style", lambda _mw: log["style"])
    monkeypatch.setattr(host, "set_style", lambda _mw, s: log.__setitem__("style", s))
    monkeypatch.setattr(host, "check_unsaved", lambda _mw: True)
    monkeypatch.setattr(host, "is_headless", lambda: True)
    monkeypatch.setattr(host, "clear_document", lambda _mw: None)
    monkeypatch.setattr(host, "load_molecule", lambda _mw, m: log["loaded"].append(m))
    monkeypatch.setattr(host, "finish_file", lambda _mw, p: None)
    monkeypatch.setattr(host, "enter_viewer_mode", lambda _mw, features=False: None)
    monkeypatch.setattr(host, "set_picking_positions", lambda _mw, p: None)
    monkeypatch.setattr(host, "set_interaction_enabled", lambda _mw, e: None)
    monkeypatch.setattr(host, "redraw", lambda _mw: None)
    monkeypatch.setattr(
        host, "store_positions", lambda _mw, m, p: log["stored"].append(p.copy())
    )
    monkeypatch.setattr(settings, "save", lambda values, path=None: None)
    context = SimpleNamespace(
        get_main_window=lambda: mw, show_status_message=lambda *a: None
    )
    c = ctl.Controller(context, values=dict(settings.DEFAULTS, switch_threshold=10))
    monkeypatch.setattr(c, "show_panel", lambda auto=False: None)
    monkeypatch.setattr(c, "_render", lambda *a, **k: None)
    monkeypatch.setattr(c, "_reset_view_later", lambda: None)
    monkeypatch.setattr(c, "_sync_panel", lambda: None)
    monkeypatch.setattr(c, "_error", lambda text: log["errors"].append(text))
    c.hub = api.install(mw, c)
    return c, log


def _needs_qt():
    pytest.importorskip("PySide6")
    pytest.importorskip("rdkit")


# ----------------------------------------------------------------- registry


def test_readers_created_once_and_shared(mw):
    table = api.readers(mw)
    assert table == {} and api.readers(mw) is table
    assert getattr(mw, api.READERS_ATTR) is table


def test_reader_plugin_may_load_first(mw):
    """A reader plugin fills the dict before the viewer exists; install keeps it."""
    opener = lambda p, n: None
    mw.moleditpy_trajectory_readers = {".xtc": opener}
    api.install(mw, SimpleNamespace(mw=mw, session=None))
    assert api.reader_for(mw, "/a/b.XTC") is opener


def test_register_reader_normalises_extension(mw):
    opener = lambda p, n: None
    api.register_reader(mw, "TRR", opener)
    api.register_reader(mw, ".Dcd", opener)
    assert set(api.readers(mw)) == {".trr", ".dcd"}
    assert api.reader_for(mw, "x.trr") is opener
    assert api.reader_for(mw, "x.xtc") is None


def test_reader_for_ignores_bad_entries(mw):
    assert api.reader_for(mw, "a.xtc") is None  # no table at all
    mw.moleditpy_trajectory_readers = {".xtc": "not callable"}
    assert api.reader_for(mw, "a.xtc") is None
    mw.moleditpy_trajectory_readers = ["not", "a", "dict"]
    assert api.reader_for(mw, "a.xtc") is None
    assert api.readers(mw) == {}  # replaced by a real dict


# ---------------------------------------------------------------------- hub


def test_hub_without_session(mw):
    hub = api.install(mw, SimpleNamespace(mw=mw, session=None))
    assert mw.moleditpy_trajectory is hub
    assert hub.api_version == api.API_VERSION == 1
    assert hub.current() is None


def test_conformer_session_is_not_published(mw):
    session = SimpleNamespace(path=None)
    hub = api.install(mw, SimpleNamespace(mw=mw, session=session))
    assert hub.current() is None


def test_describe_reports_paths_frame_and_time(gro, traj):
    system, frames = formats.open_with_trajectory(gro, traj, lambda p, n: FakeFrames())
    s = Session(system, frames, MODE_HYBRID, path=gro, trajectory_path=traj)
    s.index = 2
    info = api.describe(s)
    assert info == {
        "api_version": 1,
        "source": "large_system_viewer",
        "topology": gro,
        "trajectory": traj,
        "n_atoms": 3,
        "n_frames": 4,
        "frame": 2,
        "time_ps": 4.0,
        "mode": "hybrid",
    }
    json.dumps(info)  # must stay JSON-serialisable for the molecule property


def test_describe_without_trajectory_or_time(gro):
    system, frames = formats.open_structure(gro)
    info = api.describe(Session(system, frames, MODE_VIEW_ONLY, path=gro))
    assert info["trajectory"] is None and info["time_ps"] is None
    assert info["mode"] == "view_only"


def test_describe_survives_a_failing_time():
    frames = SimpleNamespace(time=lambda i: 1 / 0)
    s = SimpleNamespace(
        path="a.gro",
        trajectory_path=None,
        frames=frames,
        index=0,
        n_atoms=1,
        n_frames=1,
        mode="hybrid",
    )
    assert api.describe(s)["time_ps"] is None


def test_subscribe_unsubscribe_and_isolation(mw):
    hub = api.install(mw, SimpleNamespace(mw=mw, session=None))
    seen = []

    def bad(_info):
        raise RuntimeError("subscriber bug")

    hub.subscribe(bad)
    hub.subscribe(seen.append)
    hub.subscribe(seen.append)  # no duplicates
    hub.subscribe("not callable")
    hub._publish()
    assert seen == [None]
    hub.unsubscribe(seen.append)
    hub.unsubscribe(seen.append)  # removing twice is harmless
    hub._publish()
    assert seen == [None]


def test_reinstall_keeps_subscribers_and_detaches_old(mw):
    first = api.install(mw, SimpleNamespace(mw=mw, session=None))
    seen = []
    first.subscribe(seen.append)
    second = api.install(mw, SimpleNamespace(mw=mw, session=None))
    assert mw.moleditpy_trajectory is second
    assert first.open("a.gro") is False  # detached
    second._publish()
    assert seen == [None]


def test_hub_open_delegates(mw):
    calls = []
    controller = SimpleNamespace(
        mw=mw,
        session=None,
        open_trajectory=lambda t, tr, frame=0: calls.append((t, tr, frame)) or True,
    )
    hub = api.install(mw, controller)
    assert hub.open("a.gro", "b.xtc", frame=5) is True
    assert calls == [("a.gro", "b.xtc", 5)]


def test_trajectory_extensions(mw):
    hub = api.install(mw, SimpleNamespace(mw=mw, session=None))
    api.register_reader(mw, ".xtc", lambda p, n: None)
    api.register_reader(mw, ".dcd", lambda p, n: None)
    assert hub.trajectory_extensions() == [".dcd", ".xtc"]


def test_stamp_molecule():
    props = {}
    mol = SimpleNamespace(SetProp=lambda k, v: props.__setitem__(k, v))
    api.stamp_molecule(mol, {"frame": 1})
    assert json.loads(props[api.MOL_PROP]) == {"frame": 1}
    api.stamp_molecule(None, {"frame": 1})  # no molecule: nothing to do
    api.stamp_molecule(SimpleNamespace(SetProp=lambda k, v: 1 / 0), {})  # no raise


# ------------------------------------------------------------ ExternalFrames


def test_external_frames_converts_and_falls_back_to_topology_box(gro, traj):
    _system, frames = formats.open_with_trajectory(gro, traj, lambda p, n: FakeFrames())
    assert frames.n_frames == 4 and frames.n_atoms == 3
    positions, box = frames.read_frame(3)
    assert positions.dtype == np.float32 and positions.flags["C_CONTIGUOUS"]
    assert positions[0, 2] == 3
    np.testing.assert_allclose(box, np.eye(3) * 10.0)  # 1 nm box from the GRO
    assert frames.title(1) == "t= 2.000 ps" and frames.time(1) == 2.0


def test_external_frames_prefers_the_readers_box(gro, traj):
    own = np.eye(3) * 30
    _s, frames = formats.open_with_trajectory(
        gro, traj, lambda p, n: FakeFrames(box=own, per_frame_box=True)
    )
    np.testing.assert_allclose(frames.default_box, own)
    np.testing.assert_allclose(frames.read_frame(2)[1], np.eye(3) * 22)


def test_external_frames_rejects_atom_count_mismatch(gro, traj):
    made = []

    def opener(path, n_atoms):
        made.append(FakeFrames(n_atoms=n_atoms + 1))
        return made[-1]

    with pytest.raises(formats.FormatError, match="4 atoms, the structure 3"):
        formats.open_with_trajectory(gro, traj, opener)
    assert made[0].closed  # the reader's file is not left open


def test_external_frames_rejects_empty_and_bad_shapes(gro, traj):
    with pytest.raises(formats.FormatError, match="no frames"):
        formats.open_with_trajectory(gro, traj, lambda p, n: FakeFrames(n_frames=0))

    class Wrong(FakeFrames):
        def read_frame(self, index):
            return np.zeros((2, 3)), None

    _s, frames = formats.open_with_trajectory(gro, traj, lambda p, n: Wrong())
    with pytest.raises(formats.FormatError, match="shape"):
        frames.read_frame(0)


def test_external_frames_minimal_reader(gro, traj):
    """Only n_frames, n_atoms and read_frame are required."""

    class Minimal:
        n_frames = 2
        n_atoms = 3

        def read_frame(self, index):
            return np.zeros((3, 3)), None

    _s, frames = formats.open_with_trajectory(gro, traj, lambda p, n: Minimal())
    assert frames.title(0) == "" and frames.time(0) is None
    frames.close()


def test_reader_receives_path_and_atom_count(gro, traj):
    seen = []
    formats.open_with_trajectory(
        gro, traj, lambda p, n: seen.append((p, n)) or FakeFrames()
    )
    assert seen == [(traj, 3)]


# --------------------------------------------------------------- controller


def test_open_trajectory_without_reader(ctrl, gro, traj):
    c, log = ctrl
    assert c.open_trajectory(gro, traj) is False
    assert "No reader" in log["errors"][0]
    assert c.session is None


def test_open_trajectory_missing_files(ctrl, gro, traj, mw, tmp_path):
    c, log = ctrl
    api.register_reader(mw, ".xtc", lambda p, n: FakeFrames())
    assert c.open_trajectory(str(tmp_path / "none.gro"), traj) is False
    assert c.open_trajectory(gro, str(tmp_path / "none.xtc")) is False
    assert len(log["errors"]) == 2 and c.session is None


def test_open_trajectory_reader_error_is_shown(ctrl, gro, traj, mw):
    _needs_qt()
    c, log = ctrl

    def broken(path, n):
        raise ValueError("corrupt header")

    api.register_reader(mw, ".xtc", broken)
    assert c.open_trajectory(gro, traj) is False
    assert "corrupt header" in log["errors"][0] and c.session is None


def test_open_trajectory_hybrid_publishes(ctrl, gro, traj, mw):
    _needs_qt()
    c, log = ctrl
    api.register_reader(mw, ".xtc", lambda p, n: FakeFrames())
    seen = []
    mw.moleditpy_trajectory.subscribe(seen.append)

    assert mw.moleditpy_trajectory.open(gro, traj, frame=2) is True
    s = c.session
    assert s.mode == MODE_HYBRID and s.trajectory_path == traj and s.index == 2
    assert s.title == "conf.gro + traj.xtc"
    assert log["stored"][-1][0, 2] == pytest.approx(2.0)  # frame 2 committed
    assert [i["frame"] for i in seen] == [0, 2]
    assert seen[-1]["trajectory"] == traj and seen[-1]["time_ps"] == 4.0
    stamped = json.loads(log["loaded"][0].GetProp(api.MOL_PROP))
    assert stamped["topology"] == gro and stamped["frame"] == 2
    assert mw.moleditpy_trajectory.current() == seen[-1]


def test_step_publishes_each_committed_frame(ctrl, gro, traj, mw):
    _needs_qt()
    c, _log = ctrl
    api.register_reader(mw, ".xtc", lambda p, n: FakeFrames())
    seen = []
    mw.moleditpy_trajectory.subscribe(seen.append)
    c.open_trajectory(gro, traj)
    c.step(1)
    c.step(1)
    assert [i["frame"] for i in seen] == [0, 1, 2]


def test_uncommitted_frames_are_not_published(ctrl, gro, traj, mw, monkeypatch):
    """Playback ticks in the Fast style update the scene only; no notice, no commit."""
    _needs_qt()
    c, log = ctrl
    api.register_reader(mw, ".xtc", lambda p, n: FakeFrames())
    c.open_trajectory(gro, traj)
    seen = []
    mw.moleditpy_trajectory.subscribe(seen.append)
    stored = len(log["stored"])
    monkeypatch.setattr(c, "fast_active", lambda: True)
    c.scene = SimpleNamespace(is_attached=lambda: True, update=lambda *a: None)
    monkeypatch.setattr(
        host, "plotter", lambda _mw: SimpleNamespace(render=lambda: None)
    )
    c.show_frame(3, commit=False)
    assert seen == [] and len(log["stored"]) == stored
    assert mw.moleditpy_trajectory.current()["frame"] == 3  # current() is live
    c.pause()  # not playing: nothing to settle
    assert seen == []
    c._playing = True
    c.pause()  # pausing playback commits and publishes once
    assert [i["frame"] for i in seen] == [3]


def test_conformer_sessions_publish_nothing(ctrl, monkeypatch):
    pytest.importorskip("rdkit")
    from rdkit import Chem
    from rdkit.Chem import AllChem

    c, _log = ctrl
    mol = Chem.AddHs(Chem.MolFromSmiles("O"))
    AllChem.EmbedMultipleConfs(mol, 2, randomSeed=1)
    seen = []
    c.hub.subscribe(seen.append)
    c._adopt_molecule(mol)
    c.show_frame(1, commit=True)
    assert seen == [] and c.hub.current() is None
    assert not mol.HasProp(api.MOL_PROP)


def test_replacing_a_session_does_not_publish_none(ctrl, gro, traj, mw):
    _needs_qt()
    c, _log = ctrl
    api.register_reader(mw, ".xtc", lambda p, n: FakeFrames())
    c.open_trajectory(gro, traj)
    seen = []
    c.hub.subscribe(seen.append)
    c.open_trajectory(gro, traj, frame=1)
    assert None not in seen and seen[-1]["frame"] == 1


def test_open_file_still_reports_handled_on_read_error(ctrl, tmp_path, monkeypatch):
    _needs_qt()
    c, log = ctrl
    bad = tmp_path / "bad.gro"
    bad.write_text("title\n    5\n", encoding="utf-8")
    monkeypatch.setattr(host, "native_open", lambda _mw, p: False)
    monkeypatch.setattr(host, "native_open_supported", lambda p: False)
    assert c.open_file(str(bad)) is True  # the Import menu must not fall back
    assert log["errors"]


def test_detached_hub_reports_nothing(mw):
    hub = api.install(mw, SimpleNamespace(mw=mw, session=None))
    hub._detach()
    assert hub.current() is None and hub.trajectory_extensions() == []


def test_normalize_extension():
    assert api.normalize_extension(" XTC ") == ".xtc"
    assert api.normalize_extension(".Trr") == ".trr"


def test_view_only_session_publishes_commits(ctrl, gro, traj, mw):
    _needs_qt()
    c, _log = ctrl
    c.values["host_link_limit"] = 1
    c.values["switch_threshold"] = 1
    c.values["large_action"] = "switch"
    api.register_reader(mw, ".xtc", lambda p, n: FakeFrames())
    seen = []
    mw.moleditpy_trajectory.subscribe(seen.append)
    assert c.open_trajectory(gro, traj) is True
    assert c.session.mode == MODE_VIEW_ONLY and c.session.mol is None
    c.show_frame(1, commit=True)
    assert [i["frame"] for i in seen] == [0, 1]
    assert seen[-1]["mode"] == "view_only"


def test_document_reset_publishes_none(ctrl, gro, traj, mw):
    _needs_qt()
    c, _log = ctrl
    api.register_reader(mw, ".xtc", lambda p, n: FakeFrames())
    c.open_trajectory(gro, traj)
    seen = []
    mw.moleditpy_trajectory.subscribe(seen.append)
    c.document_reset()
    assert seen == [None] and mw.moleditpy_trajectory.current() is None


def test_state_records_trajectory(ctrl, gro, traj, mw):
    _needs_qt()
    c, _log = ctrl
    api.register_reader(mw, ".xtc", lambda p, n: FakeFrames())
    c.open_trajectory(gro, traj, frame=1)
    assert c.state() == {
        "path": gro,
        "frame": 1,
        "representation": "ball_and_stick",
        "trajectory": traj,
    }


def test_restore_reattaches_trajectory(ctrl, gro, traj, mw, monkeypatch):
    pytest.importorskip("rdkit")
    from large_system_viewer.system import to_rdkit

    c, _log = ctrl
    monkeypatch.setattr(c, "_later", lambda fn, delay_ms=0: None)
    api.register_reader(mw, ".xtc", lambda p, n: FakeFrames())
    system, frames = formats.open_with_trajectory(gro, traj, lambda p, n: FakeFrames())
    mol = to_rdkit(system, frames.read(3))
    c.restore({"path": gro, "trajectory": traj, "frame": 3})
    c.on_new_molecule(mol)
    s = c.session
    assert s is not None and s.trajectory_path == traj
    assert (s.index, s.n_frames, s.detached) == (3, 4, False)


def test_restore_without_reader_or_file_is_skipped(ctrl, gro, traj, mw, tmp_path):
    pytest.importorskip("rdkit")
    from large_system_viewer.system import to_rdkit

    c, _log = ctrl
    system, frames = formats.open_structure(gro)
    mol = to_rdkit(system, frames.read(0))
    assert c._apply_restore({"path": gro, "trajectory": traj}, mol) is False
    api.register_reader(mw, ".xtc", lambda p, n: FakeFrames())
    missing = str(tmp_path / "gone.xtc")
    assert c._apply_restore({"path": gro, "trajectory": missing}, mol) is False
    assert c.session is None


def test_restore_ignores_non_string_trajectory(ctrl, gro):
    pytest.importorskip("rdkit")
    from large_system_viewer.system import to_rdkit

    c, _log = ctrl
    system, frames = formats.open_structure(gro)
    mol = to_rdkit(system, frames.read(0))
    assert c._apply_restore({"path": gro, "trajectory": 5}, mol) is True
    assert c.session.trajectory_path is None


def test_shutdown_detaches_hub(ctrl, mw, monkeypatch):
    c, _log = ctrl
    monkeypatch.setattr(host, "uninstall_molecule_hook", lambda _mw: None)
    monkeypatch.setattr(host, "uninstall_export_guard", lambda _mw: None)
    hub = mw.moleditpy_trajectory
    c.shutdown()
    assert hub.open("a.gro") is False and hub.current() is None


def test_initialize_installs_the_api(monkeypatch):
    """initialize() puts the hub and the reader table on the main window."""
    import large_system_viewer as lsv

    mw = SimpleNamespace()
    monkeypatch.setattr(host, "install_molecule_hook", lambda _mw, cb: None)
    monkeypatch.setattr(host, "install_export_guard", lambda _mw, cb: None)
    context = SimpleNamespace(
        get_main_window=lambda: mw,
        register_3d_style=lambda *a: None,
        register_file_opener=lambda *a, **k: None,
        register_drop_handler=lambda *a, **k: None,
        add_menu_action=lambda *a, **k: None,
        register_save_handler=lambda cb: None,
        register_load_handler=lambda cb: None,
        register_document_reset_handler=lambda cb: None,
    )
    api.register_reader(mw, ".xtc", lambda p, n: None)  # a reader plugin loaded first
    lsv.initialize(context)
    hub = mw.moleditpy_trajectory
    assert isinstance(hub, api.TrajectoryHub)
    assert hub.trajectory_extensions() == [".xtc"]
    seen = []
    hub.subscribe(seen.append)
    lsv.initialize(context)  # plugin reload: the new hub keeps the subscriber
    assert mw.moleditpy_trajectory is not hub
    mw.moleditpy_trajectory._publish()
    assert seen == [None]
