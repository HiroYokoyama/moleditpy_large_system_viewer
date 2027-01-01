"""Settings panel, toolbar, wheel guard, reset buttons and ribbon colours."""

from types import SimpleNamespace

import pytest

pytest.importorskip("PySide6.QtWidgets")
np = pytest.importorskip("numpy")

from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtGui import QColor, QPalette, QWheelEvent
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDoubleSpinBox,
    QMainWindow,
    QSlider,
    QSpinBox,
)

from large_system_viewer import panel, render, settings


def _wheel(widget, up=True):
    event = QWheelEvent(
        QPointF(5, 5),
        QPointF(widget.mapToGlobal(QPoint(5, 5))),
        QPoint(0, 0),
        QPoint(0, 120 if up else -120),
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
        Qt.ScrollPhase.NoScrollPhase,
        False,
    )
    QApplication.sendEvent(widget, event)
    return event


class FakeController:
    def __init__(self, mw):
        self.values = dict(settings.DEFAULTS)
        self._mw = mw
        self.session = None
        self.playing = False
        self.fallback_reason = ""
        self.panel = None
        self.panel_container = None
        self.toolbar = None
        self.fast = False
        self.calls = []

    @property
    def mw(self):
        return self._mw

    def fast_active(self):
        return self.fast

    def frame_time(self):
        return None

    def set_value(self, key, value):
        self.values[key] = settings.coerce(key, value)
        self.calls.append((key, self.values[key]))

    def reset_keys(self, keys):
        for key in keys:
            self.values[key] = settings.DEFAULTS[key]
        self.calls.append(("reset", tuple(keys)))

    def reset_settings(self):
        self.reset_keys(tuple(settings.DEFAULTS))

    def toggle_play(self):
        pass

    def step(self, delta):
        pass

    def pause(self, commit=True):
        pass

    def show_frame(self, index, commit):
        pass

    def show_panel(self):
        panel.show_panel(self)

    def _sync_panel(self):
        pass


@pytest.fixture
def controller(qapp):
    mw = QMainWindow()
    c = FakeController(mw)
    yield c
    panel.close_panel(c)
    mw.deleteLater()


def test_value_fields_ignore_wheel_without_focus(controller):
    panel.show_panel(controller)
    p = controller.panel
    fields = (
        p.findChildren(QSpinBox)
        + p.findChildren(QDoubleSpinBox)
        + p.findChildren(QComboBox)
    )
    assert len(fields) > 15
    for field in fields:
        assert field.focusPolicy() == Qt.FocusPolicy.StrongFocus
    spin = next(w for w in p.findChildren(QDoubleSpinBox) if w.isEnabled() or True)
    before = spin.value()
    event = _wheel(spin)
    assert spin.value() == before
    assert not event.isAccepted()  # passed on to the scroll area
    combo = p.findChildren(QComboBox)[0]
    index = combo.currentIndex()
    _wheel(combo, up=False)
    assert combo.currentIndex() == index


def test_settings_are_tabs_in_a_window_or_dock(controller):
    window = panel.show_panel(controller)
    assert window.mode == "window" and window.isWindow()
    tabs = controller.panel.tabs
    assert [tabs.tabText(i) for i in range(tabs.count())] == [
        "Structure",
        "Selections",
        "Appearance",
        "Ribbon",
        "Box",
        "Behaviour",
    ]
    controller.values["panel_mode"] = "dock"
    dock = panel.show_panel(controller)
    assert dock.mode == "dock" and not dock.isWindow()
    assert controller.panel_container is dock
    assert dock.widget() is controller.panel


def test_settings_widgets_write_values(controller):
    panel.show_panel(controller)
    p = controller.panel
    mode_combo = p._bound["ribbon_color_mode"][0]
    mode_combo.setCurrentIndex(mode_combo.findData("chain"))
    assert controller.values["ribbon_color_mode"] == "chain"
    assert not p._bound["ribbon_helix_color"][0].isEnabled()
    p._bound["auto_open_panel"][0].setChecked(False)
    assert controller.values["auto_open_panel"] is False


def test_group_keys_cover_every_setting():
    covered = [k for keys in panel.GROUP_KEYS.values() for k in keys]
    assert len(covered) == len(set(covered))
    assert set(covered) == set(settings.DEFAULTS)


def test_reset_button_restores_its_tab(controller):
    panel.show_panel(controller)
    controller.values.update(show_box=False, fps=33)
    controller.panel._reset_group("box")
    assert controller.values["show_box"] is True
    assert controller.values["fps"] == 33


def test_toolbar_follows_session_and_setting(controller):
    controller.fast = True
    panel.sync_toolbar(controller)
    assert controller.toolbar is None  # Fast style alone, nothing open (after New)
    title = "step 1  E = -76.4 Eh " + "x" * 200
    controller.session = SimpleNamespace(
        n_frames=3, index=0, can_play=True, mode="hybrid", frame_title=lambda: title
    )
    panel.sync_toolbar(controller)
    bar = controller.toolbar
    assert bar is not None and not bar.isHidden()
    assert bar.title_label.toolTip() == title
    shown = bar.title_label.text()
    assert shown.startswith("step 1") and len(shown) < len(title)  # elided
    assert controller.mw.toolBarArea(bar) == Qt.ToolBarArea.BottomToolBarArea
    assert bar.findChild(QSlider).focusPolicy() == Qt.FocusPolicy.StrongFocus
    assert bar.gif_button.text() == "Save GIF..." and bar.gif_button.isEnabled()
    controller.session.can_play = False
    panel.sync_toolbar(controller)
    assert not bar.gif_button.isEnabled()
    controller.session.can_play = True
    controller.values["show_toolbar"] = False
    panel.sync_toolbar(controller)
    assert bar.isHidden()
    controller.values["show_toolbar"] = True
    controller.session = None  # File > New
    panel.sync_toolbar(controller)
    assert bar.isHidden()


def test_playback_icons_follow_palette_and_play_state(controller, qapp):
    controller.session = SimpleNamespace(
        title="Test trajectory",
        n_atoms=3,
        n_frames=3,
        index=0,
        can_play=True,
        mode="hybrid",
        detached=False,
        box=lambda: None,
        frame_title=lambda: "",
    )
    original_palette = qapp.palette()
    light = QPalette(original_palette)
    light.setColor(QPalette.ColorRole.Button, QColor("white"))
    light.setColor(QPalette.ColorRole.ButtonText, QColor("black"))
    dark = QPalette(light)
    dark.setColor(QPalette.ColorRole.Button, QColor("#242424"))
    dark.setColor(QPalette.ColorRole.ButtonText, QColor("white"))
    dark.setColor(QPalette.ColorRole.Window, QColor("#1e1e1e"))

    def icon_image(view, button):
        size = view.iconSize() if view is controller.toolbar else button.iconSize()
        return button.icon().pixmap(size).toImage()

    def opaque_colors(image):
        return {
            image.pixelColor(x, y).name()
            for x in range(image.width())
            for y in range(image.height())
            if image.pixelColor(x, y).alpha() == 255
        }

    try:
        qapp.setPalette(light)
        panel.sync_toolbar(controller)
        panel.show_panel(controller)
        views = (controller.toolbar, controller.panel)
        light_play = [icon_image(view, view.buttons["play"]) for view in views]

        qapp.setPalette(dark)
        qapp.processEvents()
        dark_play = [icon_image(view, view.buttons["play"]) for view in views]
        assert [image.size() for image in dark_play] == [
            image.size() for image in light_play
        ]
        for view in views:
            for button in view.buttons.values():
                assert opaque_colors(icon_image(view, button)) == {"#dddddd"}

        controller.playing = True
        for view, play_image in zip(views, dark_play):
            view.sync()
            pause_image = icon_image(view, view.buttons["play"])
            assert opaque_colors(pause_image) == {"#dddddd"}
            assert pause_image != play_image

        qapp.setPalette(light)
        qapp.processEvents()
        controller.playing = False
        for view, play_image in zip(views, light_play):
            view.sync()
            assert icon_image(view, view.buttons["play"]) == play_image
    finally:
        qapp.setPalette(original_palette)


def test_reset_keys_restores_only_the_group(monkeypatch):
    from large_system_viewer import controller as ctl

    monkeypatch.setattr(settings, "save", lambda values, path=None: None)
    context = SimpleNamespace(
        get_main_window=lambda: object(), show_status_message=lambda *a: None
    )
    c = ctl.Controller(context, values=dict(settings.DEFAULTS))
    refreshed = []
    monkeypatch.setattr(c, "refresh", lambda: refreshed.append(1))
    monkeypatch.setattr(c, "_sync_panel", lambda: None)
    c.values.update(fps=30, show_box=False, box_line_width=5.0)
    c.reset_keys(panel.GROUP_KEYS["box"])
    assert c.values["show_box"] is True and c.values["box_line_width"] == 2.0
    assert c.values["fps"] == 30
    assert refreshed == [1]
    c.reset_settings()
    assert c.values == settings.DEFAULTS


def test_auto_open_follows_the_setting(monkeypatch):
    from large_system_viewer import controller as ctl

    shown = []
    monkeypatch.setattr(panel, "show_panel", lambda c: shown.append(c))
    monkeypatch.setattr(panel, "panel_visible", lambda c: False)
    context = SimpleNamespace(
        get_main_window=lambda: object(), show_status_message=lambda *a: None
    )
    c = ctl.Controller(context, values=dict(settings.DEFAULTS))
    monkeypatch.setattr(c, "_sync_panel", lambda: None)
    c.show_panel(auto=True)
    assert len(shown) == 1
    c.values["auto_open_panel"] = False
    c.show_panel(auto=True)
    assert len(shown) == 1
    c.show_panel()  # from the menu or the toolbar
    assert len(shown) == 2


def test_new_settings_are_validated():
    assert settings.coerce("ribbon_color_mode", "rainbow") == "rainbow"
    assert settings.coerce("ribbon_color_mode", "plaid") == "secondary"
    assert settings.coerce("ligand_style", "wireframe") == "ball_and_stick"
    assert settings.coerce("toolbar_area", "top") == "top"
    assert settings.coerce("ribbon_opacity", 3.0) == 1.0
    assert settings.coerce("panel_mode", "dock") == "dock"
    assert settings.coerce("panel_mode", "floating") == "window"
    assert settings.coerce("ribbon_coil_color", "red") == "#DDDDDD"


def test_ribbon_rgb_modes():
    options = dict(
        settings.DEFAULTS,
        ribbon_helix_color="#00FF00",
        ribbon_sheet_color="#0000FF",
        ribbon_coil_color="#101010",
        ribbon_uniform_color="#FF0000",
    )
    vtk_rgb = np.array([[255, 0, 128], [255, 200, 0], [221, 221, 221]], np.uint8)
    colors = render.ribbon_color_options(options)
    assert render.ribbon_rgb(vtk_rgb, colors, 0).tolist() == [
        [0, 255, 0],
        [0, 0, 255],
        [16, 16, 16],
    ]
    colors = render.ribbon_color_options(dict(options, ribbon_color_mode="uniform"))
    assert render.ribbon_rgb(vtk_rgb, colors, 3).tolist() == [[255, 0, 0]] * 3
    colors = render.ribbon_color_options(dict(options, ribbon_color_mode="chain"))
    first = render.ribbon_rgb(vtk_rgb, colors, 0)
    second = render.ribbon_rgb(vtk_rgb, colors, 1)
    assert (first == first[0]).all() and (second == second[0]).all()
    assert first[0].tolist() != second[0].tolist()


def test_rainbow_runs_blue_to_red_along_the_chain():
    assert render.rainbow([0.0, 0.5, 1.0]).tolist() == [
        [0, 0, 255],
        [0, 255, 0],
        [255, 0, 0],
    ]
    guides = np.array([[0.0, 0, 0], [5.0, 0, 0], [10.0, 0, 0]])
    points = np.array([[0.4, 1, 0], [5.2, -1, 0], [9.0, 0, 1]])
    assert render.nearest_fraction(points, guides, chunk=2).tolist() == [0.0, 0.5, 1.0]
    colors = render.ribbon_color_options(
        dict(settings.DEFAULTS, ribbon_color_mode="rainbow")
    )
    vtk_rgb = np.zeros((3, 3), np.uint8)
    out = render.ribbon_rgb(vtk_rgb, colors, 0, np.array([0.0, 0.5, 1.0]))
    assert out.tolist() == [[0, 0, 255], [0, 255, 0], [255, 0, 0]]


def test_settings_window_opens_beside_the_view(controller):
    mw = controller.mw
    area = mw.screen().availableGeometry()
    mw.setGeometry(area.adjusted(10, 10, -10, -10))
    mw.show()
    window = panel.show_panel(controller)
    x, _y = panel.window_position(mw, window)
    # Right of the centre, where a centred window would not be.
    assert x + window.width() // 2 > mw.frameGeometry().center().x()


def _open(controller):
    controller.session = SimpleNamespace(
        n_frames=3, index=0, can_play=True, mode="hybrid", frame_title=str
    )


def test_toolbar_moves_to_the_top(controller):
    _open(controller)
    panel.sync_toolbar(controller)
    controller.values["toolbar_area"] = "top"
    panel.sync_toolbar(controller)
    assert (
        controller.mw.toolBarArea(controller.toolbar) == Qt.ToolBarArea.TopToolBarArea
    )


def _player(values):
    from large_system_viewer import controller as ctl

    context = SimpleNamespace(
        get_main_window=lambda: object(), show_status_message=lambda *a: None
    )
    return ctl.Controller(context, values=dict(settings.DEFAULTS, **values))


def test_bounce_plays_back_and_forth():
    c = _player({"bounce": True, "loop": True})
    index, seen = 0, [0]
    for _ in range(8):
        index = c._next_index(index, 4)
        seen.append(index)
    assert seen == [0, 1, 2, 3, 2, 1, 0, 1, 2]
    c = _player({"bounce": True, "loop": False})
    index, seen = 0, [0]
    while index is not None and len(seen) < 20:
        index = c._next_index(index, 3)
        seen.append(index)
    assert seen == [0, 1, 2, 1, 0, None]


def test_plain_loop_and_stop():
    assert _player({"loop": True})._next_index(3, 4) == 0
    assert _player({"loop": False})._next_index(3, 4) is None
    assert _player({"stride": 2})._next_index(1, 10) == 3


def test_toolbar_settings_button_opens_even_without_auto_open(controller):
    from PySide6.QtWidgets import QToolButton

    opened = []
    controller.show_panel = lambda auto=False: opened.append(auto)
    _open(controller)
    controller.values["auto_open_panel"] = False
    panel.sync_toolbar(controller)
    buttons = {b.text(): b for b in controller.toolbar.findChildren(QToolButton)}
    assert "Previous Style" not in buttons and "Fast Style" not in buttons
    buttons["Settings..."].click()
    assert opened == [False]


def test_reload_leaves_one_toolbar(controller):
    from PySide6.QtWidgets import QToolBar

    _open(controller)
    panel.sync_toolbar(controller)
    # A second load of the plugin (Plugin Installer) with its own controller.
    second = FakeController(controller.mw)
    _open(second)
    panel.sync_toolbar(second)
    QApplication.processEvents()
    from PySide6.QtCore import QCoreApplication, QEvent

    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    bars = controller.mw.findChildren(QToolBar, panel.TOOLBAR_OBJECT_NAME)
    assert bars == [second.toolbar]


def test_initialize_shuts_down_the_earlier_load(monkeypatch):
    import large_system_viewer as plugin
    from large_system_viewer import host

    class Context:
        def __init__(self, mw):
            self.mw = mw

        def get_main_window(self):
            return self.mw

        def __getattr__(self, name):  # register_* / add_menu_action
            return lambda *a, **k: None

    stopped = []
    mw = SimpleNamespace()
    earlier = SimpleNamespace(shutdown=lambda: stopped.append(True))
    setattr(mw, plugin._ACTIVE_ATTR, earlier)
    monkeypatch.setattr(host, "install_molecule_hook", lambda *a: None)
    monkeypatch.setattr(host, "install_export_guard", lambda *a: None)
    plugin.initialize(Context(mw))
    assert stopped == [True]
    assert getattr(mw, plugin._ACTIVE_ATTR) is plugin._controller


def test_save_gif_asks_then_exports(controller, monkeypatch, tmp_path):
    controller.session = SimpleNamespace(
        n_frames=4,
        index=1,
        can_play=True,
        mode="hybrid",
        path=str(tmp_path / "t.xyz"),
        frame_title=str,
    )
    exported, statuses = [], []
    controller.export_gif = lambda *a: exported.append(a) or True
    controller.status = lambda msg, timeout=0: statuses.append(msg)
    monkeypatch.setattr(panel, "ask_gif_settings", lambda p, c: (15, 2, False, True))
    asked = {}

    def get_save(parent, title, default, flt):
        asked["default"] = default
        return str(tmp_path / "out"), ""

    monkeypatch.setattr(panel.QFileDialog, "getSaveFileName", get_save)
    panel.save_gif(controller)
    assert asked["default"].endswith("t_anim.gif")
    path, fps, step, transparent, hq, _report = exported[0]
    assert path.endswith("out.gif") and (fps, step, transparent, hq) == (
        15,
        2,
        False,
        True,
    )
    assert statuses and "out.gif" in statuses[0]


def test_save_gif_cancelled_settings_export_nothing(controller, monkeypatch):
    controller.session = SimpleNamespace(
        n_frames=4, index=1, can_play=True, mode="hybrid", path=None, frame_title=str
    )
    controller.export_gif = lambda *a: pytest.fail("exported")
    monkeypatch.setattr(panel, "ask_gif_settings", lambda p, c: None)
    panel.save_gif(controller)


def test_gif_settings_dialog_defaults(controller, monkeypatch):
    controller.values["fps"] = 24
    controller.values["stride"] = 5
    controller.session = SimpleNamespace(
        n_frames=12, index=0, can_play=True, mode="hybrid", path=None, frame_title=str
    )
    seen = {}

    def fake_exec(dialog):
        labels = [w.text() for w in dialog.findChildren(panel.QLabel)]
        seen["count"] = [t for t in labels if " of " in t]
        return panel.QDialog.DialogCode.Accepted

    monkeypatch.setattr(panel.QDialog, "exec", fake_exec)
    assert panel.ask_gif_settings(controller.mw, controller) == (24, 5, True, True)
    assert seen["count"] == ["3 of 12"]


def test_values_of_another_plugin_appear_in_the_colour_list(controller):
    from large_system_viewer import ribbon_values

    ranges = []
    controller.set_ribbon_range = lambda *a: ranges.append(a)
    panel.show_panel(controller)
    p = controller.panel
    combo = p._bound["ribbon_color_mode"][0]
    n = combo.count()
    assert p.values_group.isHidden()
    controller.ribbon_values = values = ribbon_values.RibbonValues(
        np.array([1.0, 3.0]), "RMSF", "Å", 1.0, 3.0
    )
    p.sync()
    assert combo.count() == n + 1 and combo.currentText() == "RMSF"
    assert not p.values_group.isHidden() and p.values_group.title() == "RMSF (Å)"
    assert not p._bound["ribbon_helix_color"][0].isEnabled()
    assert (p.values_min.value(), p.values_max.value()) == (1.0, 3.0)
    assert not p.values_max.isEnabled() and not ranges
    p.values_auto.setChecked(False)
    assert ranges == [(1.0, 3.0)]
    values.set_range(1.0, 2.0)
    p.sync()
    assert p.values_max.isEnabled() and not p.values_auto.isChecked()
    p.values_auto.setChecked(True)
    assert ranges[-1] == ()
    values.shown = False  # another "Colour by" was chosen
    p.sync()
    assert combo.currentData() == "secondary" and not p.values_group.isEnabled()
    controller.ribbon_values = None
    p.sync()
    assert combo.count() == n and p.values_group.isHidden()
