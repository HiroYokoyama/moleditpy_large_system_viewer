"""Settings (a separate window or the right-hand panel), the toolbar and the switch question."""

import logging
import os

from PySide6.QtCore import QEvent, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDockWidget,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressDialog,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QStyle,
    QTabWidget,
    QToolBar,
    QToolButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from . import ribbon_values, settings
from .session import MODE_CONFORMERS, MODE_VIEW_ONLY
from .wheel_guard import install_wheel_guard

logger = logging.getLogger(__name__)

DOCK_OBJECT_NAME = "LargeSystemViewerDock"
WINDOW_OBJECT_NAME = "LargeSystemViewerSettings"
TOOLBAR_OBJECT_NAME = "LargeSystemViewerToolBar"
TITLE = "Large System Viewer"
TOOLBAR_TITLE_WIDTH = (
    320  # px; longer frame titles are elided, full text in the tooltip
)

# Settings MoleditPy supplies while "Use MoleditPy appearance" is on.
_INHERITED = (
    "ball_atom_scale",
    "ball_bond_radius",
    "spacefill_scale",
    "licorice_radius",
    "bond_color_by_atom",
    "bond_color",
    "specular",
    "specular_power",
)

# Keys restored by each Reset button (one per tab).
GROUP_KEYS = {
    "structure": (
        "representation",
        "fps",
        "stride",
        "loop",
        "bounce",
        "dynamic_bonds",
        "dynamic_bonds_limit",
        "show_time",
    ),
    "appearance": (
        "inherit_host_appearance",
        *_INHERITED,
        "show_hydrogens",
        "show_water",
        "atom_opacity",
        "ligand_style",
    ),
    "ribbon": (
        "ribbon_color_mode",
        "ribbon_helix_color",
        "ribbon_sheet_color",
        "ribbon_coil_color",
        "ribbon_uniform_color",
        "ribbon_opacity",
        "ribbon_helix_width",
        "ribbon_coil_width",
        "ribbon_subdivide",
    ),
    "box": (
        "show_box",
        "box_color",
        "box_line_width",
        "whole_molecules",
        "compact_cell",
    ),
    "behaviour": (
        "large_action",
        "switch_threshold",
        "restore_style",
        "host_link_limit",
        "panel_mode",
        "auto_open_panel",
        "show_toolbar",
        "toolbar_area",
    ),
}

_PLAYBACK_BUTTONS = (
    ("first", QStyle.StandardPixmap.SP_MediaSkipBackward, "First frame"),
    ("prev", QStyle.StandardPixmap.SP_MediaSeekBackward, "Previous frame"),
    ("play", QStyle.StandardPixmap.SP_MediaPlay, "Play / Pause"),
    ("next", QStyle.StandardPixmap.SP_MediaSeekForward, "Next frame"),
    ("last", QStyle.StandardPixmap.SP_MediaSkipForward, "Last frame"),
)


def ask_switch(parent, n_atoms, threshold):
    """(switch, remember) for a structure above the threshold. Yes is the default."""
    box = QMessageBox(parent)
    box.setIcon(QMessageBox.Icon.Question)
    box.setWindowTitle(TITLE)
    box.setText(
        f"This structure has {n_atoms:,} atoms (more than {threshold:,}).\n\n"
        "Switch to the Large System (Fast) style?"
    )
    box.setInformativeText(
        "The Fast style draws large systems and trajectories quickly. "
        "No keeps the current style."
    )
    box.setStandardButtons(
        QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
    )
    box.setDefaultButton(QMessageBox.StandardButton.Yes)
    remember = QCheckBox("Do not ask again")
    box.setCheckBox(remember)
    answer = box.exec() == QMessageBox.StandardButton.Yes
    return answer, remember.isChecked()


def _alive(widget):
    if widget is None:
        return False
    try:
        widget.objectName()
    except RuntimeError:  # the C++ object was deleted
        return False
    return True


# ------------------------------------------------------------------ containers


def show_panel(controller):
    """Show the settings in the container chosen by the panel_mode setting."""
    mode = controller.values.get("panel_mode", "window")
    container = controller.panel_container
    if not _alive(container) or getattr(container, "mode", None) != mode:
        close_panel(controller)
        container = _create_container(controller, mode)
    container.show()
    container.raise_()
    if mode == "window":
        container.activateWindow()
    controller.panel.sync()
    return container


def close_panel(controller):
    container = controller.panel_container
    controller.panel_container = None
    controller.panel = None
    if not _alive(container):
        return
    try:
        if getattr(container, "mode", None) == "dock":
            controller.mw.removeDockWidget(container)
        container.hide()
        container.deleteLater()
    except RuntimeError:
        pass


def panel_visible(controller):
    container = controller.panel_container
    return _alive(container) and container.isVisible()


def _create_container(controller, mode):
    mw = controller.mw
    panel = SettingsPanel(controller)
    if mode == "dock":
        container = QDockWidget(TITLE, mw)
        container.setObjectName(DOCK_OBJECT_NAME)
        container.setWidget(panel)
        container.setMinimumWidth(300)
        mw.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, container)
    else:
        container = SettingsWindow(mw)
        layout = QVBoxLayout(container)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.addWidget(panel)
    container.mode = mode
    controller.panel_container = container
    controller.panel = panel
    return container


class SettingsWindow(QWidget):
    """The settings as a tool window beside the 3D view rather than over its centre."""

    def __init__(self, parent):
        super().__init__(parent, Qt.WindowType.Tool)
        self.setObjectName(WINDOW_OBJECT_NAME)
        self.setWindowTitle(f"{TITLE} Settings")
        self.resize(400, 620)
        self._positioned = False

    def showEvent(self, event):
        super().showEvent(event)
        # Only on first show, so a window the user has moved stays where it is.
        if not self._positioned:
            self._positioned = True
            try:
                self.move(*window_position(self.parentWidget(), self))
            except (RuntimeError, AttributeError) as exc:
                logger.warning(
                    "Large System Viewer: placing the settings window failed: %s", exc
                )


def window_position(main, window):
    """Top-left corner near the main window's right edge, kept on its screen."""
    frame = main.frameGeometry()
    width = window.width()
    height = window.height()
    x = frame.right() - width - 24
    y = frame.top() + 110
    screen = main.screen()
    if screen is not None:
        area = screen.availableGeometry()
        x = min(max(x, area.left()), area.right() - width)
        y = min(max(y, area.top()), area.bottom() - height)
    return x, y


# ------------------------------------------------------------------ GIF export


def _gif_default_path(session):
    if session.path:
        return os.path.splitext(session.path)[0] + "_anim.gif"
    return "trajectory.gif"


def ask_gif_settings(parent, controller):
    """The GIF settings dialog: (fps, step, transparent, high quality) or None."""
    s = controller.session
    dialog = QDialog(parent)
    dialog.setWindowTitle("GIF Settings")
    form = QFormLayout(dialog)
    spin_fps = QSpinBox()
    spin_fps.setRange(1, 60)
    spin_fps.setValue(max(1, min(60, int(controller.values.get("fps", 10)))))
    form.addRow("FPS:", spin_fps)
    spin_step = QSpinBox()
    spin_step.setRange(1, max(1, s.n_frames))
    spin_step.setValue(max(1, min(s.n_frames, int(controller.values.get("stride", 1)))))
    form.addRow("Step (frames):", spin_step)
    count = QLabel()
    form.addRow("Frames written:", count)

    def recount(_value=None):
        n = len(range(0, s.n_frames, spin_step.value()))
        count.setText(f"{n:,} of {s.n_frames:,}")

    spin_step.valueChanged.connect(recount)
    recount()
    chk_trans = QCheckBox()
    chk_trans.setChecked(True)
    form.addRow("Transparent:", chk_trans)
    chk_hq = QCheckBox()
    chk_hq.setChecked(True)
    form.addRow("High Quality (Adaptive):", chk_hq)
    btns = QDialogButtonBox(
        QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
    )
    btns.accepted.connect(dialog.accept)
    btns.rejected.connect(dialog.reject)
    form.addRow(btns)
    if dialog.exec() != QDialog.DialogCode.Accepted:
        return None
    return (
        spin_fps.value(),
        spin_step.value(),
        chk_trans.isChecked(),
        chk_hq.isChecked(),
    )


def save_gif(controller, parent=None):
    """Ask for the GIF settings and a file, then export the frames."""
    from . import gif_export

    s = controller.session
    if s is None or not s.can_play:
        return
    parent = parent or controller.mw
    if not gif_export.HAS_PIL:
        QMessageBox.warning(parent, TITLE, "Pillow is not installed.")
        return
    controller.pause(commit=False)
    options = ask_gif_settings(parent, controller)
    if options is None:
        return
    fps, step, transparent, use_hq = options
    path, _ = QFileDialog.getSaveFileName(
        parent, "Save GIF", _gif_default_path(s), "GIF Files (*.gif)"
    )
    if not path:
        return
    if not path.lower().endswith(".gif"):
        path += ".gif"
    progress = QProgressDialog("Capturing frames...", "Cancel", 0, 1, parent)
    progress.setWindowTitle("Save GIF")
    progress.setWindowModality(Qt.WindowModality.WindowModal)
    progress.setMinimumDuration(300)

    def report(done, total):
        progress.setMaximum(max(1, total))
        progress.setValue(done)
        QApplication.processEvents()
        return not progress.wasCanceled()

    try:
        saved = controller.export_gif(path, fps, step, transparent, use_hq, report)
    except Exception as e:
        logger.exception("Large System Viewer: saving the GIF to %s failed", path)
        QMessageBox.critical(parent, TITLE, f"Failed to save GIF:\n{e}")
        return
    finally:
        progress.close()
    if saved:
        controller.status(f"GIF saved to: {os.path.basename(path)}", 5000)


# ------------------------------------------------------------------ shared logic


class _PlaybackButton(QToolButton):
    def __init__(self, media_icon: QStyle.StandardPixmap):
        super().__init__()
        self._media_icon = media_icon
        self._update_icon()

    def set_media_icon(self, media_icon: QStyle.StandardPixmap) -> None:
        if media_icon != self._media_icon:
            self._media_icon = media_icon
            self._update_icon()

    def changeEvent(self, event: QEvent) -> None:
        super().changeEvent(event)
        if event.type() in (QEvent.Type.PaletteChange, QEvent.Type.StyleChange):
            self._update_icon()

    def _update_icon(self) -> None:
        icon = self.style().standardIcon(self._media_icon, widget=self)
        palette = self.palette()
        foreground = palette.buttonText().color()
        if foreground.lightness() > palette.button().color().lightness():
            # Some Qt styles return dark media glyphs even with a dark palette.
            # Filled symbols look brighter than adjacent text at the same color.
            background = palette.window().color()
            foreground = QColor(
                *(
                    round(0.85 * text + 0.15 * window)
                    for text, window in zip(
                        foreground.getRgb()[:3], background.getRgb()[:3]
                    )
                )
            )
            tinted = QIcon()
            sizes = icon.availableSizes() or [self.iconSize(), self.iconSize() * 4]
            for size in sizes:
                pixmap = icon.pixmap(size, 1.0)
                if pixmap.isNull():
                    continue
                with QPainter(pixmap) as painter:
                    painter.setCompositionMode(
                        QPainter.CompositionMode.CompositionMode_SourceIn
                    )
                    painter.fillRect(pixmap.rect(), foreground)
                tinted.addPixmap(pixmap)
            if not tinted.isNull():
                icon = tinted
        self.setIcon(icon)


class _Playback:
    """Frame navigation shared by the settings and the toolbar."""

    def _make_buttons(self, add):
        slots = {
            "first": lambda: self._goto(0),
            "prev": lambda: self.controller.step(-1),
            "play": self.controller.toggle_play,
            "next": lambda: self.controller.step(1),
            "last": lambda: self._goto(-1),
        }
        self.buttons = {}
        for name, icon, tip in _PLAYBACK_BUTTONS:
            button = _PlaybackButton(icon)
            button.setToolTip(tip)
            button.setAutoRaise(True)
            button.clicked.connect(slots[name])
            add(button)
            self.buttons[name] = button

    def _make_gif_button(self):
        button = QToolButton()
        button.setText("Save GIF...")
        button.setToolTip("Save the frames as an animated GIF")
        button.setAutoRaise(True)
        button.clicked.connect(lambda: save_gif(self.controller, self.window()))
        self.gif_button = button
        return button

    def _make_slider(self):
        slider = QSlider(Qt.Orientation.Horizontal)
        slider.setMinimum(0)
        slider.valueChanged.connect(self._slider_moved)
        slider.sliderReleased.connect(self._slider_released)
        self.slider = slider
        return slider

    def _make_representation(self):
        combo = QComboBox()
        for key, label in settings.REPRESENTATIONS:
            combo.addItem(label, key)
        combo.currentIndexChanged.connect(
            lambda _i: self._set("representation", combo.currentData())
        )
        self.representation = combo
        return combo

    def _set(self, key, value):
        if self._syncing:
            return
        try:
            self.controller.set_value(key, value)
        except Exception:
            logger.exception("Large System Viewer: setting %s failed", key)

    def _goto(self, index):
        s = self.controller.session
        if s is None:
            return
        self.controller.pause(commit=False)
        self.controller.show_frame(s.n_frames - 1 if index < 0 else index, commit=True)

    def _slider_moved(self, value):
        if self._syncing:
            return
        c = self.controller
        c.pause(commit=False)
        c.show_frame(value, commit=not self.slider.isSliderDown())

    def _slider_released(self):
        if self._syncing:
            return
        self.controller.show_frame(self.slider.value(), commit=True)

    def _sync_playback(self, n_frames):
        c = self.controller
        s = c.session
        can_play = s is not None and s.can_play
        for button in self.buttons.values():
            button.setEnabled(can_play)
        self.gif_button.setEnabled(can_play)
        self.slider.setEnabled(can_play)
        self.slider.setMaximum(max(0, n_frames - 1))
        if not self.slider.isSliderDown():
            self.slider.setValue(s.index if s is not None else 0)
        icon = (
            QStyle.StandardPixmap.SP_MediaPause
            if c.playing
            else QStyle.StandardPixmap.SP_MediaPlay
        )
        self.buttons["play"].set_media_icon(icon)
        combo = self.representation
        combo.setCurrentIndex(max(0, combo.findData(c.values["representation"])))


# ------------------------------------------------------------------ toolbar


class LargeSystemToolBar(_Playback, QToolBar):
    """Representation, frames and a button for the settings."""

    def __init__(self, controller, parent=None):
        super().__init__(f"{TITLE} Toolbar", parent)
        self.setObjectName(TOOLBAR_OBJECT_NAME)
        self.controller = controller
        self._syncing = False
        self.addWidget(QLabel(" Large System: "))
        self.addWidget(self._make_representation())
        self.addSeparator()
        self._make_buttons(self.addWidget)
        slider = self._make_slider()
        slider.setMinimumWidth(240)
        self.addWidget(slider)
        self.frame_label = QLabel("")
        self.frame_label.setMinimumWidth(90)
        self.addWidget(self.frame_label)
        self.title_label = QLabel("")
        self.title_label.setMaximumWidth(TOOLBAR_TITLE_WIDTH)
        self.addWidget(self.title_label)
        self.addWidget(self._make_gif_button())
        self.addSeparator()
        settings_button = QToolButton()
        settings_button.setText("Settings...")
        settings_button.setToolTip("Large System Viewer settings")
        # A lambda, so clicked(bool) does not arrive as show_panel's auto argument.
        settings_button.clicked.connect(lambda: controller.show_panel())
        self.addWidget(settings_button)
        install_wheel_guard(self)

    def sync(self):
        c = self.controller
        self._syncing = True
        try:
            s = c.session
            n_frames = 0 if s is None else s.n_frames
            self._sync_playback(n_frames)
            self.frame_label.setText(
                "" if s is None else f" Frame {s.index + 1:,} / {n_frames:,}"
            )
            title = "" if s is None else s.frame_title()
            metrics = self.title_label.fontMetrics()
            self.title_label.setText(
                metrics.elidedText(
                    title, Qt.TextElideMode.ElideRight, TOOLBAR_TITLE_WIDTH - 8
                )
            )
            self.title_label.setToolTip(title)
        finally:
            self._syncing = False


def sync_toolbar(controller):
    """Create, update, show or hide the toolbar (shown while a structure is open)."""
    want = (
        bool(controller.values.get("show_toolbar", True))
        and controller.session is not None
    )
    bar = controller.toolbar
    if not _alive(bar):
        bar = None
        controller.toolbar = None
    area = (
        Qt.ToolBarArea.TopToolBarArea
        if controller.values.get("toolbar_area") == "top"
        else Qt.ToolBarArea.BottomToolBarArea
    )
    mw = controller.mw
    remove_stale_toolbars(mw, keep=bar)
    if bar is None:
        if not want:
            return
        bar = LargeSystemToolBar(controller, mw)
        mw.addToolBar(area, bar)
        bar.area = area
        controller.toolbar = bar
    elif getattr(bar, "area", None) != area:
        mw.addToolBar(area, bar)  # moves it
        bar.area = area
    bar.sync()
    bar.setVisible(want)


def remove_stale_toolbars(mw, keep=None):
    """Delete toolbars left by an earlier load of the plugin (Plugin Installer reloads)."""
    for stale in mw.findChildren(QToolBar, TOOLBAR_OBJECT_NAME):
        if stale is keep:
            continue
        try:
            # Deleting a toolbar takes it out of the main window's layout.
            stale.hide()
            stale.deleteLater()
        except RuntimeError:
            pass


# ------------------------------------------------------------------ settings


class SelectionPanel(QWidget):
    def __init__(self, controller):
        super().__init__()
        self.controller = controller
        self._rows = {}
        self._updating = False

        layout = QVBoxLayout(self)
        row = QHBoxLayout()
        self.command = QLineEdit()
        self.command.setPlaceholderText("resname POPC")
        self.command.setAccessibleName("Selection expression")
        self.command.setToolTip(
            "Selectors: resname, resid, name, chain, element, water, all. Combine with 'and'."
        )
        self.command.returnPressed.connect(self._select)
        row.addWidget(self.command)
        add = QPushButton("Select")
        add.clicked.connect(self._select)
        row.addWidget(add)
        layout.addLayout(row)

        self.groups = QTreeWidget()
        self.groups.setRootIsDecorated(False)
        self.groups.setHeaderLabels(["Selection"])
        self.groups.itemChanged.connect(self._set_visibility)
        self.groups.currentItemChanged.connect(self._sync_display)
        layout.addWidget(self.groups, 1)

        self.display = QGroupBox("Selection display")
        form = QFormLayout(self.display)
        self.style = QComboBox()
        for key, title in settings.SELECTION_REPRESENTATIONS:
            self.style.addItem(title, key)
        form.addRow("Representation", self.style)

        self.opacity = QSpinBox()
        self.opacity.setRange(1, 100)
        self.opacity.setSuffix("%")
        self.opacity.setKeyboardTracking(False)
        self.opacity.setMinimumWidth(max(125, self.opacity.sizeHint().width() + 24))
        form.addRow("Opacity", self.opacity)

        self.color = QPushButton("Default")
        self.color.setAccessibleName("Selection color")
        self.color.clicked.connect(self._choose_color)
        self.reset_color = QPushButton("Reset")
        self.reset_color.setAccessibleName("Reset selection color")
        self.reset_color.clicked.connect(lambda: self._apply(None))
        colors = QHBoxLayout()
        colors.addWidget(self.color, 1)
        colors.addWidget(self.reset_color)
        form.addRow("Color", colors)
        self.style.currentIndexChanged.connect(self._apply_display)
        self.opacity.valueChanged.connect(self._apply_display)
        self.display.setEnabled(False)
        layout.addWidget(self.display)

        self.message = QLabel()
        self.message.setTextFormat(Qt.TextFormat.PlainText)
        self.message.setWordWrap(True)
        layout.addWidget(self.message)

    def sync(self):
        selections = getattr(self.controller, "named_selections", {})
        self._updating = True
        try:
            for name in self._rows.keys() - selections.keys():
                item = self._rows.pop(name)
                self.groups.takeTopLevelItem(self.groups.indexOfTopLevelItem(item))
            for name, selection in selections.items():
                if name not in self._rows:
                    item = QTreeWidgetItem(self.groups, [name])
                    item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                    item.setToolTip(
                        0, f"{selection.expression} ({selection.mask.sum():,} atoms)"
                    )
                    self._rows[name] = item
                item = self._rows[name]
                item.setCheckState(
                    0,
                    Qt.CheckState.Checked
                    if selection.visible
                    else Qt.CheckState.Unchecked,
                )
            if self.groups.currentItem() is None and self._rows:
                self.groups.setCurrentItem(self.groups.topLevelItem(0))
        finally:
            self._updating = False
        self._sync_display()

    def _current_selection(self):
        item = self.groups.currentItem()
        if item is not None:
            return self.controller.named_selections.get(item.text(0))

    def _sync_display(self, *_items):
        if self._updating:
            return
        selection = self._current_selection()
        self.display.setEnabled(selection is not None)
        if selection is None:
            return
        self._updating = True
        try:
            self.style.setCurrentIndex(self.style.findData(selection.representation))
            self.opacity.setValue(selection.opacity)
            ribbon = (
                selection.representation == "default"
                and self.controller.values["representation"]
                in settings.RIBBON_REPRESENTATIONS
                and self.controller.session.system.is_protein_capable()
            )
            self.opacity.setEnabled(not ribbon)
            self.color.setEnabled(not ribbon)
            self.reset_color.setEnabled(not ribbon and selection.color is not None)
            tool_tip = "Choose a selection representation to customize ribbon groups."
            self.opacity.setToolTip(tool_tip if ribbon else "")
            self.color.setToolTip(tool_tip if ribbon else "")
            swatch = QIcon()
            if selection.color:
                sample = QPixmap(14, 14)
                sample.fill(QColor(selection.color))
                swatch = QIcon(sample)
            self.color.setIcon(swatch)
            self.color.setText(selection.color or "Default")
        finally:
            self._updating = False

    def _set_visibility(self, item, _column):
        if self._updating:
            return
        selection = self.controller.named_selections[item.text(0)]
        self.controller.set_selection_display(
            selection.label,
            selection.representation,
            item.checkState(0) == Qt.CheckState.Checked,
            selection.opacity,
            selection.color,
        )

    def _apply_display(self, _value):
        if not self._updating:
            self._apply(self._current_selection().color)

    def _apply(self, color):
        selection = self._current_selection()
        self.controller.set_selection_display(
            selection.label,
            self.style.currentData(),
            selection.visible,
            self.opacity.value(),
            color,
        )

    def _choose_color(self):
        selection = self._current_selection()
        variant = self.style.currentData()
        if variant == "default":
            variant = self.controller.values["representation"]
        default = settings.SURFACE_COLOR if variant == "surface" else "#7F7F7F"
        color = QColorDialog.getColor(
            QColor(selection.color or default), self, "Selection Color"
        )
        if color.isValid():
            self._apply(color.name())

    def _select(self):
        try:
            selection = self.controller.select(self.command.text())
        except ValueError as exc:
            self.message.setText(str(exc))
            return
        self.message.clear()
        self.command.clear()
        self.sync()
        self.groups.setCurrentItem(self._rows[selection.label])


class SettingsPanel(_Playback, QWidget):
    def __init__(self, controller, parent=None):
        super().__init__(parent)
        self.controller = controller
        self._syncing = False
        self._bound = {}  # key -> (widget, setter)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.tabs = QTabWidget()
        self.tabs.setUsesScrollButtons(True)
        self.selection_panel = SelectionPanel(controller)
        for title, builder in (
            ("Structure", self._structure_tab),
            ("Selections", lambda: self.selection_panel),
            ("Appearance", self._appearance_tab),
            ("Ribbon", self._ribbon_tab),
            ("Box", self._box_tab),
            ("Behaviour", self._behaviour_tab),
        ):
            self.tabs.addTab(self._scrolled(builder()), title)
        layout.addWidget(self.tabs)
        reset = QPushButton("Reset All Settings")
        reset.setToolTip("Restore every Large System Viewer setting to its default")
        reset.clicked.connect(self._reset)
        layout.addWidget(reset)

    def _scrolled(self, body):
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setWidget(body)
        install_wheel_guard(body)
        return scroll

    # ------------------------------------------------------------ tabs

    def _structure_tab(self):
        page = QWidget()
        box = QVBoxLayout(page)
        info_group = QGroupBox("Structure")
        info = QVBoxLayout(info_group)
        self.info = QLabel("No structure")
        self.info.setWordWrap(True)
        self.info.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        info.addWidget(self.info)
        self.note = QLabel("")
        self.note.setWordWrap(True)
        self.note.setStyleSheet("color: #a05a00;")
        info.addWidget(self.note)
        form = QFormLayout()
        form.addRow("Representation:", self._make_representation())
        info.addLayout(form)
        box.addWidget(info_group)

        frames = QGroupBox("Frames")
        self.playback_group = frames
        fbox = QVBoxLayout(frames)
        row = QHBoxLayout()
        self._make_buttons(row.addWidget)
        row.addStretch(1)
        row.addWidget(self._make_gif_button())
        fbox.addLayout(row)
        fbox.addWidget(self._make_slider())
        frame_row = QHBoxLayout()
        frame_row.addWidget(QLabel("Frame:"))
        self.frame_spin = QSpinBox()
        self.frame_spin.setMinimum(1)
        self.frame_spin.setKeyboardTracking(False)
        self.frame_spin.valueChanged.connect(self._frame_typed)
        frame_row.addWidget(self.frame_spin)
        self.frame_total = QLabel("/ 0")
        frame_row.addWidget(self.frame_total)
        frame_row.addStretch(1)
        fbox.addLayout(frame_row)
        # Frame title (XYZ comment line / SDF molecule name)
        self.frame_title = QLabel("")
        self.frame_title.setWordWrap(True)
        self.frame_title.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        self.frame_title.setVisible(False)
        fbox.addWidget(self.frame_title)
        fform = QFormLayout()
        fform.addRow("Frames per second:", self._spin("fps", 1, 120))
        fform.addRow("Step (frames):", self._spin("stride", 1, 100000))
        fform.addRow(self._check("loop", "Loop"))
        fform.addRow(self._check("bounce", "Play back and forth"))
        dynamic = self._check("dynamic_bonds", "Dynamic bonds")
        dynamic.setToolTip(
            "Find the bonds again in every frame, so bonds form and break in a "
            "reaction. Works for multi-frame files in the Large System (Fast) style. "
            "The molecule in MoleditPy keeps the bonds of the file."
        )
        fform.addRow(dynamic)
        limit = self._spin("dynamic_bonds_limit", 1, 100_000_000)
        limit.setSuffix(" atoms")
        limit.setSingleStep(5000)
        limit.setToolTip(
            "Finding the bonds of every frame slows playback down for large files. "
            "Files above this size keep the bonds of the file."
        )
        fform.addRow("Dynamic bonds up to:", limit)
        self.time_check = self._check("show_time", "")
        self.time_check.setToolTip(
            "Draw the simulation time of the frame in the 3D view, and so in GIFs and "
            "images. Works in the Large System (Fast) style."
        )
        fform.addRow(self.time_check)
        fbox.addLayout(fform)
        box.addWidget(frames)
        self._add_reset(box, "structure")
        return page

    def _appearance_tab(self):
        page = QWidget()
        box = QVBoxLayout(page)
        form = QFormLayout()
        form.addRow(
            self._check("inherit_host_appearance", "Use MoleditPy appearance settings")
        )
        form.addRow(
            "Ball atom scale:", self._dspin("ball_atom_scale", 0.05, 10.0, 0.05)
        )
        form.addRow(
            "Ball bond radius:", self._dspin("ball_bond_radius", 0.01, 2.0, 0.01)
        )
        form.addRow(
            "Spacefill scale:", self._dspin("spacefill_scale", 0.05, 10.0, 0.05)
        )
        form.addRow("Licorice radius:", self._dspin("licorice_radius", 0.01, 2.0, 0.01))
        form.addRow(self._check("bond_color_by_atom", "Colour bonds by atom"))
        form.addRow("Bond colour:", self._color("bond_color"))
        form.addRow("Specular:", self._dspin("specular", 0.0, 1.0, 0.05))
        form.addRow("Specular power:", self._dspin("specular_power", 1.0, 200.0, 1.0))
        form.addRow(self._check("show_hydrogens", "Show hydrogens"))
        form.addRow(self._check("show_water", "Show water"))
        form.addRow("Atom opacity:", self._dspin("atom_opacity", 0.05, 1.0, 0.05))
        form.addRow(
            "Ligands (Ribbon + Ligands):",
            self._choice("ligand_style", settings.LIGAND_STYLES),
        )
        box.addLayout(form)
        self._add_reset(box, "appearance")
        return page

    def _ribbon_tab(self):
        page = QWidget()
        box = QVBoxLayout(page)
        colours = QGroupBox("Colour")
        form = QFormLayout(colours)
        form.addRow(
            "Colour by:", self._choice("ribbon_color_mode", settings.RIBBON_COLOR_MODES)
        )
        form.addRow("Helix:", self._color("ribbon_helix_color"))
        form.addRow("Sheet:", self._color("ribbon_sheet_color"))
        form.addRow("Coil:", self._color("ribbon_coil_color"))
        form.addRow("Single colour:", self._color("ribbon_uniform_color"))
        box.addWidget(colours)
        box.addWidget(self._values_group())
        shape = QGroupBox("Shape")
        sform = QFormLayout(shape)
        sform.addRow(
            "Helix/sheet width:", self._dspin("ribbon_helix_width", 0.05, 10.0, 0.1)
        )
        sform.addRow("Coil width:", self._dspin("ribbon_coil_width", 0.05, 10.0, 0.05))
        sform.addRow("Smoothness:", self._spin("ribbon_subdivide", 1, 100))
        sform.addRow("Opacity:", self._dspin("ribbon_opacity", 0.05, 1.0, 0.05))
        box.addWidget(shape)
        self._add_reset(box, "ribbon")
        return page

    def _values_group(self):
        """Range of the colour scale for values that another plugin gave."""
        self.values_group = QGroupBox("Values")
        form = QFormLayout(self.values_group)
        self.values_auto = QCheckBox("Automatic range")
        self.values_auto.toggled.connect(self._range_changed)
        form.addRow(self.values_auto)
        self.values_min, self.values_max = QDoubleSpinBox(), QDoubleSpinBox()
        for label, spin in (
            ("Minimum:", self.values_min),
            ("Maximum:", self.values_max),
        ):
            spin.setRange(-1e9, 1e9)
            spin.setDecimals(3)
            spin.setSingleStep(0.1)
            spin.setKeyboardTracking(False)
            spin.valueChanged.connect(self._range_changed)
            form.addRow(label, spin)
        self.values_group.setVisible(False)
        return self.values_group

    def _range_changed(self, *_args):
        if self._syncing:
            return
        if self.values_auto.isChecked():
            self.controller.set_ribbon_range()
        else:
            self.controller.set_ribbon_range(
                self.values_min.value(), self.values_max.value()
            )

    def _sync_ribbon_values(self):
        values = getattr(self.controller, "ribbon_values", None)
        combo = self._bound["ribbon_color_mode"][0]
        row = combo.findData(ribbon_values.MODE)
        if values is None:
            if row >= 0:
                combo.removeItem(row)
        elif row < 0:
            combo.addItem(values.label, ribbon_values.MODE)
            row = combo.count() - 1
        else:
            combo.setItemText(row, values.label)
        self.values_group.setVisible(values is not None)
        if values is None:
            return
        if values.shown:
            combo.setCurrentIndex(row)
        self.values_group.setTitle(values.title)
        self.values_group.setEnabled(values.shown)
        self.values_auto.setChecked(values.automatic)
        for spin, value in zip((self.values_min, self.values_max), values.range):
            spin.setEnabled(not values.automatic)
            spin.setValue(value)

    def _box_tab(self):
        page = QWidget()
        box = QVBoxLayout(page)
        form = QFormLayout()
        form.addRow(self._check("show_box", "Show periodic box"))
        form.addRow("Colour:", self._color("box_color"))
        form.addRow("Line width:", self._dspin("box_line_width", 0.5, 20.0, 0.5))
        whole = self._check("whole_molecules", "Keep molecules whole across the box")
        whole.setToolTip(
            "MD programs often write atoms wrapped into the box, splitting molecules "
            "on its faces. This moves each atom next to the atoms it is bonded to, "
            "so no bond is drawn across the box."
        )
        form.addRow(whole)
        compact = self._check("compact_cell", "Compact cell shape")
        compact.setToolTip(
            "Shows every molecule of a file at its periodic image nearest to the "
            "center, and the box as the cell around that center: a rhombic "
            "dodecahedron, a truncated octahedron, or whatever the box vectors give.\n"
            "The center is the protein or nucleic acid with all its chains, otherwise "
            "the largest molecule that exists once, otherwise the center of the box. "
            "Ligands stay beside the solute.\n"
            "Molecules are kept whole and move by whole box vectors; the file does "
            "not change."
        )
        form.addRow(compact)
        box.addLayout(form)
        self._add_reset(box, "box")
        return page

    def _behaviour_tab(self):
        page = QWidget()
        box = QVBoxLayout(page)
        switching = QGroupBox("Large structures")
        form = QFormLayout(switching)
        form.addRow(
            "When opened:", self._choice("large_action", settings.LARGE_ACTIONS)
        )
        threshold = self._spin("switch_threshold", 1, 100_000_000)
        threshold.setSuffix(" atoms")
        threshold.setSingleStep(500)
        form.addRow("Large above:", threshold)
        form.addRow(
            self._check(
                "restore_style", "Restore the previous style for small structures"
            )
        )
        limit = self._spin("host_link_limit", 1, 100_000_000)
        limit.setSuffix(" atoms")
        limit.setSingleStep(10000)
        limit.setToolTip(
            "Files above this size open view-only: MoleditPy's measurement, editing and "
            "export tools are not available for them."
        )
        form.addRow("View-only above:", limit)
        box.addWidget(switching)

        windows = QGroupBox("Windows")
        wform = QFormLayout(windows)
        wform.addRow(
            "Show settings in:", self._choice("panel_mode", settings.PANEL_MODES)
        )
        wform.addRow(
            self._check(
                "auto_open_panel",
                "Open the settings when a large structure is opened",
            )
        )
        wform.addRow(self._check("show_toolbar", "Show the toolbar"))
        wform.addRow(
            "Toolbar at:", self._choice("toolbar_area", settings.TOOLBAR_AREAS)
        )
        box.addWidget(windows)
        self._add_reset(box, "behaviour")
        return page

    # ---------------------------------------------------------- widgets

    def _spin(self, key, lo, hi):
        w = QSpinBox()
        w.setRange(lo, hi)
        w.setKeyboardTracking(False)
        w.valueChanged.connect(lambda v: self._set(key, v))
        self._bound[key] = (w, lambda v: w.setValue(int(v)))
        return w

    def _dspin(self, key, lo, hi, step):
        w = QDoubleSpinBox()
        w.setRange(lo, hi)
        w.setSingleStep(step)
        w.setDecimals(2)
        w.setKeyboardTracking(False)
        w.valueChanged.connect(lambda v: self._set(key, v))
        self._bound[key] = (w, lambda v: w.setValue(float(v)))
        return w

    def _check(self, key, label):
        w = QCheckBox(label)
        w.toggled.connect(lambda v: self._set(key, v))
        self._bound[key] = (w, lambda v: w.setChecked(bool(v)))
        return w

    def _choice(self, key, choices):
        w = QComboBox()
        for value, label in choices:
            w.addItem(label, value)
        w.currentIndexChanged.connect(lambda _i: self._set(key, w.currentData()))
        self._bound[key] = (w, lambda v: w.setCurrentIndex(max(0, w.findData(v))))
        return w

    def _color(self, key):
        w = QPushButton()
        w.setFixedWidth(90)

        def paint(value):
            w.setText(value)
            w.setStyleSheet(f"background-color: {value};")

        def choose():
            color = QColorDialog.getColor(
                QColor(self.controller.values[key]), self, "Choose Colour"
            )
            if color.isValid():
                self._set(key, color.name().upper())
                paint(self.controller.values[key])

        w.clicked.connect(choose)
        self._bound[key] = (w, paint)
        return w

    def _add_reset(self, layout, group):
        row = QHBoxLayout()
        row.addStretch(1)
        button = QPushButton("Reset")
        button.setToolTip("Restore the defaults on this tab")
        button.clicked.connect(lambda: self._reset_group(group))
        row.addWidget(button)
        layout.addLayout(row)
        layout.addStretch(1)

    # ---------------------------------------------------------- actions

    def _set(self, key, value):
        super()._set(key, value)
        if key in ("inherit_host_appearance", "ribbon_color_mode"):
            self._update_enabled()

    def _reset_group(self, group):
        self.controller.reset_keys(GROUP_KEYS[group])

    def _reset(self):
        self.controller.reset_settings()

    def _frame_typed(self, value):
        if self._syncing:
            return
        self.controller.pause(commit=False)
        self.controller.show_frame(value - 1, commit=True)

    # ------------------------------------------------------------- sync

    def _update_enabled(self):
        values = self.controller.values
        inherit = bool(values.get("inherit_host_appearance"))
        for key in _INHERITED:
            widget = self._bound.get(key, (None,))[0]
            if widget is not None:
                widget.setEnabled(not inherit)
                widget.setToolTip(
                    "Taken from MoleditPy's 3D settings" if inherit else ""
                )
        # Rainbow, chain and values need no colours of their own.
        mode = self._bound["ribbon_color_mode"][0].currentData()
        for key in ("ribbon_helix_color", "ribbon_sheet_color", "ribbon_coil_color"):
            self._bound[key][0].setEnabled(mode == "secondary")
        self._bound["ribbon_uniform_color"][0].setEnabled(mode == "uniform")

    def sync(self):
        """Show the controller state without emitting changes."""
        c = self.controller
        self._syncing = True
        try:
            for key, (_widget, setter) in self._bound.items():
                setter(c.values[key])
            self._sync_ribbon_values()
            self.selection_panel.sync()
            self._update_enabled()
            s = c.session
            fast = c.fast_active()
            if s is None:
                self.info.setText("No structure")
                n_frames = 0
            else:
                mode = {
                    MODE_VIEW_ONLY: "view-only",
                    MODE_CONFORMERS: "conformers",
                }.get(s.mode, "linked to MoleditPy")
                cell = "" if s.box() is None else "\nPeriodic box: yes"
                self.info.setText(
                    f"{s.title}\n{s.n_atoms:,} atoms, {s.n_frames:,} frame(s) ({mode}){cell}"
                )
                n_frames = s.n_frames
            notes = []
            if fast and c.fallback_reason:
                notes.append(c.fallback_reason)
            if s is not None and s.detached:
                notes.append(
                    "Coordinates were edited, so frames are off. Reopen the file to play it again."
                )
            self.note.setText("\n".join(notes))
            self.note.setVisible(bool(notes))
            self._sync_playback(n_frames)
            can_play = s is not None and s.can_play
            self.frame_spin.setEnabled(can_play)
            self.frame_spin.setMaximum(max(1, n_frames))
            self.frame_spin.setValue((s.index if s is not None else 0) + 1)
            self.frame_total.setText(f"/ {n_frames:,}")
            title = "" if s is None else s.frame_title()
            self.frame_title.setText(title)
            self.frame_title.setVisible(bool(title))
            timed = s is None or c.frame_time() is not None
            self.time_check.setText(
                "Show the time in the 3D view"
                + ("" if timed else " (none in this file)")
            )
        finally:
            self._syncing = False
