"""Coordinates files, the Fast style, frames and the panel."""

import logging
import os
import time

try:
    import numpy as np
except ImportError:  # pragma: no cover - numpy is a host dependency
    np = None

from . import (
    api,
    bonds,
    formats,
    host,
    overlay,
    ribbon_values,
    selections,
    settings,
)
from .session import MODE_CONFORMERS, MODE_HYBRID, MODE_VIEW_ONLY, Session

logger = logging.getLogger(__name__)

STYLE_NAME = "Large System (Fast)"

_DISPLAY_KEYS = frozenset(
    (
        "representation",
        "ribbon_color_mode",
        "ribbon_opacity",
        "atom_opacity",
        "ligand_style",
        "ribbon_helix_color",
        "ribbon_sheet_color",
        "ribbon_coil_color",
        "ribbon_uniform_color",
        "inherit_host_appearance",
        "ball_atom_scale",
        "ball_bond_radius",
        "spacefill_scale",
        "licorice_radius",
        "bond_color_by_atom",
        "bond_color",
        "specular",
        "specular_power",
        "show_hydrogens",
        "show_water",
        "ribbon_helix_width",
        "ribbon_coil_width",
        "ribbon_subdivide",
        "show_box",
        "box_color",
        "box_line_width",
        "dynamic_bonds",
        "dynamic_bonds_limit",
        "show_time",
    )
)

_FRAME_KEYS = ("whole_molecules", "compact_cell")  # change the coordinates shown


def _conformer_positions(mol):
    """The host molecule's coordinates, or None without a conformer."""
    if mol is None or not mol.GetNumConformers():
        return None
    return mol.GetConformer().GetPositions()


class Controller:
    def __init__(self, context, values=None):
        self.context = context
        self.values = values if values is not None else settings.load()
        self.session = None
        self.scene = None
        self.panel = None  # SettingsPanel
        self.panel_container = None  # its window or dock
        self.toolbar = None
        self.drawn_representation = None
        self.fallback_reason = ""
        self._previous_style = None
        self._auto_switched = False
        self._declined = False
        self._skip_prompt = False
        self._pending_restore = None
        self._loading = False
        self._playing = False
        self._direction = 1  # +1 forward, -1 backward (bounce)
        self._vdw = None
        self._time_format = None  # (session, overlay.TimeFormat)
        self.hub = None  # api.TrajectoryHub, attached by initialize()

    # ------------------------------------------------------------------ basics

    @property
    def mw(self):
        return self.context.get_main_window()

    def status(self, message, timeout=4000):
        try:
            self.context.show_status_message(message, timeout)
        except Exception:
            logger.debug("status message failed", exc_info=True)

    def fast_active(self):
        return host.current_style(self.mw) == STYLE_NAME

    @property
    def playing(self):
        return self._playing

    def _sync_panel(self):
        if self.panel is not None:
            try:
                self.panel.sync()
            except RuntimeError:  # deleted widget
                self.panel = None
        try:
            from .panel import sync_toolbar

            sync_toolbar(self)
        except RuntimeError:
            self.toolbar = None
        except Exception:
            logger.debug("toolbar update failed", exc_info=True)

    # --------------------------------------------------------------- settings

    def set_value(self, key, value):
        if key not in settings.DEFAULTS:
            return
        if key == "ribbon_color_mode":
            # The values belong to this session, not to the settings.
            by_value = value == ribbon_values.MODE
            changed = self._show_ribbon_values(by_value)
            if by_value or self.values.get(key) == value:
                if changed:
                    self.refresh()
                return
        value = settings.coerce(key, value)
        if self.values.get(key) == value:
            return
        self.values[key] = value
        settings.save(self.values)
        if key in _DISPLAY_KEYS:
            self.refresh()
        if key in _FRAME_KEYS:
            self._apply_frame_settings()
        if key == "panel_mode":
            self._later(self._move_panel)
        elif key in ("show_toolbar", "toolbar_area"):
            self._sync_panel()

    def reset_keys(self, keys):
        """Restore the given settings to their defaults and redraw once."""
        changed = [
            k
            for k in keys
            if k in settings.DEFAULTS and self.values.get(k) != settings.DEFAULTS[k]
        ]
        for key in changed:
            self.values[key] = settings.DEFAULTS[key]
        hidden = "ribbon_color_mode" in keys and self._show_ribbon_values(False)
        if hidden and not changed:
            self.refresh()
        if changed:
            settings.save(self.values)
            if hidden or any(k in _DISPLAY_KEYS for k in changed):
                self.refresh()
            if any(k in _FRAME_KEYS for k in changed):
                self._apply_frame_settings()
        self._sync_panel()

    def reset_settings(self):
        self.reset_keys(tuple(settings.DEFAULTS))

    # -------------------------------------------------------------- ribbon values

    @property
    def ribbon_values(self):
        """Values another plugin gave for the open file, or None."""
        return getattr(self.session, "ribbon_values", None)

    def _show_ribbon_values(self, shown):
        """Colour the ribbon by the values, or not; True when that changes it."""
        values = self.ribbon_values
        if values is None or values.shown == shown:
            return False
        values.shown = shown
        return True

    def set_ribbon_values(self, values, label, unit="", minimum=None, maximum=None):
        """API entry: show the ribbon coloured by these values, one per atom."""
        s = self.session
        if s is None or not s.path:
            raise ValueError("no file is open")
        s.ribbon_values = ribbon_values.create(
            s.system, values, label, unit, minimum, maximum
        )
        self.pause()
        if self.values["representation"] not in settings.RIBBON_REPRESENTATIONS:
            self.values["representation"] = "ribbon"
            settings.save(self.values)
        if self.fast_active():
            self.refresh()
        else:
            self.switch_to_fast()
        self._sync_panel()

    def set_ribbon_range(self, minimum=None, maximum=None):
        """Range of the colour scale; None for an automatic end."""
        values = self.ribbon_values
        if values is None:
            return
        try:
            values.set_range(minimum, maximum)
        except ValueError as exc:
            self.status(f"The colour scale was not changed: {exc}.")
        else:
            self.refresh()
        self._sync_panel()

    def clear_ribbon_values(self):
        if self.ribbon_values is None:
            return
        shown = self.ribbon_values.shown
        self.session.ribbon_values = None
        if shown:
            self.refresh()
        self._sync_panel()

    # ---------------------------------------------------------- selections and view

    @property
    def named_selections(self):
        return self.session.selections if self.session is not None else {}

    def take_over_session(self, previous):
        """Keep the open frame source and selection membership during a plugin reload."""
        session = previous.session
        # Rebuild with this load's Selection class; sessions from before named
        # selections existed have no attribute at all.
        groups = {
            name: selections.Selection(mask=old.mask, **old.saved())
            for name, old in getattr(session, "selections", {}).items()
        }
        previous.pause()
        session.selections = groups
        previous.session = None  # shutdown must not close the transferred frame source
        self.session = session
        self._previous_style = previous._previous_style
        self._auto_switched = previous._auto_switched
        self._declined = previous._declined

    def select(self, command):
        if not self.fast_active() or self.session is None:
            raise ValueError("Open a structure in the Large System (Fast) style first.")
        selection = selections.command(self.session.system, command)
        name = selection.label
        suffix = 2
        while selection.label in self.named_selections:
            existing = self.named_selections[selection.label]
            if existing.expression == selection.expression:
                if not existing.visible:
                    existing.visible = True
                    self._refresh_selections()
                return existing
            selection.label = f"{name} ({suffix})"
            suffix += 1
        style = self.values["representation"]
        if style not in settings.RIBBON_REPRESENTATIONS:
            selection.representation = style
        elif not self._ribbon_draws_any(selection.mask):
            # Water, ligands and ions are not part of a ribbon: following the
            # system representation would leave a new group invisible.
            selection.representation = self.values["ligand_style"]
        self.named_selections[selection.label] = selection
        self._refresh_selections()
        return selection

    def _ribbon_draws_any(self, mask):
        system = self.session.system
        if not system.is_protein_capable():
            return False
        if system.hetatm is None:
            return bool(mask.any())
        return bool((mask & ~system.hetatm).any())

    def set_selection_display(
        self, label, representation, visible, opacity=100, color=None
    ):
        selection = self.named_selections[label]
        if representation not in dict(settings.SELECTION_REPRESENTATIONS):
            raise ValueError(f"Unknown representation '{representation}'.")
        selection.representation = representation
        selection.visible = visible
        selection.opacity = max(1, min(100, int(opacity)))
        selection.color = selections.normalized_color(color)
        self._refresh_selections()

    def _refresh_selections(self):
        if self.playing:
            self.pause()
        self.refresh()
        self._sync_panel()

    def view_from_axis(self, axis):
        if not host.view_from_axis(self.mw, axis):
            self.status("The 3D view is not available.")

    def toggle_orthographic(self):
        enabled = host.toggle_parallel_projection(self.mw)
        if enabled is None:
            self.status("The 3D view is not available.")
        else:
            self.status(
                "Orthographic projection" if enabled else "Perspective projection"
            )

    def _options(self, representation):
        mw = self.mw
        if self._vdw is None:
            from .render import vdw_radii_table

            self._vdw = vdw_radii_table()
        from .render import color_table

        opts = dict(self.values)
        opts["representation"] = representation
        # Ribbon + Ligands draws its ligands in the chosen ligand style.
        look_style = (
            self.values.get("ligand_style", "ball_and_stick")
            if representation in settings.RIBBON_REPRESENTATIONS
            else representation
        )
        values = self.ribbon_values
        if values is not None and values.shown:
            opts["ribbon_color_mode"] = ribbon_values.MODE
            opts["ribbon_values"] = values
        opts["host_settings"] = host.settings(mw)
        opts["look"] = settings.appearance(
            self.values, opts["host_settings"], look_style
        )
        opts["vdw"] = self._vdw
        opts["colors"] = color_table(host.cpk_colors(mw))
        return opts

    # ---------------------------------------------------------------- drawing

    def draw(self, mw, mol):
        """Style callback registered with register_3d_style."""
        v3d = host.view3d(mw)
        if getattr(v3d, "_drawing_3d", False):
            return
        v3d._drawing_3d = True
        try:
            self._draw(mol)
        finally:
            v3d._drawing_3d = False
        self._sync_panel()

    def _draw(self, mol):
        s = self.session
        if mol is None:
            if s is not None and s.mode == MODE_VIEW_ONLY:
                self._render(
                    s.positions(),
                    s.box(),
                    reset_camera=False,
                    origin=s.origin(),
                    center=s.center(),
                )
            else:
                camera = host.begin_scene(self.mw)
                self.scene = None
                host.end_scene(self.mw, camera)
            return
        if s is None or s.mol is not mol:
            self._adopt_molecule(mol)
            s = self.session
            if self.panel is None:
                self._later(lambda: self.show_panel(auto=True))
        elif (
            not s.detached
            and s.mode != MODE_VIEW_ONLY
            and not s.host_matches_commit(mol)
        ):
            self._mark_detached()
        positions = (
            mol.GetConformer().GetPositions().astype(np.float32)
            if mol.GetNumConformers()
            else s.positions()
        )
        box = None if s.detached else s.box(s.committed_index)
        self._render(
            positions,
            box,
            reset_camera=False,
            origin=None if s.detached else s.origin(),
            index=s.committed_index,
            center=None if s.detached else s.center(s.committed_index),
        )
        host.set_picking_positions(self.mw, positions)

    def _adopt_molecule(self, mol):
        """Start a conformer session for a molecule that did not come from a file."""
        from .system import cell_box, cell_origin, from_rdkit

        system, frames = from_rdkit(mol)
        self._close_session()
        self.session = Session(
            system,
            formats.ArrayFrames(
                frames, default_box=cell_box(mol), default_origin=cell_origin(mol)
            ),
            MODE_CONFORMERS,
            mol=mol,
        )
        self.session.remember_host(_conformer_positions(mol))

    def _render(
        self, positions, box, reset_camera, origin=None, index=None, center=None
    ):
        from .render import FastScene

        s = self.session
        mw = self.mw
        camera = host.begin_scene(mw)
        self.scene = FastScene(host.plotter(mw))
        try:
            self.drawn_representation = self.scene.build(
                s.system,
                positions,
                box,
                self._options(self.values["representation"]),
                origin,
                selections=tuple(self.named_selections.values()),
                topology=self._frame_topology(positions),
                center=center,
            )
            self.fallback_reason = self.scene.fallback_reason
            self._show_time(s.index if index is None else index)
        except Exception:
            logger.exception("Large System Viewer: drawing failed")
            self.status(
                "Large System Viewer could not draw this structure (see the log)."
            )
        host.end_scene(mw, camera, reset_camera=reset_camera)

    def frame_time(self, index=None):
        """Time of a frame in ps, or None when the file gives none for it."""
        s = self.session
        if s is None or not s.path or s.detached:  # edited: no longer that frame
            return None
        index = s.index if index is None else index
        return overlay.finite(api.frame_time(s.frames, index))

    def _show_time(self, index):
        """Draw the time of this frame in the scene, when asked for and known."""
        if not self.values["show_time"] or self.scene is None:
            return
        time_ps = self.frame_time(index)
        text = ""
        if time_ps is not None:
            s = self.session
            if self._time_format is None or self._time_format[0] is not s:
                self._time_format = (s, overlay.TimeFormat(self.frame_time, s.n_frames))
            text = self._time_format[1].text(time_ps)
        self.scene.set_time(text, {"host_settings": host.settings(self.mw)})

    def _frame_topology(self, positions):
        """(bonds, orders) found at these positions, or None for the file's bonds."""
        s = self.session
        if (
            not self.values["dynamic_bonds"]
            or not s.path
            or s.detached
            or s.n_frames < 2
            or s.n_atoms > self.values["dynamic_bonds_limit"]
        ):
            return None
        return bonds.frame_bonds(s.system, positions)

    def _apply_frame_settings(self):
        """Re-read the shown frame after one of the _FRAME_KEYS changed."""
        s = self.session
        if s is None or not s.path or s.detached:
            return
        changed = s.set_whole(self.values["whole_molecules"])
        if s.set_compact(self.values["compact_cell"]) or changed:
            self.pause(commit=False)
            self.show_frame(s.index, commit=True)

    def refresh(self):
        """Redraw after a display setting changed."""
        if not self.fast_active() or self.session is None:
            return
        if self.session.mode == MODE_VIEW_ONLY:
            self._render(
                self.session.positions(),
                self.session.box(),
                reset_camera=False,
                origin=self.session.origin(),
                center=self.session.center(),
            )
            self._sync_panel()
        else:
            host.redraw(self.mw)

    # ------------------------------------------------------------- frames

    def show_frame(self, index, commit):
        s = self.session
        if s is None or s.n_frames == 0:
            return
        if s.detached and index != s.index:
            return
        index = max(0, min(int(index), s.n_frames - 1))
        s.index = index
        try:
            positions, box = s.frame(index)
            center = s.center(index)
        except Exception:
            logger.exception("Large System Viewer: cannot read frame %d", index + 1)
            self.pause(commit=False)
            self.status(f"Cannot read frame {index + 1} (see the log).")
            return
        if self.fast_active():
            if self.scene is not None and self.scene.is_attached():
                topology = None
                if self.values["dynamic_bonds"] and self.scene.draws_bonds:
                    topology = self._frame_topology(positions)
                self.scene.update(positions, box, s.origin(), topology, center)
                self._show_time(index)
                host.plotter(self.mw).render()
            elif s.mode == MODE_VIEW_ONLY:
                self._render(
                    positions,
                    box,
                    reset_camera=False,
                    origin=s.origin(),
                    center=center,
                )
            else:
                commit = True
        elif s.mode != MODE_VIEW_ONLY:
            commit = True
        if commit:
            self.commit()
        title = s.frame_title(index)
        if title:
            self.status(f"Frame {index + 1}/{s.n_frames}: {title}")
        self._sync_panel()

    def commit(self):
        """Settle on the shown frame.

        Writes it into the host molecule (no undo step, not 'modified') and tells API
        subscribers.  In view-only mode there is no host molecule, only the notice.
        """
        s = self.session
        if s is None or s.detached:
            return
        if s.mode != MODE_VIEW_ONLY and s.mol is not None:
            if not s.host_matches_commit(s.mol):
                # Edited in 3D under a standard style: keep the edit.
                self._mark_detached()
                return
            positions = s.positions()
            if s.mode == MODE_CONFORMERS:
                s.swap_conformers()
            host.store_positions(self.mw, s.mol, positions)
            s.remember_host(positions)
            s.committed_index = s.index
            if not self.fast_active():
                host.redraw(self.mw)
        if s.path:
            self._publish()

    def play(self):
        s = self.session
        if s is None or not s.can_play or self._playing:
            return
        self._playing = True
        host.set_interaction_enabled(self.mw, False)
        if s.index == 0:
            self._direction = 1
        if s.index >= s.n_frames - 1 and not self.values["loop"]:
            self._direction = 1
            self.show_frame(0, commit=False)
        self._schedule(0)
        self._sync_panel()

    def pause(self, commit=True):
        was_playing = self._playing
        self._playing = False
        if was_playing:
            host.set_interaction_enabled(
                self.mw,
                self.session is not None and self.session.mode != MODE_VIEW_ONLY,
            )
            if commit:
                self.commit()
        self._sync_panel()

    def toggle_play(self):
        if self._playing:
            self.pause()
        else:
            self.play()

    def step(self, delta):
        s = self.session
        if s is None:
            return
        self.pause(commit=False)
        self.show_frame(s.index + delta, commit=True)

    def _schedule(self, delay_ms):
        from PySide6.QtCore import QTimer

        QTimer.singleShot(max(0, int(delay_ms)), self._tick)

    def _tick(self):
        s = self.session
        if not self._playing or s is None:
            return
        started = time.perf_counter()
        nxt = self._next_index(s.index, s.n_frames)
        if nxt is None:
            # The end: the last frame, or the first after playing there and back.
            last = 0 if self.values.get("bounce") else s.n_frames - 1
            self.show_frame(last, commit=False)
            self.pause()
            return
        self.show_frame(nxt, commit=False)
        if not self._playing:
            return
        elapsed = (time.perf_counter() - started) * 1000.0
        self._schedule(1000.0 / float(self.values["fps"]) - elapsed)

    def export_gif(self, path, fps, step, transparent, use_hq, progress=None):
        """Write every step-th frame as an animated GIF; False when progress cancels."""
        from . import gif_export

        s = self.session
        if s is None or not s.can_play:
            raise RuntimeError("there are no frames to export")
        if not gif_export.HAS_PIL:
            raise RuntimeError("Pillow is not installed")
        plotter = host.plotter(self.mw)
        if plotter is None:
            raise RuntimeError("the 3D view is not available")
        self.pause(commit=False)
        original = s.index
        indices = gif_export.export_indices(s.n_frames, step)
        frames = []
        try:
            for done, index in enumerate(indices):
                if progress is not None and not progress(done, len(indices)):
                    return False
                self.show_frame(index, commit=False)
                plotter.render()
                image = plotter.screenshot(
                    transparent_background=transparent, return_img=True
                )
                if image is None:
                    raise RuntimeError(f"capturing frame {index + 1} failed")
                frames.append(
                    gif_export.convert_frame(
                        gif_export.Image.fromarray(image), transparent, use_hq
                    )
                )
            if progress is not None:
                progress(len(indices), len(indices))
            gif_export.save_gif(frames, path, fps)
            return True
        finally:
            self.show_frame(original, commit=True)

    def _next_index(self, index, n_frames):
        """Next frame while playing, or None to stop at the end."""
        stride = int(self.values["stride"])
        if not self.values.get("bounce"):
            self._direction = 1
        nxt = index + stride * self._direction
        if self.values.get("bounce") and n_frames > 1:
            if nxt >= n_frames:
                self._direction = -1
                nxt = max(0, index - stride)
            elif nxt < 0:
                self._direction = 1
                if not self.values["loop"]:
                    return None  # once there and back
                nxt = min(n_frames - 1, index + stride)
            return nxt
        if nxt >= n_frames:
            return 0 if self.values["loop"] else None
        return nxt

    # ------------------------------------------------------------- the hook

    def on_new_molecule(self, mol):
        """Host received a new current molecule (any loader, undo, other plugins)."""
        if self._loading:
            return
        pending, self._pending_restore = self._pending_restore, None
        if pending is not None:
            self._apply_restore(pending, mol)
        if self.session is not None and self.session.mol is mol:
            return
        mw = self.mw
        n = mol.GetNumAtoms()
        threshold = int(self.values["switch_threshold"])
        if self.fast_active():
            if (
                n <= threshold
                and self._auto_switched
                and self.values["restore_style"]
                and self._previous_style
            ):
                self._auto_switched = False
                host.set_style(mw, self._previous_style)
            return
        if n <= threshold or self._declined:
            return
        if self._skip_prompt:
            self._skip_prompt = False
            return
        if self.decide_switch(n):
            self.switch_to_fast(auto=True)
        else:
            self._declined = True

    def decide_switch(self, n_atoms):
        """True to use the Fast style for a large structure (asks when configured to)."""
        action = self.values["large_action"]
        if action == "switch":
            return True
        if action == "keep" or host.is_headless():
            return False
        from .panel import ask_switch

        answer, remember = ask_switch(
            self.mw, n_atoms, int(self.values["switch_threshold"])
        )
        if remember:
            self.set_value("large_action", "switch" if answer else "keep")
            self._sync_panel()
        return answer

    def switch_to_fast(self, auto=False):
        mw = self.mw
        style = host.current_style(mw)
        if style != STYLE_NAME:
            self._previous_style = style
            self._auto_switched = auto
            host.set_style(mw, STYLE_NAME)
        self.show_panel(auto=True)

    def restore_style(self):
        previous = self._previous_style
        if not previous or previous == STYLE_NAME:
            previous = "ball_and_stick"
        self._auto_switched = False
        host.set_style(self.mw, previous)
        self._sync_panel()

    def export_blocked(self):
        """True (after telling the user) when a mesh export would miss the atoms."""
        if (
            not self.fast_active()
            or self.scene is None
            or (
                self.drawn_representation == "ribbon"
                and not self.scene.has_impostor_atoms
            )
        ):
            return False
        if self.drawn_representation == "ribbon":
            # Already a ribbon: only named selections drawn as atoms are in the way.
            alone = (
                "or hide the named selections drawn as atoms (Surface selections "
                "can stay) to export the ribbon alone."
            )
        else:
            alone = "or use the Ribbon representation to export the ribbon alone."
        self._error(
            "STL/OBJ export needs real meshes, which the Large System (Fast) style does "
            "not create for atoms and bonds. Switch to a standard 3D style to export, "
            f"{alone} 3D image export (PNG) works in the Fast style."
        )
        return True

    def document_reset(self):
        if self._loading:
            return
        self.pause(commit=False)
        self._declined = False
        self._close_session()
        self._sync_panel()

    def _close_session(self, publish=True):
        """Close the session; publish=False when another one replaces it at once."""
        had_file = self.session is not None and bool(self.session.path)
        if self.session is not None:
            self.session.close()
        self.session = None
        self.scene = None
        self._time_format = None
        if had_file and publish:
            self._publish()

    def _mark_detached(self):
        """The host coordinates were edited: stop following the frames, keep the edit."""
        s = self.session
        if s is None or s.detached:
            return
        s.detached = True
        s.index = s.committed_index
        self.pause(commit=False)
        self.status("Coordinates were edited: playback is off for this structure.")
        if s.path:
            self._publish()

    def _publish(self):
        """Tell API subscribers (and the host molecule) what is shown now."""
        s = self.session
        if s is not None and s.mol is not None:
            api.stamp_molecule(s.mol, api.describe(s))
        if self.hub is not None:
            self.hub._publish()

    # --------------------------------------------------------------- files

    def drop_file(self, path):
        """Drop handler: small .xyz/.sdf/.mol keep the host's own drop behaviour."""
        return self.open_file(path, dropped=True)

    def open_file(self, path, dropped=False):
        """File opener and drop handler.

        The Import menu does not fall back to the host when an opener returns False,
        so the small .xyz/.sdf case calls the host's own loader instead of declining.
        """
        mw = self.mw
        if not formats.supported(path):
            return False
        try:
            peek = formats.peek(path)
        except Exception as exc:  # noqa: BLE001 - malformed or unusual file: let the host try it
            logger.info("Large System Viewer: %s not recognised: %s", path, exc)
            if dropped and host.native_open_supported(path):
                return False
            if host.native_open(mw, path):
                return True
            self._error(f"Cannot open {os.path.basename(path)}: {exc}")
            return True

        large = peek.n_atoms > int(self.values["switch_threshold"])
        if not large and not peek.multi_frame:
            if dropped and host.native_open_supported(path):
                return False
            if host.native_open(mw, path):
                return True
            return self._open_small(path)

        if large:
            use_fast = self.fast_active() or self.decide_switch(peek.n_atoms)
        else:
            use_fast = self.fast_active()
        if (
            large
            and not use_fast
            and not peek.multi_frame
            and host.native_open_supported(path)
        ):
            # The host loads it under the current style; do not ask again on arrival.
            self._skip_prompt = True
            self._clear_skip_later()
            if dropped:
                return False
            host.native_open(mw, path)
            return True
        if not host.check_unsaved(mw):
            return True
        self._open_session(path, use_fast, declined=large and not use_fast)
        return True

    def _clear_skip_later(self):
        try:
            from PySide6.QtCore import QTimer

            QTimer.singleShot(0, self._clear_skip)
        except ImportError:
            self._skip_prompt = False

    def _clear_skip(self):
        self._skip_prompt = False

    def _open_small(self, path):
        mw = self.mw
        if not host.check_unsaved(mw):
            return True
        try:
            mol, notes = self._small_molecule(path)
        except Exception as exc:
            logger.exception("Large System Viewer: cannot read %s", path)
            self._error(f"Cannot open {os.path.basename(path)}:\n{exc}")
            return True
        self._loading = True
        try:
            host.clear_document(mw)
            host.load_molecule(mw, mol)
        finally:
            self._loading = False
        host.finish_file(mw, path)
        self._reset_view_later()
        self.status(
            f"Loaded {os.path.basename(path)} ({mol.GetNumAtoms()} atoms){notes}",
            8000 if notes else 4000,
        )
        return True

    def _small_molecule(self, path):
        from .system import SS_PROP, to_rdkit

        system, frames = formats.open_structure(path)
        notes = formats.load_notes(system)
        if formats.format_of(path) == "pdb":
            from rdkit import Chem

            text = formats.pdb_primary_block(path)
            if text is None:
                mol = Chem.MolFromPDBFile(path, removeHs=False, sanitize=False)
            else:
                mol = Chem.MolFromPDBBlock(text, removeHs=False, sanitize=False)
            if mol is not None and mol.GetNumAtoms() == system.n_atoms:
                try:
                    Chem.SanitizeMol(mol)
                except Exception:  # noqa: BLE001 - keep RDKit's unsanitized molecule
                    mol.UpdatePropertyCache(strict=False)
                if system.ss is not None:
                    for atom, code in zip(mol.GetAtoms(), system.ss.tolist()):
                        atom.SetIntProp(SS_PROP, int(code))
                for atom, resname in zip(mol.GetAtoms(), system.resnames):
                    if len(resname) == 4:  # RDKit reads three letters only
                        atom.GetPDBResidueInfo().SetResidueName(resname)
                return mol, notes
        return to_rdkit(system, frames.read(0)), notes

    def open_trajectory(self, topology, trajectory=None, frame=0):
        """API entry: a structure file, optionally with a trajectory from a reader."""
        mw = self.mw
        topology = os.path.abspath(topology)
        trajectory = os.path.abspath(trajectory) if trajectory else None
        if trajectory and api.reader_for(mw, trajectory) is None:
            self._error(
                f"No reader is registered for {os.path.basename(trajectory)}. "
                "Install or enable the plugin that reads this format."
            )
            return False
        for p in (topology, trajectory):
            if p and not os.path.isfile(p):
                self._error(f"File not found:\n{p}")
                return False
        try:
            peek = formats.peek(topology)
        except Exception as exc:  # noqa: BLE001 - shown to the user
            self._error(f"Cannot open {os.path.basename(topology)}: {exc}")
            return False
        large = peek.n_atoms > int(self.values["switch_threshold"])
        use_fast = self.fast_active() or (large and self.decide_switch(peek.n_atoms))
        if not host.check_unsaved(mw):
            return False
        if not self._open_session(
            topology, use_fast, declined=large and not use_fast, trajectory=trajectory
        ):
            return False
        if 0 < int(frame) < self.session.n_frames:
            self.show_frame(int(frame), commit=True)
        return True

    def _read_files(self, path, trajectory=None):
        if not trajectory:
            return formats.open_structure(path)
        opener = api.reader_for(self.mw, trajectory)
        if opener is None:
            raise formats.FormatError(
                f"no reader is registered for {os.path.basename(trajectory)}"
            )
        return formats.open_with_trajectory(path, trajectory, opener)

    def _open_session(self, path, use_fast, declined, trajectory=None):
        """Read the files and show them; False (after telling the user) on failure."""
        from PySide6.QtCore import Qt
        from PySide6.QtWidgets import QApplication

        mw = self.mw
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            started = time.perf_counter()
            system, frames = self._read_files(path, trajectory)
            mode = (
                MODE_VIEW_ONLY
                if (use_fast and system.n_atoms > int(self.values["host_link_limit"]))
                else MODE_HYBRID
            )
            session = Session(
                system,
                frames,
                mode,
                path=path,
                trajectory_path=trajectory,
                whole=self.values["whole_molecules"],
                compact=self.values["compact_cell"],
            )
            if mode == MODE_HYBRID:
                # From the session's frame, so a repaired (whole) frame 0 matches.
                session.mol = self._session_molecule(system, session.positions(0))
        except Exception as exc:
            QApplication.restoreOverrideCursor()
            name = os.path.basename(trajectory or path)
            logger.exception("Large System Viewer: cannot read %s", trajectory or path)
            self._error(f"Cannot open {name}:\n{exc}")
            return False

        self._loading = True
        try:
            self.pause(commit=False)
            host.clear_document(mw)
            self._close_session(publish=False)
            self._declined = declined
            self.session = session
            mol = session.mol
            api.stamp_molecule(mol, api.describe(session))
            if use_fast and not self.fast_active():
                self._previous_style = host.current_style(mw)
                self._auto_switched = True
                host.set_style(mw, STYLE_NAME)
            if mode == MODE_HYBRID:
                host.load_molecule(mw, mol)
                session.remember_host(_conformer_positions(mol))
            else:
                host.enter_viewer_mode(mw, features=False)
                self._render(
                    self.session.positions(),
                    self.session.box(),
                    reset_camera=True,
                    origin=self.session.origin(),
                    center=self.session.center(),
                )
                host.set_picking_positions(mw, None)
        finally:
            self._loading = False
            QApplication.restoreOverrideCursor()
        host.finish_file(mw, path)
        self._reset_view_later()
        self.show_panel(auto=True)
        self._publish()
        seconds = time.perf_counter() - started
        extra = (
            " (view-only: too large for MoleditPy tools)"
            if mode == MODE_VIEW_ONLY
            else ""
        )
        self.status(
            f"Loaded {self.session.title}: {system.n_atoms} atoms, "
            f"{frames.n_frames} frame(s) in {seconds:.1f} s{extra}"
            f"{formats.load_notes(system)}",
            8000,
        )
        return True

    @staticmethod
    def _session_molecule(system, positions):
        from rdkit import Chem

        from .system import to_rdkit

        first = system.extra.get("rdkit_mol")
        if first is not None:
            mol = Chem.Mol(first)
            if mol.GetNumConformers() > 1:
                conf = Chem.Conformer(mol.GetConformer())
                mol.RemoveAllConformers()
                mol.AddConformer(conf, assignId=True)
            return mol
        return to_rdkit(system, positions)

    @staticmethod
    def _later(fn, delay_ms=0):
        try:
            from PySide6.QtCore import QTimer

            QTimer.singleShot(delay_ms, fn)
        except ImportError:
            pass

    def _reset_view_later(self):
        try:
            from PySide6.QtCore import QTimer

            QTimer.singleShot(50, lambda: host.reset_view(self.mw))
        except ImportError:
            pass

    def _error(self, text):
        try:
            from PySide6.QtWidgets import QMessageBox

            QMessageBox.warning(self.mw, "Large System Viewer", text)
        except Exception:
            logger.exception("Large System Viewer: %s", text)

    # ------------------------------------------------------------- panel

    def show_panel(self, auto=False):
        """Open the settings. Automatic openings follow the auto_open_panel setting."""
        from .panel import panel_visible, show_panel

        if auto and not self.values.get("auto_open_panel", True):
            self._sync_panel()
            return
        if auto and panel_visible(self):
            self._sync_panel()
            return
        show_panel(self)
        self._sync_panel()

    def _move_panel(self):
        """Reopen visible settings in the container chosen by panel_mode."""
        from .panel import panel_visible

        if panel_visible(self):
            self.show_panel()

    # ------------------------------------------------------- persistence

    def state(self):
        s = self.session
        if s is None or not s.path:
            return {}
        # While playing, the host molecule still holds the last settled frame.
        frame = s.index if getattr(s, "mol", None) is None else s.committed_index
        state = {
            "path": s.path,
            "frame": int(frame),
            "representation": self.values["representation"],
        }
        trajectory = getattr(s, "trajectory_path", None)
        if trajectory:
            state["trajectory"] = trajectory
        if getattr(s, "selections", None):
            state["selections"] = [
                selection.saved() for selection in s.selections.values()
            ]
        return state

    def restore(self, data):
        """Project load handler.

        MoleditPy calls load handlers before it sets the project's molecule, so the
        state is kept until that molecule arrives (on_new_molecule) and dropped once
        the load has finished.
        """
        if not isinstance(data, dict) or not isinstance(data.get("path"), str):
            return
        self._pending_restore = data
        self._later(self._drop_pending_restore)

    def _drop_pending_restore(self):
        """After the project load: a saved view-only session brings no molecule."""
        pending, self._pending_restore = self._pending_restore, None
        if pending is not None and host.current_molecule(self.mw) is None:
            self._restore_view_only(pending)

    def _restore_view_only(self, data):
        """Reopen the files of a project saved while they were shown view-only."""
        found = self._restore_files(data) or self._restore_files(
            self._beside_project(data) or {}
        )
        if found is None:
            return False
        path, trajectory = found
        if trajectory and api.reader_for(self.mw, trajectory) is None:
            self._no_reader(trajectory, saved_frame=False)
            return False
        project = self._project_path()
        if not self._open_session(path, True, declined=False, trajectory=trajectory):
            return False
        representation = data.get("representation")
        changed = isinstance(representation, str) and representation in dict(
            settings.REPRESENTATIONS
        )
        if changed:
            self.values["representation"] = representation
        if self._restore_selections(data) or changed:
            self.refresh()
        frame = data.get("frame", 0)
        if isinstance(frame, int) and 0 < frame < self.session.n_frames:
            self.show_frame(frame, commit=True)
        if project:  # the project, not the structure file, is the open document
            host.finish_file(self.mw, project)
        return True

    @staticmethod
    def _restore_files(data):
        """(structure, trajectory) of a saved state when they exist, else None."""
        path = data.get("path")
        if not isinstance(path, str):
            return None
        trajectory = data.get("trajectory")
        if not isinstance(trajectory, str):
            trajectory = None
        if not os.path.isfile(path) or (trajectory and not os.path.isfile(trajectory)):
            return None
        return path, trajectory

    def _project_path(self):
        project = getattr(
            getattr(self.mw, "init_manager", None), "current_file_path", None
        )
        return project if isinstance(project, str) and project else None

    def _beside_project(self, data):
        """The saved state with its files moved into the loaded project's folder."""
        project = self._project_path()
        if project is None or not isinstance(data.get("path"), str):
            return None
        folder = os.path.dirname(os.path.abspath(project))
        moved = dict(data, path=os.path.join(folder, os.path.basename(data["path"])))
        trajectory = data.get("trajectory")
        if isinstance(trajectory, str):
            moved["trajectory"] = os.path.join(folder, os.path.basename(trajectory))
        return moved

    def _no_reader(self, trajectory, saved_frame=True):
        name = os.path.basename(trajectory)
        shown = (
            "the saved frame is shown without playback"
            if saved_frame
            else "it was not reopened"
        )
        self._later(
            lambda: self.status(
                f"{name} needs a plugin that reads it (for example MD Trajectory "
                f"Viewer); {shown}.",
                10000,
            )
        )

    def _apply_restore(self, data, mol, beside_project=False):
        """Reattach a file session when the files exist and the atom count matches.

        Files missing at their saved paths are looked for again beside the project
        once the host knows the project's path (the folder may have been moved).
        """
        found = self._restore_files(data)
        if found is None:
            if not beside_project:
                self._later(lambda: self._restore_beside_project(data, mol))
            return False
        path, trajectory = found
        if trajectory and api.reader_for(self.mw, trajectory) is None:
            self._no_reader(trajectory)
            return False
        try:
            system, frames = self._read_files(path, trajectory)
        except Exception:
            logger.warning("Large System Viewer: cannot reopen %s", path, exc_info=True)
            return False
        if system.n_atoms != mol.GetNumAtoms():
            frames.close()
            return False
        self._close_session(publish=False)
        self.session = Session(
            system,
            frames,
            MODE_HYBRID,
            path=path,
            mol=mol,
            trajectory_path=trajectory,
            whole=self.values["whole_molecules"],
            compact=self.values["compact_cell"],
        )
        frame = data.get("frame", 0)
        if isinstance(frame, int) and 0 <= frame < frames.n_frames:
            self.session.index = frame
            self.session.committed_index = frame
        rep = data.get("representation")
        if isinstance(rep, str) and rep in dict(settings.REPRESENTATIONS):
            self.values["representation"] = rep
        self._restore_selections(data)
        if self._match_saved_frame(mol):
            self.session.remember_host(_conformer_positions(mol))
            # A project saved with another compact_cell follows the setting.
            self._later(self._apply_saved_compact)
        else:
            self.session.detached = True
        self._later(self._sync_panel)
        self._later(self._publish)
        return True

    def _match_saved_frame(self, mol):
        """Find the settings a project's coordinates were saved with.

        False when none gives them (edited), with the current settings back in place.
        """
        s = self.session
        whole, compact = self.values["whole_molecules"], self.values["compact_cell"]
        for other_compact in (compact, not compact):
            s.set_compact(other_compact)
            # Compact frames are whole in any case, so whole_molecules counts only
            # without it: a project saved with it off holds the split frame.
            for other_whole in (whole,) if other_compact else (whole, False):
                s.set_whole(other_whole)
                if s.host_matches_commit(mol):
                    return True
        s.set_whole(whole)
        s.set_compact(compact)
        return False

    def _apply_saved_compact(self):
        s = self.session
        if s is None or not s.path or s.detached:
            return
        if s.set_compact(self.values["compact_cell"]):
            self.show_frame(s.index, commit=True)

    def _restore_selections(self, data):
        records = data.get("selections")
        if not isinstance(records, list):
            return False
        for record in records:
            if not isinstance(record, dict):
                continue
            label = record.get("label")
            expression = record.get("expression")
            if not isinstance(label, str) or not isinstance(expression, str):
                continue
            try:
                selection = selections.compile_selection(
                    self.session.system, expression, label
                )
            except ValueError as exc:
                logger.warning(
                    "Large System Viewer: skipped saved selection %r: %s", label, exc
                )
                continue
            representation = record.get("representation")
            if isinstance(representation, str) and representation in dict(
                settings.SELECTION_REPRESENTATIONS
            ):
                selection.representation = representation
            selection.visible = record.get("visible") is not False
            opacity = record.get("opacity", 100)
            if type(opacity) is int:
                selection.opacity = max(1, min(100, opacity))
            selection.color = selections.normalized_color(record.get("color"))
            self.named_selections[label] = selection
        return bool(self.named_selections)

    def _restore_beside_project(self, data, mol):
        """Second try of a restore, with the files in the loaded project's folder."""
        if host.current_molecule(self.mw) is not mol:
            return
        s = self.session
        if s is not None and s.mol is mol and s.path:
            return
        moved = self._beside_project(data)
        if moved is not None and self._apply_restore(moved, mol, beside_project=True):
            self.refresh()
            self.status(f"Reopened {self.session.title} from the project's folder.")

    def shutdown(self):
        from .panel import close_panel

        self.pause(commit=False)
        self._close_session()
        if self.hub is not None:
            self.hub._detach()
        close_panel(self)
        if self.toolbar is not None:
            try:
                self.mw.removeToolBar(self.toolbar)
                self.toolbar.deleteLater()
            except RuntimeError:
                pass
            self.toolbar = None
        host.uninstall_molecule_hook(self.mw)
        host.uninstall_export_guard(self.mw)
