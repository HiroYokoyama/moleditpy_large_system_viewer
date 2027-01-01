"""Trajectory API, version 1 (see docs/TRAJECTORY_API.md).

The API is two attributes on MoleditPy's main window, so other plugins use it with
``getattr`` and import nothing from this package, and either side may load first:

``mw.moleditpy_trajectory_readers``
    ``dict`` of lower-case extension (".xtc") -> ``open(path, n_atoms)`` returning a
    ``FrameSource``.  Reader plugins add entries with ``register_reader``-style code;
    the viewer looks them up when a trajectory is opened or a project is restored.

``mw.moleditpy_trajectory``
    A ``TrajectoryHub``: what is open (``current()``), opening files (``open()``) and
    change notification (``subscribe()``).

Everything else in this module is internal to the Large System Viewer.
"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Callable
from typing import Protocol, TypedDict

logger = logging.getLogger(__name__)

API_VERSION = 1
READERS_ATTR = "moleditpy_trajectory_readers"
HUB_ATTR = "moleditpy_trajectory"
MOL_PROP = "moleditpy_trajectory"
SOURCE = "large_system_viewer"


# ------------------------------------------------------------------ contracts


class FrameSource(Protocol):
    """What a reader returns.  Only the first three members are required.

    ``read_frame(i)`` returns ``(positions, box)``: positions are ``[n_atoms, 3]``
    in Angstrom (any float dtype), box is a 3x3 matrix whose rows are the cell
    vectors in Angstrom, or None.
    """

    n_frames: int
    n_atoms: int

    def read_frame(self, index: int): ...

    # Optional:
    # default_box: 3x3 matrix or None -- cell for frames that carry none
    # def title(self, index: int) -> str -- shown in the status bar
    # def time(self, index: int) -> Optional[float] -- frame time in ps
    # def close(self) -> None -- release the file


Reader = Callable[[str, int], FrameSource]


class TrajectoryInfo(TypedDict):
    """``TrajectoryHub.current()``; also the JSON in the molecule property."""

    api_version: int  # 1
    source: str  # "large_system_viewer"
    topology: str  # absolute path of the structure file (.gro, .pdb, ...)
    trajectory: str | None  # absolute path of the coordinate file, or None
    n_atoms: int
    n_frames: int
    frame: int  # 0-based frame shown (last committed)
    time_ps: float | None  # the frame's time when the file records one
    mode: str  # "hybrid" (host molecule holds the frame) or "view_only"
    # True once the coordinates were edited in MoleditPy: the molecule no longer
    # follows the trajectory, and ``frame`` is the last frame it held.
    detached: bool


Subscriber = Callable[[TrajectoryInfo | None], None]


# ------------------------------------------------------------------ readers


def readers(mw) -> dict:
    """The shared reader dict on the main window, created when missing."""
    table = getattr(mw, READERS_ATTR, None)
    if not isinstance(table, dict):
        table = {}
        setattr(mw, READERS_ATTR, table)
    return table


def normalize_extension(extension: str) -> str:
    ext = extension.strip().lower()
    return ext if ext.startswith(".") else "." + ext


def register_reader(mw, extension: str, reader: Reader) -> None:
    """Register ``reader(path, n_atoms)`` for an extension such as ".xtc"."""
    readers(mw)[normalize_extension(extension)] = reader


def reader_for(mw, path: str) -> Reader | None:
    """The registered reader for a path's extension, or None."""
    table = getattr(mw, READERS_ATTR, None)
    if not isinstance(table, dict):
        return None
    reader = table.get(os.path.splitext(path)[1].lower())
    return reader if callable(reader) else None


# ---------------------------------------------------------------------- hub


class TrajectoryHub:
    """``mw.moleditpy_trajectory``.

    Public: ``api_version``, ``current()``, ``open()``, ``trajectory_extensions()``,
    ``subscribe()``, ``unsubscribe()``, ``set_ribbon_values()``,
    ``clear_ribbon_values()``.  Subscribers are called with ``current()``
    when a file session opens or closes, when a frame is committed (playback
    paused, a step, the slider released) and when the molecule is edited away from
    the trajectory -- never for every frame while playing.
    """

    api_version = API_VERSION

    def __init__(self, controller):
        self._controller = controller
        self._subscribers: list = []

    # ---- public

    def current(self) -> TrajectoryInfo | None:
        """The open file session, or None (nothing open, or not from a file)."""
        if self._controller is None:
            return None
        return describe(self._controller.session)

    def open(self, topology: str, trajectory: str | None = None, frame: int = 0):
        """Open a structure file and, optionally, a trajectory from a registered reader.

        Returns True when the files are shown.  Problems are reported to the user;
        nothing is raised.
        """
        if self._controller is None:
            return False
        return bool(self._controller.open_trajectory(topology, trajectory, frame=frame))

    def trajectory_extensions(self) -> list:
        """Extensions that have a registered reader, e.g. [".dcd", ".trr", ".xtc"]."""
        if self._controller is None:
            return []
        table = getattr(self._controller.mw, READERS_ATTR, None)
        return sorted(table) if isinstance(table, dict) else []

    def set_ribbon_values(
        self, values, label: str, unit: str = "", minimum=None, maximum=None
    ) -> bool:
        """Colour the ribbon of the open structure by values (since 1.3.0).

        ``values`` has one number per atom of ``current()``, None or NaN where there is
        none; a residue takes the value of its CA atom.  ``minimum`` and ``maximum`` are
        the ends of the colour scale, None for the smallest and the largest value.
        Returns True when the values are shown.  Otherwise the status bar says why, and
        nothing is raised.
        """
        if self._controller is None:
            return False
        try:
            self._controller.set_ribbon_values(values, label, unit, minimum, maximum)
        except (TypeError, ValueError) as exc:
            logger.warning("Large System Viewer: ribbon values refused: %s", exc)
            self._controller.status(f"The values cannot be shown: {exc}.", 8000)
            return False
        except Exception:
            logger.exception("Large System Viewer: showing ribbon values failed")
            return False
        return True

    def clear_ribbon_values(self) -> None:
        """Remove the values; the ribbon goes back to the colours it had before."""
        if self._controller is not None:
            try:
                self._controller.clear_ribbon_values()
            except Exception:
                logger.exception("Large System Viewer: removing ribbon values failed")

    def subscribe(self, callback: Subscriber) -> None:
        if callable(callback) and callback not in self._subscribers:
            self._subscribers.append(callback)

    def unsubscribe(self, callback: Subscriber) -> None:
        if callback in self._subscribers:
            self._subscribers.remove(callback)

    # ---- internal (Large System Viewer only)

    def _publish(self) -> None:
        info = self.current()
        for callback in list(self._subscribers):
            try:
                callback(info)
            except Exception:
                logger.exception("Large System Viewer: a trajectory subscriber failed")

    def _detach(self) -> None:
        self._controller = None


def install(mw, controller) -> TrajectoryHub:
    """Attach a hub for this controller; a reloaded plugin keeps the subscribers."""
    hub = TrajectoryHub(controller)
    previous = getattr(mw, HUB_ATTR, None)
    if isinstance(previous, TrajectoryHub) or hasattr(previous, "_subscribers"):
        hub._subscribers = list(previous._subscribers)
        previous._detach()
    setattr(mw, HUB_ATTR, hub)
    readers(mw)
    return hub


# ------------------------------------------------------------------ helpers


def describe(session) -> TrajectoryInfo | None:
    """TrajectoryInfo for a session, or None when it did not come from a file."""
    if session is None or not session.path:
        return None
    index = int(session.index)
    trajectory = session.trajectory_path
    return TrajectoryInfo(
        api_version=API_VERSION,
        source=SOURCE,
        topology=os.path.abspath(session.path),
        trajectory=os.path.abspath(trajectory) if trajectory else None,
        n_atoms=int(session.n_atoms),
        n_frames=int(session.n_frames),
        frame=index,
        time_ps=frame_time(session.frames, index),
        mode=session.mode,
        detached=bool(getattr(session, "detached", False)),
    )


def frame_time(frames, index) -> float | None:
    reader_time = getattr(frames, "time", None)
    if not callable(reader_time):
        return None
    try:
        value = reader_time(index)
    except Exception:
        logger.debug("reading the frame time failed", exc_info=True)
        return None
    return None if value is None else float(value)


def stamp_molecule(mol, info: TrajectoryInfo | None) -> None:
    """Store the info as JSON in the host molecule's ``moleditpy_trajectory``."""
    if mol is None or info is None:
        return
    try:
        mol.SetProp(MOL_PROP, json.dumps(info))
    except Exception:
        logger.debug("cannot store the trajectory property", exc_info=True)
