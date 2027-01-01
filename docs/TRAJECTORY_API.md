# Trajectory API (version 1)

The Large System Viewer (LSV) exposes a small API so that any MoleditPy plugin, ours
or a third party's, can

- **add trajectory formats**: register a reader for an extension (`.xtc`, `.nc`, ...);
  LSV then draws, plays, exports GIFs and saves the files in projects;
- **open files**: show a structure file with a trajectory, at a chosen frame;
- **follow what is open**: read the structure and trajectory paths, the frame and its
  time, and be told when they change;
- **colour the ribbon by values**: show a number per residue, such as a fluctuation, in
  the 3D view with its colour scale.

The API needs LSV 0.6.0 or later, and is stable from LSV 1.0.0 (see
[Versioning and compatibility](#8-versioning-and-compatibility)). The MD Trajectory Viewer plugin (XTC, TRR and DCD)
uses only what is described here and is a complete worked example.

## Contents

1. [Design rules](#1-design-rules)
2. [Finding the API](#2-finding-the-api)
3. [Adding a trajectory reader](#3-adding-a-trajectory-reader)
4. [Opening files](#4-opening-files)
5. [Following what is open](#5-following-what-is-open)
6. [The `moleditpy_trajectory` molecule property](#6-the-moleditpy_trajectory-molecule-property)
7. [Projects](#7-projects)
8. [Versioning and compatibility](#8-versioning-and-compatibility)
9. [Complete examples](#9-complete-examples)
10. [Testing your plugin](#10-testing-your-plugin)
11. [Colouring the ribbon by values](#11-colouring-the-ribbon-by-values)

## 1. Design rules

- **No imports.** The API is two attributes on MoleditPy's main window. Plugins are
  loaded from folders whose package names are not guaranteed, so never
  `import large_system_viewer`; use `getattr` on the main window.
- **Either side may load first.** The reader table is a plain `dict` that whoever comes
  first creates. The hub (`moleditpy_trajectory`) exists once LSV has initialised;
  look it up when you need it, not in `initialize()`.
- **Plain data.** Readers return numpy arrays in Angstrom; the hub returns plain
  dicts that can be stored as JSON.
- **Nothing raises across the boundary.** `open()` reports problems to the user and
  returns `False`; a failing subscriber is logged and the others are still called.

## 2. Finding the API

| Attribute on the main window | Type | Created by |
|---|---|---|
| `moleditpy_trajectory_readers` | `dict[str, reader]` | the first plugin that needs it |
| `moleditpy_trajectory` | `TrajectoryHub` | LSV, in `initialize()` |

```python
mw = context.get_main_window()
hub = getattr(mw, "moleditpy_trajectory", None)
if hub is None or getattr(hub, "api_version", 0) < 1:
    ...  # LSV is missing, disabled or older than 0.6.0
```

## 3. Adding a trajectory reader

### 3.1 Registering

```python
def initialize(context):
    mw = context.get_main_window()
    readers = getattr(mw, "moleditpy_trajectory_readers", None)
    if not isinstance(readers, dict):
        readers = {}
        setattr(mw, "moleditpy_trajectory_readers", readers)
    readers[".xtc"] = open_xtc  # lower case, with the dot
```

A reader is any callable `reader(path: str, n_atoms: int) -> FrameSource`. `n_atoms`
is the atom count of the structure file the trajectory is shown with. Raise an
exception (any type; `ValueError` reads best) with a short, user-facing message when
the file cannot be read or its atom count differs; LSV shows the message.

Registering the same extension again replaces the earlier reader (last one wins).
Register again in every `initialize()` call: MoleditPy re-runs it when plugins are
reloaded.

### 3.2 The frame source

| Member | Required | Meaning |
|---|---|---|
| `n_frames: int` | yes | number of frames, at least 1 |
| `n_atoms: int` | yes | atoms per frame; must equal the structure's |
| `read_frame(i) -> (positions, box)` | yes | 0-based frame `i` |
| `default_box` | no | 3x3 cell used for frames whose `box` is None |
| `title(i) -> str` | no | shown in the status bar, e.g. `"t= 10.000 ps step 5000"` |
| `time(i) -> float or None` | no | frame time in **ps**; reported as `time_ps` |
| `close()` | no | release file handles; called when the session closes |

- `positions`: array-like `[n_atoms, 3]` in **Angstrom** (convert nm by x10). Any
  float dtype; LSV converts to contiguous float32. A wrong shape is an error.
- `box`: 3x3 matrix whose **rows are the cell vectors** in Angstrom, or None. When
  neither the frame nor `default_box` gives a cell, the structure file's cell is used.
- Return coordinates as the file stores them, wrapped or not: LSV repairs molecules
  split by the box along the structure's bonds (the `whole_molecules` setting).
- What LSV shows, and writes into the host molecule, may differ from the file by whole box
  vectors per molecule (`whole_molecules`, and `compact_cell` since LSV 1.4.0). An analysis
  should read the files named by `current()`, not the coordinates of the host molecule.
- Frames are read on demand (LSV caches the last 8). Read lazily: index frame offsets
  when the reader is created and seek on `read_frame`, so files larger than memory work.
- `read_frame` is called on the GUI thread; aim for well under 100 ms per frame on
  typical systems.
- Another plugin may call your reader for a frame source of its own, for example to
  analyse the open trajectory in a worker thread. Keep no state shared between sources.

### 3.3 Minimal reader

```python
import numpy as np


class NpyFrames:
    """A .npy file holding float32 [n_frames, n_atoms, 3] in Angstrom."""

    def __init__(self, path, n_atoms):
        self.data = np.load(path, mmap_mode="r")
        if self.data.ndim != 3 or self.data.shape[1:] != (n_atoms, 3):
            raise ValueError(f"expected [frames, {n_atoms}, 3], got {self.data.shape}")
        self.n_frames, self.n_atoms = self.data.shape[:2]
        self.default_box = None

    def read_frame(self, index):
        return self.data[index], None

    def close(self):
        self.data = None


def open_npy(path, n_atoms):
    return NpyFrames(path, n_atoms)
```

## 4. Opening files

```python
hub = getattr(mw, "moleditpy_trajectory", None)
ok = hub.open("/data/conf.gro", "/data/traj.xtc", frame=0)
```

`open(topology, trajectory=None, frame=0) -> bool`

- `topology`: a structure file LSV reads: `.gro`, `.pdb`/`.ent`, `.xyz`, `.sdf`.
  It provides elements, names, residues, bonds and (as a fallback) the cell.
- `trajectory`: a file whose extension has a registered reader, or None to play the
  frames of the structure file itself.
- `frame`: 0-based frame to show after opening (ignored when out of range).

It behaves like opening a file from the menu: it asks about unsaved changes and, for a
large structure, whether to use the Fast style, then replaces the current document.
It returns `True` when the files are shown and `False` when the user cancelled or the
files could not be read (the user has already been told why).

`hub.trajectory_extensions()` lists the extensions that currently have a reader, e.g.
`[".dcd", ".trr", ".xtc"]`, handy for a file dialog filter.

## 5. Following what is open

### 5.1 `current()`

```python
info = hub.current()  # None when no file is open
```

| Key | Type | Meaning |
|---|---|---|
| `api_version` | int | 1 |
| `source` | str | `"large_system_viewer"` |
| `topology` | str | absolute path of the structure file |
| `trajectory` | str or None | absolute path of the trajectory, None when the structure file holds the frames |
| `n_atoms` | int | atoms per frame |
| `n_frames` | int | frames |
| `frame` | int | 0-based frame shown |
| `time_ps` | float or None | that frame's time when the reader or the title of the structure file's frame gives one |
| `mode` | str | `"hybrid"`: the host molecule holds the frame; `"view_only"`: too large for the host molecule (the molecule is empty) |
| `detached` | bool | True once the user edited the coordinates in MoleditPy: the molecule no longer follows the trajectory and `frame` is the last frame it held (added in LSV 0.6.1; read it with `info.get("detached", False)`) |

`current()` is None while nothing is open and for structures that did not come from a
file (for example conformers of a molecule drawn in the editor).

### 5.2 `subscribe()`

```python
def on_trajectory(info):  # info is current(), or None
    ...


hub.subscribe(on_trajectory)
hub.unsubscribe(on_trajectory)
```

Callbacks run on the GUI thread:

- when a file session opens (once, after the first frame is shown),
- when a frame is **committed**: playback paused, a step button, the slider released,
  `open(..., frame=n)`,
- when the user edits the coordinates in 3D, with `detached` set to True; playback
  stops and the edit is kept,
- with `None` when the session closes (new document, another file opened by the host).

They are **not** called for every frame while playing; call `current()` if you need
the live frame. Keep callbacks quick; start long analyses on a timer or a worker.
A subscription survives an LSV plugin reload. A reload replaces the hub object, so look
it up with `getattr(mw, "moleditpy_trajectory", None)` when you need it rather than
keeping the old one; the old hub reports nothing. Unsubscribe when your own window
closes.

## 6. The `moleditpy_trajectory` molecule property

In hybrid mode the host molecule carries the same dict as JSON, updated on every
commit:

```python
import json

mol = context.current_molecule
if mol is not None and mol.HasProp("moleditpy_trajectory"):
    info = json.loads(mol.GetProp("moleditpy_trajectory"))
```

This suits code that only sees a molecule. It describes where the molecule came from,
so a copy made earlier keeps the frame it was copied at. Prefer the hub for live state.

## 7. Projects

A project (`.pmeprj`) saved while a trajectory is open stores the structure path, the
trajectory path, the frame and the representation. On load LSV reopens the trajectory
through the reader registered for its extension:

- Paths are stored as absolute paths. When the files are not there any more, LSV looks
  for files with the same names in the project's own folder, so a project folder that
  was moved or copied to another computer still finds its trajectory.
- A project saved while the files were shown view-only holds no molecule; the files
  are opened again after the project has loaded.
- A project saved after the coordinates were edited reloads with the edited molecule,
  `detached`.
- Without a reader for the trajectory's extension the structure loads alone, and the
  status bar says which plugin is missing.

## 8. Versioning and compatibility

- `api_version` is 1. Within version 1 only **additions** are made: new optional
  frame-source members, new keys in `current()`, new hub methods. Ignore keys you do
  not know.
- A change that would break version 1 code (renaming or removing a member, changing
  units or meanings) raises `api_version` to 2, and LSV keeps version 1 behaviour
  where it can.
- Check `getattr(hub, "api_version", 0) >= 1` before use and degrade gracefully when
  LSV is not installed: say that the Large System Viewer 0.6.0 or later is needed.
- Members whose names start with `_` are internal to LSV and may change at any time.

From LSV 1.0.0, version 1 is stable, and LSV's own version follows it:

| LSV release | What may change in the API |
| --- | --- |
| Patch (1.0.x) | Nothing; fixes only |
| Minor (1.x.0) | Additions only, as listed above |
| Major (2.0.0) | Required to remove or change anything in version 1 |

Everything this document describes is covered:
- the two main-window attributes;
- the frame source contract;
- the hub's public members;
- the keys and meanings of `TrajectoryInfo`, which is also the JSON in the molecule
  property;
- when subscribers are called.

## 9. Complete examples

### 9.1 A reader plugin (single file)

```python
"""Plays .npy coordinate stacks in the Large System Viewer."""

PLUGIN_NAME = "NPY Trajectory Reader"
PLUGIN_VERSION = "0.1.0"
PLUGIN_AUTHOR = "You"
PLUGIN_DESCRIPTION = (
    "Reads float32 [frames, atoms, 3] .npy files for the Large System Viewer."
)

import os

import numpy as np


class NpyFrames: ...  # as in 3.3


def open_npy(path, n_atoms):
    return NpyFrames(path, n_atoms)


def initialize(context):
    mw = context.get_main_window()
    readers = getattr(mw, "moleditpy_trajectory_readers", None)
    if not isinstance(readers, dict):
        readers = {}
        setattr(mw, "moleditpy_trajectory_readers", readers)
    readers[".npy"] = open_npy

    def open_dialog(*_args):
        from PySide6.QtWidgets import QFileDialog, QMessageBox

        hub = getattr(mw, "moleditpy_trajectory", None)
        if hub is None or getattr(hub, "api_version", 0) < 1:
            QMessageBox.warning(
                mw, PLUGIN_NAME, "Needs the Large System Viewer 0.6.0+."
            )
            return
        topo, _ = QFileDialog.getOpenFileName(
            mw, "Structure", "", "GRO/PDB (*.gro *.pdb)"
        )
        if not topo:
            return
        traj, _ = QFileDialog.getOpenFileName(
            mw, "Trajectory", os.path.dirname(topo), "NumPy (*.npy)"
        )
        if traj:
            hub.open(topo, traj)

    context.add_menu_action("File/Import/NPY Trajectory...", open_dialog)
```

### 9.2 An analysis plugin following the open trajectory

```python
def initialize(context):
    mw = context.get_main_window()
    state = {"hub": None}

    def on_trajectory(info):
        if info is None:
            label.setText("No trajectory open")
        else:
            label.setText(
                f"{os.path.basename(info['trajectory'] or info['topology'])}: "
                f"frame {info['frame'] + 1}/{info['n_frames']}"
            )

    def show(*_args):
        hub = getattr(mw, "moleditpy_trajectory", None)
        if hub is None:
            return
        if state["hub"] is not hub:  # first use, or LSV was reloaded
            hub.subscribe(on_trajectory)
            state["hub"] = hub
        on_trajectory(hub.current())
        ...  # show your window

    context.add_menu_action("Analysis/My Trajectory Tool...", show)
```

The paths in `info` are ordinary files: an analysis can open them with its own code
(the Trajectory Analysis plugin, MDAnalysis, mdtraj) independently of what LSV shows.

## 10. Testing your plugin

The API is duck-typed, so tests need neither LSV nor Qt:

- **Readers**: call your reader directly and check `n_frames`, `n_atoms`, shapes,
  units (Angstrom), boxes (rows are vectors) and that a wrong `n_atoms` raises.
- **Consumers**: put a fake hub on a `SimpleNamespace` main window:

```python
from types import SimpleNamespace


class FakeHub:
    api_version = 1

    def __init__(self):
        self.subs, self.info = [], None

    def current(self):
        return self.info

    def subscribe(self, cb):
        self.subs.append(cb)

    def unsubscribe(self, cb):
        self.subs.remove(cb)

    def open(self, topology, trajectory=None, frame=0):
        return True

    def trajectory_extensions(self):
        return [".xtc"]


mw = SimpleNamespace(moleditpy_trajectory=FakeHub(), moleditpy_trajectory_readers={})
```

LSV's own contract tests are in `tests/test_trajectory_api.py`.

## 11. Colouring the ribbon by values

Added in LSV 1.3.0. `api_version` stays 1, so look for the method:

```python
hub = getattr(mw, "moleditpy_trajectory", None)
show = getattr(hub, "set_ribbon_values", None)
if not callable(show):
    ...  # LSV is missing or older than 1.3.0
elif show(values, "RMSF", "Å"):
    ...  # the ribbon now has these colours
```

`set_ribbon_values(values, label, unit="", minimum=None, maximum=None) -> bool`

- `values`: one number per atom of the open structure (`current()["n_atoms"]`), in the
  order of the structure file. `None` or NaN means no value. A residue takes the value of
  its CA atom; for values per residue, give the CA atom of each residue its value and
  leave the other atoms `None`.
- `label` and `unit`: the title of the colour scale, for example `RMSF (Å)`.
- `minimum` and `maximum`: the ends of the scale, in the unit of the values. An end that
  is None is the smallest or largest value of a CA atom. The user can change the range in
  the Ribbon tab.

The call switches to the Large System (Fast) style and to a ribbon representation if
needed. The colours go from blue through light gray to orange, and the scale is drawn in
the 3D view, so GIFs and images contain it. Residues without a value are dark gray, and
the scale then shows that colour as "no value". When values lie outside the range, the
label of that end has a "≤" or "≥".

It returns `False` and changes nothing when no file is open, the number of values differs
from the number of atoms, no CA atom has a value, or the range is empty. The status bar
says why.

The values belong to the open files. They are dropped when other files are opened or the
document is closed, and are not stored in projects or settings. They stay when the frame
changes. Compare the paths in `current()` with the files your values come from before the
call: LSV can only check the number of atoms.

`clear_ribbon_values()` removes the values; the ribbon goes back to the colours it had
before.
