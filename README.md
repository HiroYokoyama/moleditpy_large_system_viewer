# MoleditPy Large System Viewer

[![CI](https://github.com/HiroYokoyama/moleditpy_large_system_viewer/actions/workflows/test.yml/badge.svg)](https://github.com/HiroYokoyama/moleditpy_large_system_viewer/actions/workflows/test.yml)
[![MoleditPy](https://img.shields.io/badge/MoleditPy->=5.0.0-3577F7)](https://github.com/HiroYokoyama/python_molecular_editor)
[![GitHub tag](https://img.shields.io/github/v/tag/HiroYokoyama/moleditpy_large_system_viewer?label=version)](https://github.com/HiroYokoyama/moleditpy_large_system_viewer/tags)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25158936.svg)](https://doi.org/10.5281/zenodo.25158936)

A **MoleditPy** plugin for large systems: proteins drawn as ribbons, solvated MD boxes of
hundreds of thousands of atoms, and multi-frame PDB / GRO / XYZ / SDF trajectories with
playback, all inside MoleditPy's own 3D view.

Repo: [https://github.com/HiroYokoyama/moleditpy_large_system_viewer](https://github.com/HiroYokoyama/moleditpy_large_system_viewer)

![A solvated protein trajectory (29,685 atoms, 6 frames) in the Fast style with its periodic box](https://raw.githubusercontent.com/HiroYokoyama/moleditpy_large_system_viewer/main/docs/images/solvated_protein.png)

---

## Key Features

- **Large System (Fast) 3D style**: atoms and bonds are drawn by VTK's impostor molecule
  mapper (spheres and cylinders computed on the GPU), so 100,000 atoms open in under a
  second and stay smooth to rotate. It can be chosen from the 3D Style menu for any structure.
- **Ask before switching**: when a structure above the threshold (2,000 atoms by default)
  arrives under another style, the plugin asks whether to switch. Yes is the default, No
  keeps the current style, and "Do not ask again" remembers the answer.
- **Representations**: Ball and Stick, Spacefill, Licorice, Ribbon, Ribbon + Ligands.
- **Ribbon colours**: by secondary structure (helix, sheet and coil colours of your choice),
  rainbow from the N to the C terminus, by chain, or one colour; ribbon and atom opacity.
- **Toolbar**: representation, frame controls and the settings at the bottom (or top) of
  the main window.
- **Trajectories**: multi-model PDB, GRO, multi-frame XYZ and multi-record SDF play with
  first / previous / play / next / last buttons, a slider, frame rate, step and loop.
  PDB, GRO and XYZ frames are read lazily from a memory-mapped file, so long trajectories
  are never loaded whole; SDF records are read into memory when the file opens.
- **Save GIF**: the toolbar and the Frames group write the frames as an animated GIF, with
  the frames per second, a frame step, a transparent background and High Quality (an
  adaptive palette per frame), the same options as ORCA Result Analyzer's GIF export.
- **Linked to MoleditPy**: the paused frame is written into the current molecule, so
  measurement, 3D image export and other plugins work on it. Files above the view-only
  limit (50,000 atoms by default) are shown by the plugin alone.
- **Periodic box**: GRO box lines (triclinic included), PDB `CRYST1`, extended-XYZ
  `Lattice=` cells and the `moleditpy_cell` property other plugins set on a molecule
  are drawn and can be switched off; colour and line width are settings. A
  `moleditpy_cell` record's origin is honoured, so a cell that does not start
  at the coordinate origin is drawn where it belongs.
- **Molecules kept whole**: MD programs write atoms wrapped into the box, splitting the
  molecules on its faces. Frames of a file with a box are repaired along the bonds, so
  no bond is drawn across the box (Box tab, on by default).
- **MoleditPy appearance**: radii, bond colour, CPK colours, lighting and background follow
  MoleditPy's 3D settings, or the plugin's own values when you turn that off.
- **Trajectory API for other plugins**: plugins can add trajectory formats (the
  [MD Trajectory Viewer](https://github.com/HiroYokoyama/moleditpy_md_trajectory_viewer)
  adds GROMACS XTC/TRR and DCD), open a structure with a trajectory, and follow the
  open files and frame. See [API for other plugins](#api-for-other-plugins).
- **Works with the CIF Viewer**: CIF supercells above the threshold are offered the Fast style
  and keep the CIF Viewer's cell overlays.

![The same system as Ribbon + Ligands, rainbow coloured, with water hidden](https://raw.githubusercontent.com/HiroYokoyama/moleditpy_large_system_viewer/main/docs/images/protein_ribbon.png)

![The toolbar at the bottom of the main window](https://raw.githubusercontent.com/HiroYokoyama/moleditpy_large_system_viewer/main/docs/images/toolbar.png)

![Acetate in water (3,302 atoms), 1 ns of the MD System Builder tutorial run, a frame every 50 ps, played in the Fast style and saved with Save GIF](https://raw.githubusercontent.com/HiroYokoyama/moleditpy_large_system_viewer/main/docs/images/water_trajectory.gif)

---

## Usage

1. Open a `.pdb`, `.ent`, `.gro`, `.xyz` or `.sdf` file (File > Open, File > Import, the
   command line or drag and drop). Small single-frame files open exactly as before.
2. For a large structure, answer **Yes** to use the Fast style. The toolbar appears and
   the settings window opens beside the 3D view (both can be turned off).
3. Choose a representation and play the frames from the toolbar. Open the settings from the
   toolbar's **Settings...** button or **Settings > Large System Viewer Settings...**.
4. To leave the Fast style, choose another style from MoleditPy's **3D Style** menu.

![NMR models played as frames](https://raw.githubusercontent.com/HiroYokoyama/moleditpy_large_system_viewer/main/docs/images/nmr_models.png)

### Named selections and camera views

In **Settings > Large System Viewer Settings... > Selections**, enter a selection
expression and press Enter or click **Select**. For example:

```text
resname POPC POPE as Membrane
resname DA DT DG DC as DNA
chain A and resid 10-25 as Region A
water as Solvent
```

Use the residue and atom names from the loaded topology. Values after one selector are
alternatives separated by spaces or commas. `and` combines conditions. The available
selectors are `resname`, `resid`, `name`, `chain`, `element`, `water`, and `all`.
The optional `as` text names the row in the selection list. Click a row to edit its
**Representation**, **Opacity**, and **Color** under **Selection display**. For
example, set the solvent to **Surface**, choose a color, and set **Opacity** to 40%.
**Reset** next to **Color** restores the representation's default coloring.
Choose an explicit representation to customize a group while the system uses
**Ribbon** or **Ribbon + Ligands**. A group made then that has no protein atoms
(water, ligands, ions) starts in the **Ligands (Ribbon + Ligands)** style of the
Appearance tab, so it is visible straight away; groups with protein atoms follow
the ribbon.

Uncheck a row to hide its atoms and check it again to restore its style.
When groups overlap, visible groups retain their atoms and the latest customized
style takes precedence. Reusing a name for a different expression adds a numbered
row. File-backed projects remember the groups and their display settings.

**Surface** is a sampled van der Waals envelope. It is recomputed for each frame and
uses a coarser grid for large boxes. Displays with large surfaces may play more slowly.

Use **View > Along Axis > From +X**, **From +Y**, or **From +Z** to look toward the
current center from the positive axis. **View > Toggle Orthographic Projection** switches
MoleditPy's own Projection Mode setting (Settings > 3D) between Orthographic and
Perspective, so the choice is kept after redraws and saved with your settings.

### Settings

The settings are on tabs, in a separate window or (a setting) the right-hand panel, and
are saved in `settings.json` beside the plugin. The settings tabs have Reset controls. A field
reacts to the mouse wheel only after you click it, so scrolling never changes a value.

![The settings window, Ribbon tab](https://raw.githubusercontent.com/HiroYokoyama/moleditpy_large_system_viewer/main/docs/images/settings_panel.png)

| Tab | Settings |
|---|---|
| Structure | representation, frames per second, step, loop, play back and forth, dynamic bonds and their atom limit |
| Selections | named groups, visibility, representation, opacity, and color |
| Appearance | use MoleditPy appearance settings, ball atom scale, ball bond radius, spacefill scale, licorice radius, colour bonds by atom, bond colour, specular, specular power, show hydrogens, show water, atom opacity, ligand style for Ribbon + Ligands |
| Ribbon | colour by (secondary structure / rainbow / chain / single colour), helix, sheet, coil and single colours, helix/sheet width, coil width, smoothness, opacity |
| Box | show box, colour, line width, keep molecules whole across the box |
| Behaviour | large-structure action (ask / always switch / keep), threshold, restore the previous style for small structures, view-only limit, settings in a window or the right-hand panel, open the settings for a large structure, show the toolbar, toolbar at the bottom or top |

Projects (`.pmeprj`) remember the trajectory file, frame and representation, and reattach
the trajectory on load. Files that are no longer at their saved paths are looked for in
the project's own folder, so a moved project folder keeps its trajectory; a project saved
in view-only mode opens its files again.

---

## Limitations

- Supports MoleditPy installed with pip. The packaged exe/app builds are not supported.
- STL/OBJ export needs real meshes, which the Fast style does not create for atoms and
  bonds; switch to a standard style to export (a pure ribbon exports). 3D image export works.
- Atom labels, aromatic rings and stereo labels are not drawn in the Fast style. Double and
  triple bonds known from an SDF file or the MoleditPy molecule are drawn as parallel
  cylinders; aromatic bonds, and all bonds found by distance, are drawn as single bonds.
- By default bonds come from the structure's first frame (distance test plus PDB `CONECT`), so
  that frame should hold whole molecules (GROMACS `.gro` output does). Later frames
  split by the box are repaired along those bonds; a bond across the box in the first
  frame itself is not found.
- **Dynamic bonds** (Structure tab, off by default) finds the bonds again in every frame of
  a multi-frame file in the Fast style, up to an atom limit (30,000 by default). The
  molecule in MoleditPy keeps the bonds of the file.
- Secondary structure comes from PDB `HELIX`/`SHEET` records; MD output without them is
  drawn as coil. Binary trajectories (XTC, TRR, DCD) need a reader plugin such as the
  MD Trajectory Viewer.
- Editing coordinates in 3D (3D Drag) detaches the structure from its trajectory; reopen
  the file to play it again.

See [DESIGN.md](DESIGN.md) for the design and measurements.

---

## API for other plugins

The Large System Viewer offers a small, import-free API (version 1) on MoleditPy's
main window. Any plugin, including third-party ones, can use it with `getattr`; the
full specification, with complete examples and testing advice, is in
[docs/TRAJECTORY_API.md](docs/TRAJECTORY_API.md).

| Attribute on the main window | What it is for |
|---|---|
| `moleditpy_trajectory_readers` | `dict` of extension -> reader: add trajectory formats |
| `moleditpy_trajectory` | the hub: open files, read what is open, subscribe to changes |

**Add a format.** A reader is `reader(path, n_atoms)` returning an object with
`n_frames`, `n_atoms` and `read_frame(i) -> (positions [n_atoms, 3] in Angstrom, box)`,
where box is a 3x3 matrix of cell vectors (rows) or None. `title(i)`, `time(i)` (ps),
`default_box` and `close()` are optional.

```python
def initialize(context):
    mw = context.get_main_window()
    readers = getattr(mw, "moleditpy_trajectory_readers", None)
    if not isinstance(readers, dict):
        readers = {}
        setattr(mw, "moleditpy_trajectory_readers", readers)
    readers[".npy"] = open_npy  # open_npy(path, n_atoms) -> frame source
```

**Open files.** The structure file (`.gro`, `.pdb`, `.xyz`, `.sdf`) gives the atoms,
residues and bonds; the trajectory gives the coordinates.

```python
hub = getattr(mw, "moleditpy_trajectory", None)
if hub is not None and getattr(hub, "api_version", 0) >= 1:
    hub.open("/data/conf.gro", "/data/traj.xtc", frame=0)  # True when shown
```

**Follow what is open.** `hub.current()` returns None or a dict:

```python
{
    "api_version": 1,
    "source": "large_system_viewer",
    "topology": "/data/conf.gro",
    "trajectory": "/data/traj.xtc",  # None when the structure file holds the frames
    "n_atoms": 3302,
    "n_frames": 21,
    "frame": 4,  # 0-based
    "time_ps": 200.0,  # None when the file records no time
    "mode": "hybrid",  # or "view_only" above the view-only limit
}
```

`hub.subscribe(callback)` calls `callback(info)` when a file opens, when a frame is
committed (paused, stepped, slider released) and with None when it closes, not on
every frame while playing. In hybrid mode the same dict is stored as JSON in the
molecule property `moleditpy_trajectory`. Projects remember the trajectory and reopen
it through its reader.

Within version 1 only additions are made (new optional members and keys); a breaking
change would raise `api_version`. Names starting with `_` are internal.

---

## Installation

1. Ensure MoleditPy (pip) is installed.
2. Install **Large System Viewer** from the [MoleditPy Plugin Explorer](https://hiroyokoyama.github.io/moleditpy-plugins/explorer/?n=Large+System+Viewer),
   or copy the `large_system_viewer/` folder into your plugins directory:
   - **Windows**: `C:\Users\<YourName>\.moleditpy\plugins\`
   - **Linux / macOS**: `~/.moleditpy/plugins/`
3. Restart MoleditPy.

No extra packages are needed: the plugin uses the numpy, RDKit, VTK and PySide6 that
MoleditPy already installs.

---

## Testing

```bash
cd moleditpy_large_system_viewer
python -m pytest tests/ -v
```

The tests run headlessly. `tests/test_api.py` checks the plugin's MoleditPy API use when
the main app repository is checked out beside this one.

---

## License & Disclaimer

Licensed under the GNU Lesser General Public License v3.0 — see [LICENSE](LICENSE) for details.
Provided *as is* without warranty. Please [open an issue](https://github.com/HiroYokoyama/moleditpy_large_system_viewer/issues) if you find a bug.

## Licensing scope

First-party code is LGPL-3.0-or-later. See [LICENSE](LICENSE), [COPYING](COPYING) and [dependency/provenance terms](LICENSING.md). Third-party components retain their own terms.
