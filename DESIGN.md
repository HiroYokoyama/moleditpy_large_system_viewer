# Large System Viewer Design

Status: v1.4.0 (2027-01-01); first written for v0.1.0 (2026-11-26)

A MoleditPy plugin that displays large systems (proteins, solvated MD boxes) and plays
trajectories without the cost of the standard 3D styles. It needs no changes to the host
and no extra pip packages. It supports the pip-installed MoleditPy only; the frozen
exe/app builds are out of scope.

## 1. Background and approach

The host's standard styles expand every atom and bond into real meshes (`glyph()` +
`tube()`). A 9,000-atom water box takes 8.8 s to draw, 25 s to redraw and +1.4 GB of
memory (software GL), and every frame change is a full rebuild.

VTK already ships impostor molecule rendering (`vtkMoleculeMapper` →
`vtkOpenGLMoleculeMapper`, spheres and cylinders drawn in shaders) and protein ribbons
(`vtkProteinRibbonFilter`). The plugin puts these into the host's existing 3D view
(the PyVista plotter).

Measured on an Intel integrated GPU, water box, ball-and-stick, 1280x800:

| Atoms | Build | First draw | Frame update | Rotation frame |
|---|---|---|---|---|
| 9,000 | 0.01 s | 0.02 s | 13 ms | 6 ms |
| 100,000 | 0.17 s | 0.05 s | 50 ms | 11 ms |
| 1,000,000 | 1.5 s | 0.35 s | 313 ms | 48 ms |

A ribbon for a 2,501-atom protein takes 0.03 s. Building an RDKit molecule of 100,000
atoms takes 0.4 s.

Decisions:

- No custom GL and no Rust. Only existing VTK components and numpy.
- The 3D widget is not replaced. The plugin draws into the host's plotter, so 3D image
  export, background and camera keep working.
- Frames are not written into the host molecule while playing. They are committed only
  when playback pauses or the slider is released.

## 2. Layout

```
large_system_viewer/
  __init__.py   metadata, initialize(): openers, drop handler, 3D style, panel, session state
  elements.py   element table: symbol <-> atomic number, covalent radii, element guessing
  formats.py    PDB / GRO / XYZ / SDF readers: frame index and lazy frame reading
  bonds.py      distance-based bond perception (numpy cell grid)
  system.py     System (topology) and conversion to and from RDKit molecules
  render.py     VTK scene: impostor atoms, ribbons, position-only updates
  overlay.py    2D actors over the view: simulation time, colour scale of the ribbon values
  ribbon_values.py  values per residue given by another plugin, their range and colours
  session.py    the displayed system and its frames, committing a frame to the host
  host.py       every touch point with host internals (loading, styles, molecule hook, export guard)
  controller.py routing, style switching, playback, persistence handlers
  panel.py      settings tabs (window or dock), toolbar and the switch question
  wheel_guard.py  value fields take the wheel only when focused (as in ORCA Input Generator Pro)
  settings.py   plugin settings (settings.json)
  api.py        the trajectory API for other plugins (reader table, hub, molecule property)
  pbc.py        keeping molecules whole across the periodic box
  compact.py    compact cell: nearest images around the solute, edges of the Wigner-Seitz cell
```

Dependencies on host internals are confined to `host.py`, so a host refactor has one
place to fix.

## 3. Data flow

### 3.1 Opening files

Handled extensions: `.pdb` `.ent` `.gro` `.xyz` `.sdf`, through `register_file_opener`
(priority 10) and `register_drop_handler` (priority 10).

1. Count the atoms of the first frame and index the frame start offsets of the whole file.
2. Route:
   - Single frame at or below the auto-switch threshold:
     - `.xyz` `.sdf`: call the host's own loader. A drop returns `False` instead, so the
       host keeps its 2D/3D drop behaviour. (The Import menu does not fall back to the host
       when an opener returns `False`, so the opener cannot simply decline.)
     - `.pdb` `.ent`: read with RDKit's PDB parser and hand it to the host's 3D Viewer
       Mode (bond orders come from CONECT records).
     - `.gro`: read with the plugin's reader and hand it to the host.
   - Otherwise (large, or more than one frame): the plugin starts a session. A large file
     first asks whether to use the Fast style (see 3.2). A declined single-frame `.xyz`/`.sdf`
     goes to the host loader without a second question.
3. Session modes:
   - **Hybrid** (atoms at or below the host-link limit): build an RDKit molecule from the
     first frame and hand it to the host's 3D Viewer Mode. Measurement, export and other
     plugins work on the current frame.
   - **View-only** (above the limit): the host molecule stays empty and the plugin draws
     into the plotter directly.

An SDF file is treated as frames only when every record has the same element sequence;
otherwise the host loads it.

### 3.2 Existing structures (style switching)

- `Large System (Fast)` is registered in the Style menu and can be chosen for any structure.
- `MainWindow.set_current_molecule` is wrapped so the atom count is checked no matter how
  the structure arrived (any loader, undo, other plugins through
  `PluginContext.current_molecule`). `draw_molecule_3d` is deliberately not wrapped: the CIF
  Viewer wraps and restores it while its dock is shown, which would drop a second wrapper.
- Above the threshold under another style, the `large_action` setting decides:
  - `ask` (default): a question with Yes as the default button and a "Do not ask again"
    box that stores the answer. No keeps the current style for the rest of the document.
  - `switch`: switch without asking. `keep`: never switch.
- After an automatic switch, a small structure switches the style back (`restore_style`).
  A style the user chose by hand is never switched back.
- A molecule with several conformers plays its conformers as frames.

### 3.3 Frames

| State | Host molecule | Drawing |
|---|---|---|
| Playing | untouched | overwrite the VTK coordinate array and `plotter.render()` |
| Paused / slider released | conformer coordinates and `atom_positions_3d` updated | normal redraw |

- A commit is a view change: it adds no undo step and does not mark the project modified.
- Measurement mode and 3D editing are switched off while playing.
- Playback also works under other styles. Each frame is then committed and drawn by the
  host (meant for small systems; the next frame waits for the draw, so nothing queues).
- If the host changes the coordinates while paused (3D editing, for example), the session
  detaches from the trajectory and playback is disabled. The edit is found by comparing
  the host molecule with the coordinates last written into it (`Session.stored`), not
  with the frame read again, which changes when molecules are made whole. Under the Fast
  style the draw call finds it; under other styles `commit()` checks before writing, so
  the next frame never overwrites an edit (before v0.6.1 it did). Detaching is published
  with `detached: True`.

### 3.4 Trajectory API (v0.6.0)

Specified for plugin authors in [docs/TRAJECTORY_API.md](docs/TRAJECTORY_API.md).

- Two attributes on the main window, so no plugin imports this package:
  `moleditpy_trajectory_readers` (a dict, created by whichever side comes first) and
  `moleditpy_trajectory` (`api.TrajectoryHub`, installed by `initialize()`). A plugin
  reload installs a new hub that takes over the earlier hub's subscribers and detaches it.
- `Controller.open_trajectory(topology, trajectory, frame)` reads the topology with the
  plugin's own readers and the coordinates through the registered reader
  (`formats.open_with_trajectory`). `formats.ExternalFrames` wraps the reader's source:
  it checks the atom count and every frame's shape, converts to float32 and falls back
  to the topology's cell. The session records `trajectory_path`.
- `Controller.commit()` is the one place a frame is settled. It writes the host
  molecule (hybrid mode) and publishes: the molecule property `moleditpy_trajectory`
  is restamped and subscribers are called. Playback ticks do not commit, so subscribers
  are never called per frame. Closing a file session publishes None, except when a
  new session replaces it at once.
- Sessions without a file (conformers of an editor molecule) publish nothing:
  `current()` is about files.

## 4. Rendering

- Representations: Ball and Stick / Spacefill / Licorice / Ribbon / Ribbon + Ligands.
- Atoms and bonds use `vtkMoleculeMapper`. Colours come from the host's CPK table,
  including user overrides, through a lookup table.
- Ribbons feed `vtkProteinRibbonFilter` with point data built from PDB/GRO (atom names,
  residue numbers, chains, secondary structure, HETATM flags). Secondary structure comes
  from PDB HELIX / SHEET records; files without them (typical MD output) draw as coil.
- Ribbon + Ligands draws the protein as a ribbon and non-water HETATM as ball-and-stick.
- Position updates overwrite the `vtkMolecule` coordinate array with numpy and call
  `Modified()`. Ribbons are rebuilt for the new frame.
- Background, axes and projection are left to the host's `apply_3d_settings(redraw=False)`.
- Appearance follows MoleditPy's own 3D settings by default (ball-and-stick atom scale and
  bond radius, CPK bond colouring, bond colour, CPK scale, stick radius, specular, lighting,
  background, CPK colours). Turning `inherit_host_appearance` off uses the plugin's values.
- Periodic box: the cell from GRO box lines (including triclinic), PDB `CRYST1` (cells of
  1 Å or less are placeholders and ignored) or extended-XYZ `Lattice=` is drawn as 12 lines.
  It can be switched off, and its colour and line width are settings. Each frame may carry
  its own box.

## 5. Reading

- Frame index: the file is memory-mapped. PDB frames start at `MODEL` records (or follow
  `END` records). XYZ and GRO count newlines with numpy in 64 MB chunks and keep only the
  frame boundaries, so huge trajectories are never loaded whole.
- Coordinate parsing: PDB and GRO coordinates are fixed width (`%8.3f`). The 24 bytes after
  each line start are gathered with numpy and converted arithmetically in one pass, with no
  Python loop per line. XYZ converts whitespace tokens in bulk.
- Elements: PDB columns 77-78, else guessed from the atom name. GRO guesses from the atom
  name and, for ions, the residue name.
- Bonds: distance test on the first frame (`d < r_i + r_j + 0.4 Å`, each hydrogen keeps only
  its nearest partner) plus PDB CONECT records. Bonds are not recomputed for later frames
  unless dynamic bonds are on.
  Periodic boundaries are ignored when finding them, so the first frame should hold whole
  molecules.
- Dynamic bonds (`dynamic_bonds`, off by default, v1.2.0): `bonds.frame_bonds()` runs the
  same distance test on each displayed frame of a multi-frame file, and
  `FastScene.update()` gives a molecule mapper a new `vtkMolecule` only when its bonds
  changed; actors are never rebuilt. With the option off no search runs.
  - Orders: a bond that is also in the file keeps its order, a new bond is single. CONECT
    and SDF bonds that the distance test does not find in the first structure (metals, for
    example) cannot be judged by distance and are always drawn (`System.fixed_bonds`).
  - Periodic boxes: the search runs after molecules are made whole and ignores periodic
    images, so a bond that forms across a box face is not drawn. Repair keeps following
    the bonds of the file.
  - Selections are compiled from the file's atoms and residues and do not change.
  - Host molecule: a commit writes coordinates only. The host keeps the bonds of the file,
    so other 3D styles, measurement and saved projects show those. A detached (edited)
    session and conformers of an editor molecule also keep their own bonds.
  - GIF export draws frames through `show_frame()`, so it follows the option.
  - Cost: about 0.25 s per frame at 30,000 atoms and 0.8 s at 100,000, mostly the search.
    Files above `dynamic_bonds_limit` atoms keep the bonds of the file.
- Whole molecules (`pbc.py`, v0.6.0): MD output wraps atoms into the box. For file
  sessions with `whole_molecules` on, `Session.frame()` checks whether any bond vector
  exceeds half a cell vector (fractional coordinates) and, only then, moves atoms to the
  periodic image nearest their bonded parent, breadth first from one root per molecule.
  The BFS levels depend only on the bonds and are built on the first split frame; each
  level is one vectorised numpy step, so water costs one step and a protein chain one
  step per bond along its longest path. Repaired frames are cached like raw ones. The host
  molecule of a new session is built from the repaired frame 0, so the commit check does
  not detach it; a project saved with the setting off is restored with it off for that
  session. Conformer sessions (editor molecules) are never repaired.
- Compact cell (`compact.py`, v1.4.0): with `compact_cell` on, `Session.frame()` also moves
  each molecule (bonds of the file) by box vectors into the Wigner-Seitz cell around a
  center, and `Session.center()` tells the scene where to draw that cell. Molecules are
  made whole first, whatever `whole_molecules` says.
  - Nearest image: the box is Minkowski-reduced, the fractions are rounded, and a vector
    still outside a plane of the cell is moved through it until none is left. Rounding
    alone is wrong near the corners of a tilted cell.
  - Edges: corners are the points where three planes of the 26 neighbour vectors meet
    inside all others; corners split by the rounding of the box in the file are merged.
  - Solute: molecules of several residues with amino acids or nucleotides, otherwise the
    largest molecule that exists once. Its chains, and other molecules with no more copies
    than it has chains (ligands), are joined by the image with the most contacts, which
    does not depend on how the complex is turned. Ligands do not move the center. More
    than 100 such molecules count as a solution, centered on the box.
  - The solute is shown at the image nearest to its place in the first frame, so a frame
    looks the same however it is reached. It changes its image only after drifting about
    half a cell from there.
  - The host molecule holds the coordinates shown, as with whole molecules, so picking and
    measurement fit the view. Projects are matched with the setting on and off, then follow
    the current setting. The trajectory API hands out file paths, never coordinates.
  - Cost: about 35 ms per frame at 179,000 atoms with 8 protein chains.

## 6. UI (toolbar and settings)

The toolbar (bottom or top of the main window) holds the representation, first / previous /
play-pause / next / last, a frame slider and number, and a Settings button. Styles are
changed through MoleditPy's own 3D Style menu. It is shown while a session exists or the Fast style is active.

The settings are tabs (Structure, Selections, Appearance, Ribbon, Box, Behaviour) in a tool window that
opens near the main window's right edge on first show, or in a right-hand dock
(`panel_mode`). They open by themselves when a large structure arrives unless
`auto_open_panel` is off, and from Settings > Large System Viewer Settings... Spin boxes,
combo boxes and sliders ignore the wheel until focused, so scrolling a tab never changes a
value.

- Structure: file name, atoms, frames, mode (hybrid / view-only / conformers), whether a box
  was found, notes (ribbon fallback, detached session).
- Representation. Styles are switched from MoleditPy's 3D Style menu.
- Frames: first / previous / play-pause / next / last, slider, frame number, fps, step, loop,
  dynamic bonds and their size limit.
- Appearance: inherit-from-MoleditPy switch and the plugin's own radii, bond colour and
  specular values (disabled while inheriting), hydrogens and water on/off.
- Ribbon colour mode, colours, widths, smoothness and opacity; periodic box on/off, colour
  and line width. vtkProteinRibbonFilter ignores per-atom colours and paints helix
  (255, 0, 128), sheet (255, 200, 0) and coil itself, so the plugin builds one ribbon per
  chain and recolours the filter output after every update. Rainbow maps each output point
  to its nearest CA once per build (the point layout does not change between frames).
  Values of another plugin (`hub.set_ribbon_values`) use the same map. They are held by the
  session and are no setting, so no ribbon can keep the colours of another file.
- Time of the frame in the 3D view: `FrameSource.time(i)` in ps, or nothing. Unit and
  decimals are chosen once per file, so the text keeps its width during playback. Overlay
  texts are `vtkTextActor`s with an outline of eight shifted copies, readable on light,
  dark and transparent backgrounds.
- Switching: large-structure action (ask / switch / keep), threshold, restore previous
  style, view-only atom limit. A reset button restores the defaults.


## 7. Persistence

- Plugin settings live in `settings.json` beside the package.
- A project (`.pmeprj`) stores the session's file path, frame number and representation for
  sessions opened from a file, and the trajectory path when a reader supplied the frames.
  On load the session is restored when the files exist, a reader for the trajectory is
  registered and the atom count matches. The trajectory itself is not stored.
- Load handlers run before the host knows the project's path, so a restore whose files
  are missing is tried once more after the load (`_later`), with the same file names in
  the project's folder.
- A view-only session has no host molecule, so its project has none and
  `on_new_molecule` never sees the state. Once the load has finished,
  `_drop_pending_restore` reopens the files when the host still has no molecule, and
  gives the project back its file path (`finish_file`).
- A missing reader is reported in the status bar after the load.

## 8. Known limitations

- Atom labels (index, element symbol and so on), aromatic rings, bond-order display and
  chirality labels are not drawn in the Fast style.
- STL / OBJ export has no atoms: impostor rendering has no mesh. The exporters are
  guarded and explain this instead of writing an incomplete file (a pure ribbon exports).
- PDB serial numbers have five columns, so CONECT records of PDB files above 99,999 atoms are
  ignored and only the distance test is used.
- Bonds are fixed from the first frame; a bond split by the box in that frame is not found.
  Later frames are repaired along the bonds (see 5).
- In view-only mode host measurement, MOL/XYZ export and other plugins are unavailable.
- Binary trajectories (XTC, TRR, DCD) are read only through reader plugins (the MD
  Trajectory Viewer). Secondary-structure assignment for MD output (DSSP) is not supported.
