# Changelog

Compiled from the GitHub release notes, pull requests and git history. Dates
are those of the GitHub releases.

Bugs that produced wrong results without any visible error are marked
**Wrong results**, with the versions they affected and what to redo. Several
of them looked plausible on screen, so files and figures made with an affected
version are worth checking.

## 1.4.0 — 2027-01-01

### Added

- **Compact cell shape** (Box tab, off by default): shows every molecule of a file at its
  periodic image nearest to the center, and draws the box as the cell around that center.
  A rhombic dodecahedron or truncated octahedron, which MD programs store as a tilted box,
  gets its own shape; a rectangular box stays rectangular. The edges are calculated from
  the box vectors, so any triclinic box works. The center is the protein or nucleic acid
  with all its chains, otherwise the largest molecule that exists once, otherwise the
  center of the box. Molecules move by whole box vectors only; the file and its box do
  not change.

## 1.3.0 — 2027-01-01

### Added

- **Time in the 3D view**: "Show the time in the 3D view" (Structure tab, off by default)
  draws the simulation time of the shown frame, in fs, ps or ns. It follows the playback
  and is part of saved GIFs and images. The time comes from the trajectory reader (XTC,
  TRR, DCD) or from the frame titles of PDB, GRO and XYZ files: GROMACS and CP2K titles,
  or a time written with its unit. A file without times shows none.
- **Ribbon coloured by values**: another plugin can colour the ribbon by a value per
  residue through the Trajectory API (`set_ribbon_values`, `clear_ribbon_values`). The
  colour scale with its range and unit is drawn in the 3D view, and the range can be
  changed in the Ribbon tab. The values go when other files are opened.
- The Trajectory API reports `time_ps` for PDB, GRO and XYZ files whose titles give it.

## 1.2.3 — 2026-12-29

### Fixed

- MoleditPy now knows when a structure has no bond orders, only single bonds from the
  distances: it no longer offers to optimize it with them, and its analysis takes the
  properties from the atoms.

## 1.2.2 — 2026-12-25

### Changed

- The co-author is now listed in the plugin's author field
  (`PLUGIN_AUTHOR = "HiroYokoyama, 13ray0914"`) instead of the end of the
  description, so the Plugin Explorer links both authors.

## 1.2.1 — 2026-12-23

### Wrong results

- PDB trajectories whose `CRYST1` line stands before each `MODEL` line (the
  layout of `gmx trjconv`): every frame was shown with the box of the next
  frame. Affected: constant-pressure trajectories opened with 1.2.0 or earlier.
  Molecules repaired across the box were off by the change of the box between
  two frames, also in the molecule given to MoleditPy. Constant-volume
  trajectories were not affected. Open the file again; redo geometries taken
  from repaired frames.
- PDB files with alternate locations: every location was loaded as separate
  atoms, so that atom count, formula, mass and electron count were too high.
  Now each residue keeps its most occupied location (the first one when equal)
  and the status bar tells how many atoms were left out. Affected: crystal
  structures with alternate locations. Open the file again and redo input files
  and values made from that molecule.
- GRO files: Si, metals and other two-letter elements were read as S, F, C, P
  or as atoms without an element. They are now recognised outside amino acids,
  nucleotides and water. Names that can also mean carbon, hydrogen or nitrogen
  (CA, CD, CO, HG, NB) are still read that way in upper case, unless the residue
  has the same name. Affected: silica, metal surfaces, clays and
  metalloproteins. Open the file again and redo input files made from it.
- PDB insertion codes (residues 52 and 52A) were lost in the molecule given to
  MoleditPy, so that MD System Builder could take two residues for one and drop
  the atoms of the second. Affected: files with insertion codes and more than
  2000 atoms or several models. Open the file again and prepare it again.
- The formal charges in columns 79-80 of a PDB file were not read for the same
  files; ions and ligands arrived neutral. Check total charges computed from
  such molecules.

### Fixed

- A coordinate field that is blank, in a damaged or shifted PDB or GRO file, is
  now an error instead of 0.0.
- Stepping through the conformers of a molecule overwrote its first conformer.
  The first conformer still shows the chosen frame, but the two are exchanged,
  and going back to frame 1 restores the original order.
- A project saved during playback reopened as "edited" and could not be played.
- Residue names with four letters (POPC, POPE) are no longer cut to three in the
  molecule given to MoleditPy.
- The status bar tells how many atoms have no known element.

## 1.2.0 — 2026-12-22

- Dynamic bonds (Structure tab, off by default): the bonds are found again in
  every frame of a multi-frame file, so a reaction shows bonds forming and
  breaking during playback and in exported GIFs. Turning it off brings the
  bonds of the file back (#15).
  It works in the Large System (Fast) style; the molecule in MoleditPy keeps
  the bonds of the file. Files above 30,000 atoms (adjustable) keep the bonds
  of the file, because the search slows playback down.

## 1.1.0 — 2026-12-16

- Named selections: type an expression such as `resname POPC`, `water`,
  `chain A and resid 12-20` or `element N` (optionally `... as Name`) on the new
  Selections tab. Each group can be shown or hidden and given its own
  representation, opacity and colour; the groups are saved with the project.
  Thanks to @13ray0914 (#13).
  In Ribbon mode a new group without protein atoms (water, ligands, ions)
  starts in the ligand style instead of following the ribbon, which would
  leave it invisible.
- New Surface representation: a sampled van der Waals envelope, recomputed for
  each frame, for the whole system or for a selection (#13).
- View > Along Axis > From +X / +Y / +Z looks at the current centre from a
  positive axis, keeping the zoom (#13).
- View > Toggle Orthographic Projection switches MoleditPy's own Projection
  Mode setting (Settings > 3D), so it survives redraws and is saved (#13).
- Reloading the plugin keeps the open structure or trajectory and its
  selections.
- Rei Hamaguchi (@13ray0914) is now listed as co-author in CITATION.cff.

## 1.0.7 — 2026-12-14

- Metadata release: version bump to refresh the Zenodo record so it picks up
  the CITATION.cff author metadata added in 1.0.6. No code or behaviour
  changes.

## 1.0.6 — 2026-12-14

- Metadata release: added CITATION.cff so Zenodo records list the
  correct author. No code or behaviour changes.

## 1.0.5 — 2026-12-14

- Metadata release: README now carries the Zenodo concept DOI badge, so the
  shipped package README does too. No code or behaviour changes.

## 1.0.4 — 2026-12-14

- Metadata release: Zenodo DOI archiving enabled. No code or behaviour changes.

## 1.0.3 — 2026-12-11

- With a dark palette the playback symbols are blended slightly toward the
  window background, so they no longer look brighter than the neighbouring
  Save GIF and Settings text. Light palettes keep their native icons. Thanks to
  @13ray0914 (#10).

## 1.0.2 — 2026-12-11

- The playback buttons (first, previous, play/pause, next, last) are now
  visible with a dark palette. Some Qt styles supplied dark media icons even on
  dark buttons; the icons now take the button's text colour and follow palette
  and style changes, keeping the toolbar's larger icon size. Thanks to
  @13ray0914 (#8).

## 1.0.1 — 2026-12-09

- A `moleditpy_cell` record is read only when its format version is 1. A record
  without a version still counts as version 1. A record of a later format is
  ignored rather than misread, and so is a record that is not a JSON object.

## 1.0.0 — 2026-12-09

- The Trajectory API (version 1) is now stable. From this release, LSV's version
  number tells you what can change in the API:
  - patch releases only fix bugs;
  - minor releases only add to the API;
  - removing or changing anything in version 1 requires a new major version.

  `docs/TRAJECTORY_API.md` lists exactly what is covered. Nothing in the API or the
  viewer changed since 0.6.1.

## 0.6.1 — 2026-12-09

- **Lost edits, all versions before 0.6.1: under a standard 3D style, an edit was overwritten by the next frame.** Moving atoms in 3D and then stepping or playing wrote the trajectory frame over the edit without a word. The edit is now kept, playback stops for that structure and the status bar says so, as it already did under the Fast style. Redo any edit made this way on a trajectory frame.
- Trajectory API: `current()`, the change notices and the `moleditpy_trajectory` property have a new `detached` key, True once the coordinates were edited away from the trajectory, and subscribers are told when that happens. Before, they kept reporting the frame as if the molecule still followed it.
- Projects find their structure and trajectory files in the project's own folder when the saved paths no longer exist, so a moved or copied project folder keeps its trajectory.
- A project saved while a large system was shown view-only now reopens its files; before, it loaded empty.
- When a project's trajectory needs a reader plugin that is not installed, the status bar names the missing plugin instead of loading the structure alone without a word.

## 0.6.0 — 2026-12-09

- New Trajectory API (version 1) for other plugins, documented in `docs/TRAJECTORY_API.md`. Plugins add trajectory readers to `mw.moleditpy_trajectory_readers` by extension; the viewer then opens a structure file together with a trajectory file (for example `md.gro` + `md.xtc`) and plays its frames. `mw.moleditpy_trajectory` is a hub for opening a structure and trajectory, asking what is shown (`current()`) and subscribing to changes. The shown frame is also written to the host molecule as the `moleditpy_trajectory` property. Projects save the trajectory path and reopen it through the registered reader.
- Molecules are kept whole across the periodic box: a bond that crosses the box in a frame is repaired by shifting atoms by whole box vectors, so wrapped MD output no longer draws bonds across the cell. On by default; turn it off with "Keep molecules whole across the box" in the Box settings.

## 0.5.0 — 2026-11-30

- **Wrong results, 0.4.0: a malformed `moleditpy_cell` record could draw the wrong box.** A present `pbc` that was not exactly three booleans, or a present `origin` that was not three finite numbers, silently fell back to fully periodic / zero origin, so the drawn cell could claim periodicity the record did not have. Such records are now rejected instead of being read with defaults.

## 0.4.0 — 2026-11-30

- A molecule adopted from the host now contributes its `moleditpy_cell` property, written by the MD System Builder and the result analyzers, as the session's box, alongside the boxes from the file formats. The record's lattice is validated (3x3, finite, non-degenerate, at least one periodic axis); anything else is ignored.
- Boxes from a `moleditpy_cell` record are drawn at the record's origin, so a padded solvation box sits where the record puts it. File formats keep drawing from the coordinate origin, as their cells are defined there.

## 0.3.1 — 2026-11-27

- Each frame's title, the XYZ comment line or the SDF molecule name, is shown beside the frame counter in the toolbar (elided, with the full text in the tooltip), as a selectable label in the settings panel and in the status bar. Trajectory frames read only their title line, without parsing coordinates.

## 0.3.0 — 2026-11-27

- New Save GIF export: the toolbar and the Frames group write the frames as an animated GIF, with the settings of ORCA Result Analyzer's export (frames per second, Transparent, and High Quality with an adaptive palette) plus a frame step. Frames are captured from the 3D view and converted as they are captured, and the frame that was shown is restored afterwards.

## 0.2.3 — 2026-11-26

- Registry metadata only: the plugin is now tagged "MD" as well as "Visualization" and "File". No functional change.

## 0.2.2 — 2026-11-26

- The toolbar now shows only while a structure is open, so File > New hides it. A plugin reload keeps exactly one toolbar: the previous controller is shut down and toolbars left by an earlier load are deleted.
- The README is published as a GitHub Pages site, like the other plugins' pages.

## 0.2.1 — 2026-11-26

- The Fast Style / Previous Style buttons were removed from the toolbar and the settings panel. The Fast style is entered and left through MoleditPy's own 3D Style menu instead.
- The toolbar's Settings button could open the panel as if it had opened automatically, because the button's `clicked(bool)` signal arrived as the panel's `auto` argument. It now always opens the panel as a user action.

## 0.2.0 — 2026-11-26

- New toolbar, at the bottom or the top of the main window: representation, frame controls (first / previous / play-pause / next / last, a slider and the frame number), Fast / Previous Style and Settings.
- The settings move to a tabbed tool window (Structure, Appearance, Ribbon, Box, Behaviour) that opens beside the 3D view on first show, or in the right-hand dock. The settings open by themselves for large structures unless turned off, and at any time from Settings > Large System Viewer Settings....
- Ribbon colour schemes: by secondary structure, rainbow from the N terminus (blue) to the C terminus (red), by chain, or one colour. Atom and ribbon opacity, a ligand style for Ribbon + Ligands, back-and-forth playback, and the toolbar position (top or bottom) are new settings.
- Value fields take the mouse wheel only when focused, using the same wheel guard as ORCA Input Generator Pro.

## 0.1.1 — 2026-11-26

- Spin boxes, combo boxes and the frame slider change value on the mouse wheel only when focused; otherwise the wheel scrolls the panel.
- Each settings group gets its own Reset button, and the panel's bottom button becomes Reset All Settings.

## 0.1.0 — 2026-11-26

- First release. A "Large System (Fast)" 3D style that draws with VTK's impostor molecule mapper inside MoleditPy's own plotter, so large systems stay responsive where the host's geometry-based drawing does not.
- Representations: Ball and Stick, Spacefill, Licorice, Ribbon and Ribbon + Ligands. Opening a structure above the switch threshold (2,000 atoms by default) asks before switching to the Fast style.
- PDB, GRO, XYZ and SDF files open as frame sessions. PDB, GRO and XYZ frames are read lazily from a memory-mapped file, so long trajectories are never loaded whole; SDF records are read into memory. Trajectories play from the panel (play / pause, step, frame rate, loop), and the periodic box recorded in the file is drawn.
- The paused frame is written into the host's current molecule, so measurement, 3D image export and other plugins work on it. Above the view-only limit (50,000 atoms by default) the structure is shown by the plugin alone, with no host molecule, and editing and mesh export are unavailable for it.
- A settings panel with appearance inherited from MoleditPy (or the plugin's own radii, bond colour and specular values), hydrogens and water shown or hidden, ribbon widths and smoothness, box colour and line width, and the switching thresholds.
