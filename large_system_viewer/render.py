"""VTK scene for the Fast style: impostor atoms, protein ribbons and the periodic cell.

Everything here is drawn into the host's PyVista plotter, so the host's background,
axes, camera and 3D image export keep working.
"""

import logging

try:
    import numpy as np
except ImportError:  # pragma: no cover - numpy is a host dependency
    np = None

from . import elements, overlay, ribbon_values
from .compact import Cell
from .settings import RIBBON_REPRESENTATIONS, appearance, hex_to_rgb

logger = logging.getLogger(__name__)

ACTOR_PREFIX = "large_system_viewer_"

# vtkProteinRibbonFilter ignores per-atom colours and paints its output itself:
# helix (255, 0, 128), sheet (255, 200, 0), everything else is coil.
_VTK_HELIX = (255, 0, 128)
_VTK_SHEET = (255, 200, 0)
CHAIN_PALETTE = (
    "#4E79A7",
    "#F28E2B",
    "#E15759",
    "#76B7B2",
    "#59A14F",
    "#EDC948",
    "#B07AA1",
    "#FF9DA7",
    "#9C755F",
    "#BAB0AC",
)
_N_ELEMENTS = 119

_BOX_EDGES = (
    (0, 1),
    (0, 2),
    (0, 4),
    (1, 3),
    (1, 5),
    (2, 3),
    (2, 6),
    (3, 7),
    (4, 5),
    (4, 6),
    (5, 7),
    (6, 7),
)


def _vtk():
    """Import the VTK pieces lazily: tests and the plugin metadata do not need them."""
    import vtkmodules.vtkDomainsChemistryOpenGL2
    import vtkmodules.vtkRenderingOpenGL2  # noqa: F401
    from vtkmodules.util.numpy_support import numpy_to_vtk, vtk_to_numpy
    from vtkmodules.vtkCommonCore import (
        vtkFloatArray,
        vtkIdTypeArray,
        vtkLookupTable,
        vtkPoints,
        vtkStringArray,
        vtkUnsignedCharArray,
        vtkUnsignedIntArray,
    )
    from vtkmodules.vtkCommonDataModel import (
        vtkCellArray,
        vtkDataSetAttributes,
        vtkMolecule,
        vtkPolyData,
    )
    from vtkmodules.vtkDomainsChemistry import vtkMoleculeMapper, vtkProteinRibbonFilter
    from vtkmodules.vtkFiltersCore import vtkAppendPolyData
    from vtkmodules.vtkRenderingCore import vtkActor, vtkPolyDataMapper

    return {
        "vtkAppendPolyData": vtkAppendPolyData,
        "numpy_to_vtk": numpy_to_vtk,
        "vtk_to_numpy": vtk_to_numpy,
        "vtkIdTypeArray": vtkIdTypeArray,
        "vtkLookupTable": vtkLookupTable,
        "vtkPoints": vtkPoints,
        "vtkStringArray": vtkStringArray,
        "vtkUnsignedCharArray": vtkUnsignedCharArray,
        "vtkUnsignedIntArray": vtkUnsignedIntArray,
        "vtkFloatArray": vtkFloatArray,
        "vtkCellArray": vtkCellArray,
        "vtkDataSetAttributes": vtkDataSetAttributes,
        "vtkMolecule": vtkMolecule,
        "vtkPolyData": vtkPolyData,
        "vtkMoleculeMapper": vtkMoleculeMapper,
        "vtkProteinRibbonFilter": vtkProteinRibbonFilter,
        "vtkActor": vtkActor,
        "vtkPolyDataMapper": vtkPolyDataMapper,
    }


def vdw_radii_table():
    """Van der Waals radius per atomic number, the way the host computes it."""
    table = np.full(_N_ELEMENTS, 1.5)
    try:
        from rdkit import Chem

        pt = Chem.GetPeriodicTable()
        for z in range(1, _N_ELEMENTS):
            r = pt.GetRvdw(z)
            table[z] = r if r > 0.1 else 1.5
    except Exception:  # pragma: no cover - RDKit is a host dependency
        logger.debug("RDKit periodic table unavailable", exc_info=True)
    return table


def ribbon_color_options(options):
    """Colour mode and uint8 colours for the ribbon from the settings."""

    def rgb(key):
        return np.array(
            [round(255 * c) for c in hex_to_rgb(options.get(key))], dtype=np.uint8
        )

    return {
        "mode": options.get("ribbon_color_mode", "secondary"),
        "helix": rgb("ribbon_helix_color"),
        "sheet": rgb("ribbon_sheet_color"),
        "coil": rgb("ribbon_coil_color"),
        "uniform": rgb("ribbon_uniform_color"),
        "values": options.get("ribbon_values"),
        "palette": [
            np.array([round(255 * c) for c in hex_to_rgb(h)], dtype=np.uint8)
            for h in CHAIN_PALETTE
        ],
    }


def rainbow(fractions):
    """Blue (0) through cyan, green and yellow to red (1), as uint8 RGB."""
    hue = (1.0 - np.clip(np.asarray(fractions, dtype=np.float64), 0.0, 1.0)) * (
        240.0 / 60.0
    )
    x = 1.0 - np.abs(hue % 2.0 - 1.0)
    sector = np.floor(hue).astype(int).clip(0, 4)
    zero = np.zeros_like(hue)
    one = np.ones_like(hue)
    table = (
        (one, x, zero),  # red -> yellow
        (x, one, zero),  # yellow -> green
        (zero, one, x),  # green -> cyan
        (zero, x, one),  # cyan -> blue
        (zero, zero, one),  # blue
    )
    rgb = np.zeros((len(hue), 3))
    for k, (r, g, b) in enumerate(table):
        mask = sector == k
        rgb[mask] = np.stack([r[mask], g[mask], b[mask]], axis=1)
    return (rgb * 255).round().astype(np.uint8)


def nearest_guide(points, guides, chunk=2048):
    """For each point, the row of the nearest guide atom."""
    points = np.asarray(points, dtype=np.float64)
    guides = np.asarray(guides, dtype=np.float64)
    n = len(guides)
    if n == 0 or len(points) == 0:
        return np.zeros(len(points), dtype=np.int64)
    nearest = np.empty(len(points), dtype=np.int64)
    for start in range(0, len(points), chunk):
        block = points[start : start + chunk]
        d = ((block[:, None, :] - guides[None, :, :]) ** 2).sum(axis=2)
        nearest[start : start + len(block)] = d.argmin(axis=1)
    return nearest


def nearest_fraction(points, guides, chunk=2048):
    """For each point, the position (0..1) of the nearest guide atom along the chain."""
    return nearest_guide(points, guides, chunk) / max(1, len(guides) - 1)


def ribbon_rgb(vtk_rgb, colors, chain_number, fractions=None, atoms=None):
    """Colours for ribbon points painted by vtkProteinRibbonFilter.

    fractions are the positions along the chain (rainbow), atoms the CA atoms whose
    values the points take (values); points that have none stay neutral.
    """
    out = np.empty_like(vtk_rgb)
    mode = colors["mode"]
    if mode == "rainbow" and fractions is not None and len(fractions) == len(out):
        out[:] = rainbow(fractions)
    elif mode == ribbon_values.MODE:
        out[:] = ribbon_values.NO_VALUE
        if atoms is not None and len(atoms) == len(out):
            out[:] = colors["values"].rgb(atoms)
    elif mode == "uniform":
        out[:] = colors["uniform"]
    elif mode == "chain":
        palette = colors["palette"]
        out[:] = palette[chain_number % len(palette)]
    else:
        out[:] = colors["coil"]
        out[(vtk_rgb == _VTK_HELIX).all(axis=1)] = colors["helix"]
        out[(vtk_rgb == _VTK_SHEET).all(axis=1)] = colors["sheet"]
    return out


def color_table(cpk_colors):
    """[119, 3] RGB per atomic number from a symbol -> (r, g, b) mapping."""
    table = np.full((_N_ELEMENTS, 3), 0.5)
    for z in range(1, _N_ELEMENTS):
        rgb = cpk_colors.get(elements.symbol(z)) if cpk_colors else None
        if rgb is not None and len(rgb) >= 3:
            table[z] = [float(c) for c in rgb[:3]]
    table[0] = [1.0, 0.4, 0.7]
    return table


def atom_radii(numbers, look, vdw):
    numbers = np.clip(np.asarray(numbers, dtype=np.int64), 0, _N_ELEMENTS - 1)
    mode = look.get("atom_mode")
    if mode == "constant":
        return np.full(len(numbers), look["atom_scale"], dtype=np.float32)
    if mode == "vdw":
        return (vdw[numbers] * look["atom_scale"]).astype(np.float32)
    return (vdw[numbers] * 0.3 * look["atom_scale"]).astype(np.float32)


def secondary_structure_bounds(ss, chains, resids):
    """Begin/end flags of each secondary-structure segment, per atom."""
    n = len(ss)
    begin = np.zeros(n, dtype=np.uint8)
    end = np.zeros(n, dtype=np.uint8)
    if n == 0:
        return begin, end
    chain_arr = np.asarray(chains)
    res_arr = np.asarray(resids)
    new_res = np.ones(n, dtype=bool)
    new_res[1:] = (res_arr[1:] != res_arr[:-1]) | (chain_arr[1:] != chain_arr[:-1])
    res_ids = np.cumsum(new_res) - 1
    res_ss = ss[new_res]
    res_chain = chain_arr[new_res]
    nr = len(res_ss)
    starts = np.ones(nr, dtype=bool)
    starts[1:] = (res_ss[1:] != res_ss[:-1]) | (res_chain[1:] != res_chain[:-1])
    ends = np.ones(nr, dtype=bool)
    ends[:-1] = starts[1:]
    begin[:] = starts[res_ids]
    end[:] = ends[res_ids]
    return begin, end


def cell_corners(box, origin=None):
    box = np.asarray(box, dtype=np.float64)
    start = np.zeros(3) if origin is None else np.asarray(origin, dtype=np.float64)
    a, b, c = box
    corners = []
    for i in (0, 1):
        for j in (0, 1):
            for k in (0, 1):
                corners.append(start + i * a + j * b + k * c)
    return np.array(corners)


def cell_outline(box, origin=None, center=None):
    """(points, edges) of the periodic cell: compact around a center when given."""
    if center is None:
        return cell_corners(box, origin), _BOX_EDGES
    points, edges = Cell(box).outline()
    return points + np.asarray(center, dtype=np.float64), edges


class _Atoms:
    """The VTK molecule of one group of atoms, whose bonds can be replaced."""

    def __init__(self, vtk, mapper, index, n_atoms, numbers, radii, draw_bonds):
        self.mapper = mapper
        self.index = index
        self.draw_bonds = draw_bonds
        self.molecule = None
        self._full_to_sub = np.full(n_atoms, -1, dtype=np.int64)
        self._full_to_sub[index] = np.arange(len(index))
        self._numbers = vtk["numpy_to_vtk"](numbers.astype(np.uint16), deep=True)
        self._numbers.SetName("Atomic Numbers")
        self._radii = vtk["numpy_to_vtk"](radii, deep=True)
        self._radii.SetName("radii")
        self._bonds = None

    def set_bonds(self, vtk, positions, bonds, orders):
        """Give the mapper a molecule with these bonds, unless it has them already."""
        rows = np.empty((0, 3), dtype=np.int64)
        if self.draw_bonds and len(bonds):
            sub = self._full_to_sub[bonds]
            keep = (sub >= 0).all(axis=1)
            sub = sub[keep]
            kinds = np.ones(len(sub), np.int64) if orders is None else orders[keep]
            rows = np.column_stack([sub, kinds]).astype(np.int64)
        if self._bonds is not None and np.array_equal(rows, self._bonds):
            return
        self._bonds = rows
        pts = vtk["vtkPoints"]()
        pts.SetData(
            vtk["numpy_to_vtk"](
                np.ascontiguousarray(positions[self.index], dtype=np.float32), deep=True
            )
        )
        data = vtk["vtkDataSetAttributes"]()
        data.AddArray(self._numbers)
        mol = vtk["vtkMolecule"]()
        mol.Initialize(pts, data)
        mol.GetVertexData().AddArray(self._radii)
        for a, b, order in rows.tolist():
            mol.AppendBond(a, b, order)
        self.molecule = mol
        self.mapper.SetInputData(mol)

    def move(self, vtk, positions):
        array = self.molecule.GetAtomicPositionArray()
        vtk["vtk_to_numpy"](array.GetData())[:] = positions[self.index]
        array.Modified()
        self.molecule.Modified()


class FastScene:
    """Actors of one system in the host plotter, updatable frame by frame."""

    def __init__(self, plotter):
        self.plotter = plotter
        self.actors = {}
        self._molecules = []  # _Atoms
        self._topology = None  # (bonds, orders) given to build()
        self._surfaces = []
        self._ribbons = []  # (points polydata, atom index, filter, chain number)
        self._ribbon_guides = {}  # chain number -> CA rows in its polydata
        self._ribbon_nearest = {}  # chain number -> per-point row in its CA atoms
        self._ribbon_atoms = {}  # chain number -> its atoms in the system
        self._time = None  # overlay.Label of the simulation time
        self._ribbon_append = None
        self._ribbon_colors = None
        self._box_points = None
        self.representation = None
        self.fallback_reason = ""

    # ------------------------------------------------------------------ build

    def build(
        self,
        system,
        positions,
        box,
        options,
        origin=None,
        selections=(),
        topology=None,
        center=None,
    ):
        """(Re)create every actor. Returns the representation actually drawn.

        topology is the (bonds, orders) to draw instead of the system's own.
        center is that of the compact cell, None for the box as the file gives it.
        """
        vtk = _vtk()
        self.remove()
        self._topology = topology or (system.bonds, system.bond_orders)
        rep = options["representation"]
        self.fallback_reason = ""
        if rep in RIBBON_REPRESENTATIONS and not system.is_protein_capable():
            self.fallback_reason = "no protein residues for a ribbon"
            rep = "ball_and_stick"
        self.representation = rep

        visible = np.ones(system.n_atoms, dtype=bool)
        if not options.get("show_hydrogens", True):
            visible &= system.numbers != 1
        claimed = np.zeros(system.n_atoms, dtype=bool)
        # Hide atoms belonging only to hidden groups. A visible group can still
        # display its shared atoms when another group is switched off.
        for selection in selections:
            if not selection.visible:
                claimed |= selection.mask
        if claimed.any():
            for selection in selections:
                if selection.visible:
                    claimed &= ~selection.mask
        # The most recently defined display override wins on overlap.
        for number, selection in reversed(tuple(enumerate(selections))):
            if not selection.visible:
                continue
            variant = selection.representation
            if variant == "default":
                if rep in RIBBON_REPRESENTATIONS or (
                    selection.color is None and selection.opacity == 100
                ):
                    continue
                variant = rep
            mask = selection.mask & visible & ~claimed
            claimed |= selection.mask
            if mask.any():
                look = appearance(options, options.get("host_settings"), variant)
                self._build_representation(
                    vtk,
                    system,
                    positions,
                    mask,
                    variant,
                    dict(options, atom_opacity=selection.opacity / 100),
                    look,
                    f"selection_{number}",
                    color=selection.color,
                )
        visible &= ~claimed
        if not options.get("show_water", True):
            visible &= ~system.water_mask()

        if rep in RIBBON_REPRESENTATIONS:
            self._build_ribbon(vtk, system, positions, options, ~claimed)
            atom_mask = (
                visible & system.ligand_mask() if rep == "ribbon_ligands" else None
            )
            atom_rep = options.get("ligand_style", "ball_and_stick")
        else:
            atom_mask = visible
            atom_rep = rep
        if atom_mask is not None and atom_mask.any():
            self._build_representation(
                vtk,
                system,
                positions,
                atom_mask,
                atom_rep,
                options,
                options["look"],
                "atoms",
            )
        if box is not None and options.get("show_box", True):
            self._build_box(vtk, box, options, origin, center)
        if "ribbon" in self.actors and self._ribbon_colors["mode"] == "values":
            self._build_color_scale(system, options)
        return rep

    def _add(self, name, actor):
        self.actors[name] = actor
        try:
            self.plotter.add_actor(
                actor,
                reset_camera=False,
                name=ACTOR_PREFIX + name,
                pickable=False,
                render=False,
            )
        except TypeError:  # older PyVista without some keywords
            self.plotter.add_actor(actor, reset_camera=False, name=ACTOR_PREFIX + name)

    def _build_color_scale(self, system, options):
        values = self._ribbon_colors["values"]
        drawn = np.concatenate(
            [self._ribbon_atoms[k][g] for k, g in self._ribbon_guides.items()]
        )
        missing = bool(np.isnan(values.values[drawn]).any())
        for k, actor in enumerate(
            overlay.color_scale(values, self._background(options), missing)
        ):
            self._add(f"scale_{k}", actor)

    @staticmethod
    def _background(options):
        host_settings = options.get("host_settings") or {}
        return host_settings.get("background_color", "#919191")

    def set_time(self, text, options):
        """Show this text as the time of the frame; an empty one shows nothing."""
        if self._time is None:
            if not text:
                return
            self._time = overlay.time_label(self._background(options))
            self._time.set_text(text)
            for k, actor in enumerate(self._time.actors):
                self._add(f"time_{k}", actor)
        self._time.set_text(text)

    @property
    def time_text(self):
        return self._time.text if self._time is not None else ""

    def _build_representation(
        self, vtk, system, positions, mask, rep, options, look, name, color=None
    ):
        index = np.flatnonzero(mask)
        opacity = float(options.get("atom_opacity", 1.0))
        if rep == "surface":
            from .surface import Surface

            surface = Surface(
                index, options["vdw"][system.numbers[index]], look, opacity, color
            )
            surface.update(positions)
            self._surfaces.append(surface)
            self._add(name, surface.actor)
        else:
            actor = self._build_atoms(
                vtk, system, positions, index, options, look, color
            )
            actor.GetProperty().SetOpacity(opacity)
            self._add(name, actor)

    def _build_atoms(self, vtk, system, positions, index, options, look, color=None):
        mapper = vtk["vtkMoleculeMapper"]()
        mapper.UseBallAndStickSettings()
        mapper.SetAtomicRadiusTypeToCustomArrayRadius()
        mapper.SetAtomicRadiusArrayName("radii")
        mapper.SetAtomicRadiusScaleFactor(1.0)
        mapper.SetRenderBonds(bool(look.get("draw_bonds", True)))
        mapper.SetBondRadius(float(look.get("bond_radius", 0.1)))
        if color is None and look.get("bond_by_atom", True):
            mapper.SetBondColorModeToDiscreteByAtom()
        else:
            mapper.SetBondColorModeToSingleColor()
            bond_color = hex_to_rgb(color) if color else look["bond_color"]
            mapper.SetBondColor(*[round(255 * c) for c in bond_color])
        lut = vtk["vtkLookupTable"]()
        lut.SetNumberOfTableValues(_N_ELEMENTS)
        lut.SetRange(0, _N_ELEMENTS - 1)
        colors = (
            np.broadcast_to(hex_to_rgb(color), options["colors"].shape)
            if color
            else options["colors"]
        )
        for z, rgb in enumerate(colors):
            lut.SetTableValue(z, float(rgb[0]), float(rgb[1]), float(rgb[2]), 1.0)
        lut.Build()
        mapper.SetLookupTable(lut)

        actor = vtk["vtkActor"]()
        actor.SetMapper(mapper)
        prop = actor.GetProperty()
        prop.SetSpecular(look.get("specular", 0.2))
        prop.SetSpecularPower(look.get("specular_power", 20.0))
        prop.SetLighting(look.get("lighting", True))
        atoms = _Atoms(
            vtk,
            mapper,
            index,
            system.n_atoms,
            system.numbers[index],
            atom_radii(system.numbers[index], look, options["vdw"]),
            bool(look.get("draw_bonds", True)),
        )
        atoms.set_bonds(vtk, positions, *self._topology)
        self._molecules.append(atoms)
        return actor

    def _build_ribbon(self, vtk, system, positions, options, mask):
        if system.hetatm is not None:
            mask = mask & ~system.hetatm
        index = np.flatnonzero(mask)
        if not len(index):
            return
        chains = [system.chains[i] if system.chains else "A" for i in index.tolist()]
        # One ribbon per chain, so that each chain can have its own colour.
        order = list(dict.fromkeys(chains))
        chain_of = np.array([order.index(c) for c in chains], dtype=np.int64)
        self._ribbon_colors = ribbon_color_options(options)
        append = vtk["vtkAppendPolyData"]()
        for number in range(len(order)):
            sub = index[chain_of == number]
            if len(sub) == 0:
                continue
            poly = self._ribbon_input(vtk, system, positions, sub, options)
            self._ribbon_atoms[number] = sub
            self._ribbon_guides[number] = np.flatnonzero(
                np.array([system.names[i].strip() == "CA" for i in sub.tolist()])
            )
            ribbon = vtk["vtkProteinRibbonFilter"]()
            ribbon.SetInputData(poly)
            ribbon.SetDrawSmallMoleculesAsSpheres(False)
            ribbon.SetHelixWidth(float(options.get("ribbon_helix_width", 1.3)))
            ribbon.SetCoilWidth(float(options.get("ribbon_coil_width", 0.3)))
            ribbon.SetSubdivideFactor(int(options.get("ribbon_subdivide", 20)))
            ribbon.Update()
            self._paint_ribbon(vtk, ribbon, number)
            append.AddInputData(ribbon.GetOutput())
            self._ribbons.append((poly, sub, ribbon, number))
        append.Update()

        mapper = vtk["vtkPolyDataMapper"]()
        mapper.SetInputConnection(append.GetOutputPort())
        actor = vtk["vtkActor"]()
        actor.SetMapper(mapper)
        look = options["look"]
        actor.GetProperty().SetSpecular(look.get("specular", 0.2))
        actor.GetProperty().SetSpecularPower(look.get("specular_power", 20.0))
        actor.GetProperty().SetOpacity(float(options.get("ribbon_opacity", 1.0)))
        self._ribbon_append = append
        self._add("ribbon", actor)

    def _ribbon_input(self, vtk, system, positions, index, options):
        """Atom polydata with the arrays vtkProteinRibbonFilter reads."""
        names = [system.names[i].strip() for i in index.tolist()]
        chains = [system.chains[i] if system.chains else "A" for i in index.tolist()]
        resids = system.resids[index]
        ss = (
            system.ss[index]
            if system.ss is not None
            else np.full(len(index), ord("c"), np.uint8)
        )
        begin, end = secondary_structure_bounds(ss, chains, resids)

        poly = vtk["vtkPolyData"]()
        pts = vtk["vtkPoints"]()
        pts.SetData(
            vtk["numpy_to_vtk"](
                np.ascontiguousarray(positions[index], dtype=np.float32), deep=True
            )
        )
        poly.SetPoints(pts)
        pd = poly.GetPointData()

        def add(arr, name):
            arr.SetName(name)
            pd.AddArray(arr)

        z = vtk["numpy_to_vtk"](
            system.numbers[index].astype(np.int64),
            deep=True,
            array_type=vtk["vtkIdTypeArray"]().GetDataType(),
        )
        add(z, "atom_type")
        names_arr = vtk["vtkStringArray"]()
        names_arr.SetNumberOfValues(len(names))
        for k, nm in enumerate(names):
            names_arr.SetValue(k, nm)
        add(names_arr, "atom_types")
        add(
            vtk["numpy_to_vtk"](
                resids.astype(np.int64),
                deep=True,
                array_type=vtk["vtkIdTypeArray"]().GetDataType(),
            ),
            "residue",
        )
        chain_codes = np.array([ord(c[:1] or " ") for c in chains], dtype=np.uint8)
        add(vtk["numpy_to_vtk"](chain_codes, deep=True), "chain")
        add(vtk["numpy_to_vtk"](ss.astype(np.uint8), deep=True), "secondary_structures")
        add(vtk["numpy_to_vtk"](begin, deep=True), "secondary_structures_begin")
        add(vtk["numpy_to_vtk"](end, deep=True), "secondary_structures_end")
        add(vtk["numpy_to_vtk"](np.zeros(len(index), np.uint8), deep=True), "ishetatm")
        add(vtk["numpy_to_vtk"](np.ones(len(index), np.uint32), deep=True), "model")
        rgb = (
            np.asarray(options["colors"])[
                np.clip(system.numbers[index], 0, _N_ELEMENTS - 1)
            ]
            * 255
        ).astype(np.uint8)
        add(vtk["numpy_to_vtk"](np.ascontiguousarray(rgb), deep=True), "rgb_colors")
        rad = np.repeat(
            options["vdw"][np.clip(system.numbers[index], 0, _N_ELEMENTS - 1)][:, None],
            3,
            axis=1,
        )
        add(
            vtk["numpy_to_vtk"](np.ascontiguousarray(rad, dtype=np.float32), deep=True),
            "radius",
        )
        return poly

    def _paint_ribbon(self, vtk, ribbon, chain_number):
        """Recolour the filter output in place (it is rebuilt on every update)."""
        output = ribbon.GetOutput()
        scalars = output.GetPointData().GetScalars()
        if scalars is None or scalars.GetNumberOfComponents() < 3:
            return
        rgb = vtk["vtk_to_numpy"](scalars)
        fractions = atoms = None
        mode = self._ribbon_colors["mode"]
        rows = self._ribbon_guides.get(chain_number, [])
        if mode in ("rainbow", ribbon_values.MODE) and len(rows):
            nearest = self._ribbon_nearest.get(chain_number)
            if nearest is None or len(nearest) != len(rgb):
                # The ribbon keeps its point layout between frames: map it once.
                points = vtk["vtk_to_numpy"](output.GetPoints().GetData())
                source = vtk["vtk_to_numpy"](ribbon.GetInput().GetPoints().GetData())
                nearest = nearest_guide(points, source[rows])
                self._ribbon_nearest[chain_number] = nearest
            if mode == "rainbow":
                fractions = nearest / max(1, len(rows) - 1)
            else:
                atoms = self._ribbon_atoms[chain_number][rows][nearest]
        rgb[:, :3] = ribbon_rgb(
            rgb[:, :3], self._ribbon_colors, chain_number, fractions, atoms
        )
        scalars.Modified()

    @staticmethod
    def _set_outline(vtk, poly, points, edges):
        pts = vtk["vtkPoints"]()
        pts.SetData(vtk["numpy_to_vtk"](points.astype(np.float32), deep=True))
        poly.SetPoints(pts)
        lines = vtk["vtkCellArray"]()
        for a, b in edges:
            lines.InsertNextCell(2)
            lines.InsertCellPoint(a)
            lines.InsertCellPoint(b)
        poly.SetLines(lines)

    def _build_box(self, vtk, box, options, origin=None, center=None):
        poly = vtk["vtkPolyData"]()
        self._set_outline(vtk, poly, *cell_outline(box, origin, center))
        mapper = vtk["vtkPolyDataMapper"]()
        mapper.SetInputData(poly)
        actor = vtk["vtkActor"]()
        actor.SetMapper(mapper)
        prop = actor.GetProperty()
        prop.SetColor(*hex_to_rgb(options.get("box_color", "#FFC107")))
        prop.SetLineWidth(float(options.get("box_line_width", 2.0)))
        prop.SetLighting(False)
        self._box_points = poly
        self._add("box", actor)

    # ----------------------------------------------------------------- update

    def update(self, positions, box=None, origin=None, topology=None, center=None):
        """Move the existing actors to new coordinates without rebuilding them.

        topology, when given, is the (bonds, orders) of the new frame.
        """
        vtk = _vtk()
        for atoms in self._molecules:
            if topology is not None:
                atoms.set_bonds(vtk, positions, *topology)
            atoms.move(vtk, positions)
        for surface in self._surfaces:
            surface.update(positions)
        for poly, index, ribbon, number in self._ribbons:
            target = vtk["vtk_to_numpy"](poly.GetPoints().GetData())
            target[:] = positions[index]
            poly.GetPoints().Modified()
            poly.Modified()
            ribbon.Update()
            self._paint_ribbon(vtk, ribbon, number)
        if self._ribbon_append is not None:
            self._ribbon_append.Modified()
            self._ribbon_append.Update()
        if self._box_points is not None and box is not None:
            # The compact cell may gain or lose edges when the box changes its shape.
            self._set_outline(vtk, self._box_points, *cell_outline(box, origin, center))

    # ----------------------------------------------------------------- state

    @property
    def has_impostor_atoms(self):
        return bool(self._molecules)

    @property
    def draws_bonds(self):
        return any(atoms.draw_bonds for atoms in self._molecules)

    def is_attached(self):
        """False once the plotter was cleared by someone else."""
        if not self.actors:
            return False
        try:
            renderer = self.plotter.renderer
            return all(renderer.HasViewProp(a) for a in self.actors.values())
        except (AttributeError, RuntimeError):
            return False

    def remove(self):
        for name, actor in list(self.actors.items()):
            try:
                self.plotter.remove_actor(actor, reset_camera=False, render=False)
            except TypeError:
                self.plotter.remove_actor(actor)
            except (AttributeError, RuntimeError, KeyError):
                logger.debug("could not remove %s", name, exc_info=True)
        self.actors = {}
        self._molecules = []
        self._surfaces = []
        self._ribbons = []
        self._ribbon_guides = {}
        self._ribbon_nearest = {}
        self._ribbon_atoms = {}
        self._time = None
        self._ribbon_append = None
        self._ribbon_colors = None
        self._box_points = None
