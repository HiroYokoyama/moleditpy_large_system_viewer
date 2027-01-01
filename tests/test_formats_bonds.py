"""File readers, bond perception, RDKit conversion and the frame session."""

import pytest

np = pytest.importorskip("numpy")

from large_system_viewer import bonds, formats
from large_system_viewer.session import MODE_HYBRID, Session

WATER = [("OW", 0.0, 0.0, 0.0), ("HW1", 0.096, 0.0, 0.0), ("HW2", -0.024, 0.093, 0.0)]


def _write_gro(path, n_frames=3, n_waters=2, triclinic_last=False):
    lines = []
    for f in range(n_frames):
        lines += [f"frame {f}", f"{3 * n_waters:5d}"]
        k = 0
        for w in range(n_waters):
            for name, x, y, z in WATER:
                k += 1
                lines.append(
                    f"{w + 1:5d}{'SOL':<5s}{name:>5s}{k:5d}"
                    f"{x + 0.5 * w:8.3f}{y:8.3f}{z + 0.1 * f:8.3f}"
                )
        if triclinic_last and f == n_frames - 1:
            lines.append(
                "   3.00000   3.00000   3.00000   0.0   0.0   1.0   0.0   0.5   0.5"
            )
        else:
            lines.append("   3.00000   3.00000   3.00000")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return str(path)


PDB = """\
HEADER    TEST MODEL WORDS IN THE HEADER
CRYST1   20.000   30.000   40.000  90.00  90.00  90.00 P 1           1
MODEL        1
ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00  0.00           N
ATOM      2  CA  ALA A   1       1.458   0.000   0.000  1.00  0.00           C
ATOM      3  C   ALA A   1       2.009   1.420   0.000  1.00  0.00           C
ATOM      4  O   ALA A   1       1.251   2.390   0.000  1.00  0.00           O
HETATM    5 NA    NA A 101      10.000  10.000  10.000  1.00  0.00          NA
ENDMDL
MODEL        2
ATOM      1  N   ALA A   1       0.100   0.000   0.000  1.00  0.00           N
ATOM      2  CA  ALA A   1       1.558   0.000   0.000  1.00  0.00           C
ATOM      3  C   ALA A   1       2.109   1.420   0.000  1.00  0.00           C
ATOM      4  O   ALA A   1       1.351   2.390   0.000  1.00  0.00           O
HETATM    5 NA    NA A 101      10.100  10.000  10.000  1.00  0.00          NA
ENDMDL
END
"""


def test_gro_trajectory_and_box(tmp_path):
    path = _write_gro(tmp_path / "w.gro", triclinic_last=True)
    peek = formats.peek(path)
    assert peek.n_atoms == 6 and peek.multi_frame
    system, frames = formats.open_structure(path)
    assert system.numbers.tolist() == [8, 1, 1, 8, 1, 1]
    assert sorted(map(tuple, system.bonds.tolist())) == [(0, 1), (0, 2), (3, 4), (3, 5)]
    assert frames.n_frames == 3
    pos, box = frames.read_frame(1)
    assert pos.dtype == np.float32
    assert np.allclose(pos[0], [0.0, 0.0, 1.0], atol=1e-4)  # nm -> Angstrom
    assert np.allclose(np.diag(box), [30.0, 30.0, 30.0])
    _, tri = frames.read_frame(2)
    assert np.allclose(tri[1], [10.0, 30.0, 0.0])
    frames.close()


def test_pdb_models_cell_and_elements(tmp_path):
    path = tmp_path / "t.pdb"
    path.write_text(PDB, encoding="utf-8")
    peek = formats.peek(str(path))
    assert peek.n_atoms == 5 and peek.multi_frame
    system, frames = formats.open_structure(str(path))
    assert system.numbers.tolist() == [7, 6, 6, 8, 11]
    assert system.hetatm.tolist() == [False] * 4 + [True]
    assert frames.n_frames == 2
    pos, box = frames.read_frame(1)
    assert np.allclose(pos[0], [0.1, 0.0, 0.0], atol=1e-4)
    assert np.allclose(np.diag(box), [20.0, 30.0, 40.0], atol=1e-3)
    # Na+ is a free ion: never bonded
    assert 4 not in system.bonds.ravel().tolist()
    frames.close()


def test_xyz_frames_with_lattice(tmp_path):
    path = tmp_path / "t.xyz"
    with open(path, "w", encoding="utf-8") as fh:
        for f in range(4):
            fh.write(
                '3\nLattice="10 0 0 0 11 0 0 0 12" Properties=species:S:1:pos:R:3\n'
            )
            fh.write(f"O 0 0 {f}\nH 0.96 0 {f}\nH -0.24 0.93 {f}\n")
    system, frames = formats.open_structure(str(path))
    assert system.numbers.tolist() == [8, 1, 1]
    assert frames.n_frames == 4
    pos, box = frames.read_frame(3)
    assert np.allclose(pos[:, 2], 3.0)
    assert np.allclose(np.diag(box), [10.0, 11.0, 12.0])


def test_xyz_frame_titles(tmp_path):
    path = tmp_path / "t.xyz"
    with open(path, "w", encoding="utf-8", newline="\r\n") as fh:
        for f in range(3):
            fh.write(f"3\n  step {f}  E = -76.{f} \n")
            fh.write(f"O 0 0 {f}\nH 0.96 0 {f}\nH -0.24 0.93 {f}\n")
    _, frames = formats.open_structure(str(path))
    assert [frames.title(i) for i in range(3)] == [
        "step 0  E = -76.0",
        "step 1  E = -76.1",
        "step 2  E = -76.2",
    ]
    session = Session(*formats.open_structure(str(path)), MODE_HYBRID)
    session.index = 2
    assert session.frame_title() == "step 2  E = -76.2"
    assert session.frame_title(1) == "step 1  E = -76.1"


def test_xyz_titles_are_utf8_with_latin1_fallback(tmp_path):
    path = tmp_path / "u.xyz"
    body = b"O 0 0 0\nH 0.96 0 0\nH -0.24 0.93 0\n"
    utf8 = "構造 1"  # Japanese, valid UTF-8
    path.write_bytes(b"3\n" + utf8.encode() + b"\n" + body + b"3\ncaf\xe9\n" + body)
    _, frames = formats.open_structure(str(path))
    assert [frames.title(0), frames.title(1)] == [utf8, "café"]
    single = tmp_path / "s.xyz"
    single.write_bytes(b"3\n" + utf8.encode() + b"\n" + body)
    assert formats.open_structure(str(single))[1].title(0) == utf8


def test_single_xyz_title_and_untitled_formats(tmp_path):
    one = tmp_path / "one.xyz"
    one.write_text("3\nwater\nO 0 0 0\nH 0.96 0 0\nH -0.24 0.93 0\n", encoding="utf-8")
    _, frames = formats.open_structure(str(one))
    assert frames.title(0) == "water"
    _, frames = formats.open_structure(_write_gro(tmp_path / "w.gro"))
    assert frames.title(1) == ""


def test_single_xyz_is_not_multi_frame(tmp_path):
    path = tmp_path / "one.xyz"
    path.write_text("3\nwater\nO 0 0 0\nH 0.96 0 0\nH -0.24 0.93 0\n", encoding="utf-8")
    peek = formats.peek(str(path))
    assert peek.n_atoms == 3 and not peek.multi_frame


def test_unsupported_and_broken_files(tmp_path):
    assert not formats.supported("a.cif")
    with pytest.raises(formats.FormatError):
        formats.peek(str(tmp_path / "a.cif"))
    bad = tmp_path / "bad.xyz"
    bad.write_text("not a count\n", encoding="utf-8")
    with pytest.raises((formats.FormatError, ValueError)):
        formats.peek(str(bad))


def test_sdf_conformers_as_frames(tmp_path):
    Chem = pytest.importorskip("rdkit.Chem")
    from rdkit.Chem import AllChem

    mol = Chem.AddHs(Chem.MolFromSmiles("CCO"))
    ids = AllChem.EmbedMultipleConfs(mol, 3, randomSeed=7)
    path = tmp_path / "c.sdf"
    writer = Chem.SDWriter(str(path))
    for cid in ids:
        writer.write(mol, confId=cid)
    writer.close()
    system, frames = formats.open_structure(str(path))
    assert system.n_atoms == mol.GetNumAtoms()
    assert frames.n_frames == 3
    assert np.allclose(
        frames.read(2), mol.GetConformer(ids[2]).GetPositions(), atol=1e-3
    )


def test_sdf_molecule_names_are_frame_titles(tmp_path):
    Chem = pytest.importorskip("rdkit.Chem")
    from rdkit.Chem import AllChem

    mol = Chem.AddHs(Chem.MolFromSmiles("CO"))
    ids = AllChem.EmbedMultipleConfs(mol, 2, randomSeed=1)
    path = tmp_path / "n.sdf"
    writer = Chem.SDWriter(str(path))
    for cid, name in zip(ids, ["conf A", ""]):
        mol.SetProp("_Name", name)
        writer.write(mol, confId=cid)
    writer.close()
    _, frames = formats.open_structure(str(path))
    assert [frames.title(0), frames.title(1)] == ["conf A", ""]


def test_bond_perception_grid_matches_brute_force():
    rng = np.random.default_rng(3)
    pos = (rng.random((400, 3)) * 12).astype(np.float32)
    numbers = rng.choice([1, 6, 7, 8], size=400).astype(np.uint8)
    found = {tuple(sorted(b)) for b in bonds.perceive_bonds(pos, numbers).tolist()}
    from large_system_viewer.elements import COVALENT_RADII

    radius = np.array([COVALENT_RADII[z] for z in numbers])
    d = np.linalg.norm(pos[:, None] - pos[None], axis=-1)
    limit = radius[:, None] + radius[None] + bonds.TOLERANCE
    i, j = np.nonzero(np.triu((d < limit) & (d > bonds.MIN_DISTANCE), 1))
    brute = set(zip(i.tolist(), j.tolist()))
    assert found <= brute
    heavy = {(a, b) for a, b in brute if numbers[a] != 1 and numbers[b] != 1}
    assert heavy <= found


def test_rdkit_roundtrip_and_session(tmp_path):
    pytest.importorskip("rdkit")
    from large_system_viewer.system import from_rdkit, to_rdkit

    path = _write_gro(tmp_path / "w.gro")
    system, frames = formats.open_structure(path)
    mol = to_rdkit(system, frames.read(0))
    assert mol.GetNumAtoms() == 6 and mol.GetNumBonds() == 4
    back, back_frames = from_rdkit(mol)
    assert back.numbers.tolist() == system.numbers.tolist()
    assert np.allclose(back_frames[0], frames.read(0), atol=1e-4)

    session = Session(system, frames, MODE_HYBRID, path=path, mol=mol)
    assert session.can_play and session.title == "w.gro"
    assert session.host_matches_commit(mol)
    session.index = 2
    assert np.allclose(session.positions()[0], [0.0, 0.0, 2.0], atol=1e-4)
    mol.GetConformer().SetAtomPosition(0, (5.0, 5.0, 5.0))
    assert not session.host_matches_commit(mol)
    session.detached = True
    assert not session.can_play
    session.close()


def _atom(
    serial, name, res, seq, x, alt=" ", icode=" ", occ=1.0, element="C", charge=""
):
    record = "HETATM" if res in ("CA", "SO4") else "ATOM  "
    return (
        f"{record}{serial:5d} {name:<4s}{alt}{res:<4s}A{seq:4d}{icode}   "
        f"{x:8.3f}{0.0:8.3f}{0.0:8.3f}{occ:6.2f}{0.0:6.2f}          {element:>2s}{charge}"
    )


def _write_pdb(path, *lines):
    path.write_text("\n".join(lines) + "\nEND\n", encoding="utf-8")
    return str(path)


def test_pdb_box_before_model_belongs_to_the_following_frame(tmp_path):
    lines = []
    for k, a in enumerate((20.0, 21.0, 22.0)):
        lines += [
            f"TITLE     frame t= {k}",
            f"CRYST1{a:9.3f}{a:9.3f}{a:9.3f}  90.00  90.00  90.00 P 1           1",
            f"MODEL     {k + 1:4d}",
            _atom(1, " CA", "GLY", 1, float(k)),
            "TER",
            "ENDMDL",
        ]
    _, frames = formats.open_structure(_write_pdb(tmp_path / "npt.pdb", *lines))
    assert frames.n_frames == 3
    read = [frames.read_frame(k) for k in range(3)]
    assert [round(float(box[0, 0]), 3) for _, box in read] == [20.0, 21.0, 22.0]
    assert [float(pos[0, 0]) for pos, _ in read] == [0.0, 1.0, 2.0]
    frames.close()


def test_pdb_keeps_one_alternate_location_in_every_frame(tmp_path):
    atoms = [
        _atom(1, " N", "SER", 1, 0.0),
        _atom(2, " CB", "SER", 1, 2.0, alt="A", occ=0.3),
        _atom(3, " CB", "SER", 1, 2.5, alt="B", occ=0.7),
        _atom(4, " OG", "SER", 1, 3.0, alt="A", occ=0.3),
        _atom(5, " OG", "SER", 1, 3.5, alt="B", occ=0.7),
        _atom(6, " CB", "ALA", 2, 9.0, alt="A", occ=0.5),
        _atom(7, " CB", "ALA", 2, 9.5, alt="B", occ=0.5),
        _atom(8, " CB", "SER", 3, 12.0, alt="A", occ=0.6),
        _atom(9, " CB", "THR", 3, 12.5, alt="B", occ=0.4),
        _atom(10, " CG2", "THR", 3, 13.5, alt="B", occ=0.4),
    ]
    models = ["MODEL        1", *atoms, "ENDMDL", "MODEL        2", *atoms, "ENDMDL"]
    path = _write_pdb(tmp_path / "alt.pdb", *models)
    assert formats.peek(path).n_atoms == 5
    system, frames = formats.open_structure(path)
    for index in range(2):
        assert frames.read(index)[:, 0].tolist() == [0.0, 2.5, 3.5, 9.0, 12.0]
    assert system.resnames == ["SER"] * 3 + ["ALA", "SER"]
    assert "5 atoms in alternate locations left out" in formats.load_notes(system)
    frames.close()


def test_pdb_long_atom_names_are_not_alternate_locations(tmp_path):
    path = _write_pdb(
        tmp_path / "long.pdb",
        _atom(1, "C100", "LIG", 1, 0.0, alt="1"),
        _atom(2, "C100", "LIG", 1, 1.5, alt="2"),
    )
    assert formats.open_structure(path)[0].n_atoms == 2


def test_pdb_insertion_codes_charges_and_long_residue_names(tmp_path):
    pytest.importorskip("rdkit")
    from large_system_viewer.system import from_rdkit, to_rdkit

    path = _write_pdb(
        tmp_path / "codes.pdb",
        _atom(1, " CA", "SER", 82, 0.0, icode="A"),
        _atom(2, " CA", "SER", 82, 5.0, icode="B"),
        _atom(3, "CA", "CA", 90, 10.0, element="CA", charge="2+"),
        _atom(4, " O1", "SO4", 91, 15.0, element="O", charge="1-"),
        _atom(5, " C1", "POPC", 92, 20.0),
    )
    system, frames = formats.open_structure(path)
    mol = to_rdkit(system, frames.read(0))
    infos = [a.GetPDBResidueInfo() for a in mol.GetAtoms()]
    assert [i.GetInsertionCode() for i in infos[:3]] == ["A", "B", ""]
    assert [a.GetFormalCharge() for a in mol.GetAtoms()] == [0, 0, 2, -1, 0]
    assert infos[4].GetResidueName() == "POPC"
    assert from_rdkit(mol)[0].icodes[:2] == ["A", "B"]


def test_blank_coordinate_is_an_error_not_zero(tmp_path):
    good = _atom(1, " CA", "GLY", 1, 1.0)
    blank = good[:30] + " " * 8 + good[38:]
    path = _write_pdb(tmp_path / "blank.pdb", good, blank)
    with pytest.raises(formats.FormatError, match="cannot read coordinate"):
        formats.open_structure(path)


@pytest.mark.parametrize(
    "name, resname, expected",
    [
        ("SI1", "SIL", "Si"),
        ("Si", "MOL", "Si"),
        ("FE", "HEM", "Fe"),
        ("CU", "SURF", "Cu"),
        ("PT", "PT", "Pt"),
        ("AU", "SLAB", "Au"),
        ("AGB", "SLAB", "Ag"),
        ("AL", "CLAY", "Al"),
        ("CD", "CD", "Cd"),
        ("CD1", "LEU", "C"),
        ("CA", "NALA", "C"),
        ("Cd", "HISE", "C"),
        ("SG", "CYS2", "S"),
        ("CA", "LIG", "C"),
        ("CO", "LIG", "C"),
        ("HG11", "LIG", "H"),
        ("MW", "SOL", "M"),
        ("Cl1", "LIG", "Cl"),
    ],
)
def test_gro_element_from_atom_name(name, resname, expected):
    from large_system_viewer.elements import guess_name_element

    assert guess_name_element(name, resname) == expected


def test_atoms_without_an_element_are_reported(tmp_path):
    path = tmp_path / "x.gro"
    rows = [("SOL", "MW"), ("LIG", "X1"), ("LIG", "C1")]
    body = [
        f"{1:5d}{res:<5s}{name:>5s}{k:5d}{k:8.3f}{0:8.3f}{0:8.3f}"
        for k, (res, name) in enumerate(rows, 1)
    ]
    path.write_text(
        "\n".join(["t", "3", *body, "   9.0   9.0   9.0"]) + "\n", encoding="utf-8"
    )
    system, _ = formats.open_structure(str(path))
    assert formats.load_notes(system) == "; 1 atoms without a known element"


GROMACS_MODEL = """TITLE     Protein in water t= {t:9.5f} step= {step}
REMARK    THIS IS A SIMULATION BOX
CRYST1   68.197   68.197   68.197  60.00  60.00  90.00 P 1           1
MODEL        {n}
ATOM      1  CA  ALA A   1    {x:8.3f}   0.000   0.000  1.00  0.00           C
TER
ENDMDL
"""


def test_each_pdb_frame_has_the_time_of_its_own_title(tmp_path):
    """gmx trjconv writes TITLE before the MODEL line of the frame it belongs to."""
    path = tmp_path / "t.pdb"
    path.write_text(
        "REMARK    GENERATED BY TRJCONV\n"
        + "".join(
            GROMACS_MODEL.format(t=250.0 * k, step=125000 * k, n=k + 1, x=k)
            for k in range(3)
        ),
        encoding="ascii",
    )
    _system, frames = formats.open_structure(str(path))
    assert [frames.time(k) for k in range(3)] == [0.0, 250.0, 500.0]
    assert [frames.read(k)[0, 0] for k in range(3)] == [0.0, 1.0, 2.0]
    frames.close()
    path.write_text(GROMACS_MODEL.format(t=5, step=1, n=1, x=0), encoding="ascii")
    assert formats.open_structure(str(path))[1].time(0) == 5.0


def test_gro_and_xyz_frames_have_the_time_of_their_title(tmp_path):
    atom = "    1SOL     OW    1   0.000   0.000   0.000\n   1.0   1.0   1.0\n"
    gro = tmp_path / "t.gro"
    gro.write_text(
        "".join(f"water t= {t:.5f}\n    1\n{atom}" for t in (10, 20)), encoding="ascii"
    )
    frames = formats.open_structure(str(gro))[1]
    assert [frames.time(k) for k in (0, 1)] == [10.0, 20.0]
    frames.close()
    xyz = tmp_path / "t.xyz"
    xyz.write_text(
        "".join(f"1\ntime = {t} fs\nO 0 0 0\n" for t in (0.5, 1.0)), encoding="ascii"
    )
    frames = formats.open_structure(str(xyz))[1]
    assert [frames.time(k) for k in (0, 1)] == pytest.approx([5e-4, 1e-3])
    frames.close()


@pytest.mark.parametrize(
    ("title", "gromacs", "expected"),
    [
        ("Protein in water t= 250.00000 step= 125000", True, 250.0),
        ("Protein in water t= 250.00000 step= 125000", False, None),
        ("t= 1.5 ns", False, 1500.0),
        ("i = 1, time = 0.500, E = -17.16", False, 5e-4),
        ("Step 1, time = .500, E = -17.16", False, 5e-4),
        ("time = 0.5", False, None),  # no unit
        ("LYSOZYME AT = 5", True, None),
        ("step 5, t = 300 K", True, None),
        ("frame 3", True, None),
        ("", True, None),
    ],
)
def test_only_times_with_a_known_unit_are_read(title, gromacs, expected):
    assert formats.title_time(title, gromacs) == (
        None if expected is None else pytest.approx(expected)
    )


def test_an_experimental_remark_is_no_frame_time(tmp_path):
    path = tmp_path / "nmr.pdb"
    path.write_text(
        "TITLE     SOLUTION STRUCTURE\n"
        "REMARK 210 MIXING TIME = 120 MS; t = 5\n"
        "REMARK 210 pulse t = 5 ns\n"
        "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C\n",
        encoding="ascii",
    )
    assert formats.open_structure(str(path))[1].time(0) is None
