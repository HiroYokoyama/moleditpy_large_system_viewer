"""The ``moleditpy_cell`` molecule property as a session box."""

import json
from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")
Chem = pytest.importorskip("rdkit.Chem")

from large_system_viewer import controller as ctl
from large_system_viewer import settings
from large_system_viewer.render import cell_corners
from large_system_viewer.system import cell_box, cell_origin

LATTICE = [[10.0, 0.0, 0.0], [0.0, 11.0, 0.0], [0.0, 0.0, 12.0]]


def _mol(record=None):
    mol = Chem.RWMol()
    conf = Chem.Conformer(2)
    for i, (z, xyz) in enumerate([(8, (0.0, 0.0, 0.0)), (1, (0.96, 0.0, 0.0))]):
        idx = mol.AddAtom(Chem.Atom(z))
        conf.SetAtomPosition(idx, Chem.rdGeometry.Point3D(*xyz))
    mol.AddConformer(conf)
    mol = mol.GetMol()
    if record is not None:
        mol.SetProp("moleditpy_cell", record)
    return mol


def _record(**overrides):
    record = {"lattice": LATTICE, "origin": [0.0, 0.0, 0.0], "pbc": [True, True, True]}
    record.update(overrides)
    return json.dumps(record)


def test_cell_box_reads_the_lattice():
    box = cell_box(_mol(_record()))
    assert box is not None
    assert np.allclose(box, np.array(LATTICE))


def test_cell_box_without_the_property():
    assert cell_box(_mol()) is None
    assert cell_box(None) is None


def test_cell_box_rejects_a_malformed_record():
    assert cell_box(_mol("not json")) is None
    assert cell_box(_mol(json.dumps({"lattice": [[1.0, 0.0]]}))) is None
    assert cell_box(_mol(_record(lattice=[[0.0] * 3] * 3))) is None


def test_cell_box_rejects_a_non_periodic_record():
    assert cell_box(_mol(_record(pbc=[False, False, False]))) is None
    assert cell_box(_mol(_record(pbc="yes"))) is None


def test_cell_box_rejects_a_malformed_pbc():
    assert cell_box(_mol(_record(pbc=[True, False]))) is None
    assert cell_box(_mol(_record(pbc=[1, 1, 1]))) is None
    assert cell_box(_mol(_record(pbc=[]))) is None
    assert cell_box(_mol(_record(pbc=None))) is None


def test_cell_box_accepts_a_partly_periodic_record():
    mol = _mol(_record(pbc=[True, True, False]))
    assert np.allclose(cell_box(mol), np.array(LATTICE))


def test_cell_box_determinant_threshold():
    # det = 0.01 * 0.01 * 0.005 = 5e-7 < 1e-6: no cell.
    below = [[0.01, 0.0, 0.0], [0.0, 0.01, 0.0], [0.0, 0.0, 0.005]]
    assert cell_box(_mol(_record(lattice=below))) is None
    # det = 0.01 * 0.01 * 0.02 = 2e-6 >= 1e-6: a cell.
    above = [[0.01, 0.0, 0.0], [0.0, 0.01, 0.0], [0.0, 0.0, 0.02]]
    assert np.allclose(cell_box(_mol(_record(lattice=above))), np.array(above))


def test_cell_box_accepts_a_shifted_origin_and_reports_it():
    # The MD System Builder's padded solvation boxes start away from the
    # coordinate origin; the cell is kept and the origin reported so the
    # box can be drawn where it belongs.
    mol = _mol(_record(origin=[-24.8, -24.9, -24.5]))
    assert np.allclose(cell_box(mol), np.array(LATTICE))
    assert np.allclose(cell_origin(mol), [-24.8, -24.9, -24.5])


def test_cell_origin_defaults_to_zero():
    assert np.allclose(cell_origin(_mol(_record())), [0.0, 0.0, 0.0])
    record = json.loads(_record())
    del record["origin"]
    assert np.allclose(cell_origin(_mol(json.dumps(record))), [0.0, 0.0, 0.0])
    assert cell_origin(_mol()) is None


def test_cell_box_rejects_a_malformed_origin():
    assert cell_box(_mol(_record(origin=[1.0, 2.0]))) is None
    assert cell_box(_mol(_record(origin=[float("inf"), 0.0, 0.0]))) is None
    assert cell_origin(_mol(_record(origin=[1.0, 2.0]))) is None
    # A present-but-empty or null origin is malformed, not a silent zero.
    assert cell_box(_mol(_record(origin=[]))) is None
    assert cell_box(_mol(_record(origin=None))) is None


def test_cell_corners_start_at_the_origin():
    corners = cell_corners(LATTICE, origin=[10.0, 20.0, 30.0])
    assert np.allclose(corners.min(axis=0), [10.0, 20.0, 30.0])
    assert np.allclose(corners.max(axis=0), [20.0, 31.0, 42.0])
    assert np.allclose(cell_corners(LATTICE).min(axis=0), [0.0, 0.0, 0.0])


def test_adopted_molecule_carries_its_cell_as_the_session_box():
    context = SimpleNamespace(
        get_main_window=lambda: object(), show_status_message=lambda *a: None
    )
    control = ctl.Controller(context, values=dict(settings.DEFAULTS))
    control._adopt_molecule(_mol(_record()))
    assert control.session is not None
    assert np.allclose(control.session.box(), np.array(LATTICE))


def test_adopted_molecule_without_a_cell_has_no_box():
    context = SimpleNamespace(
        get_main_window=lambda: object(), show_status_message=lambda *a: None
    )
    control = ctl.Controller(context, values=dict(settings.DEFAULTS))
    control._adopt_molecule(_mol())
    assert control.session is not None
    assert control.session.box() is None
    assert control.session.origin() is None


def test_adopted_session_carries_the_origin():
    context = SimpleNamespace(
        get_main_window=lambda: object(), show_status_message=lambda *a: None
    )
    control = ctl.Controller(context, values=dict(settings.DEFAULTS))
    control._adopt_molecule(_mol(_record(origin=[-24.8, -24.9, -24.5])))
    assert control.session is not None
    assert np.allclose(control.session.box(), np.array(LATTICE))
    assert np.allclose(control.session.origin(), [-24.8, -24.9, -24.5])


def test_cell_box_reads_version_1_records():
    assert cell_box(_mol(_record(version=1))) is not None


@pytest.mark.parametrize("version", [2, "1", 1.0, True, None])
def test_cell_box_refuses_other_record_versions(version):
    assert cell_box(_mol(_record(version=version))) is None


def test_cell_box_refuses_a_non_object_record():
    assert cell_box(_mol("[1, 2, 3]")) is None
