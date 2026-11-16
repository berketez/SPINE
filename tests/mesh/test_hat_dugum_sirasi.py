"""
Düğüm sırası: gmsh sırasından VTK sırasına çeviri kanıtı.

Sözleşme (`model.MIDSIDE_EDGES`): ikinci derece elemanda her orta düğüm
tabloda yazan köşe çiftine aittir. Düz kenarlı mesh'te bu, orta düğümün o
iki köşenin TAM ortasında olması demektir — koordinatlardan doğrudan
sınanır, hiçbir kütüphanenin belgesine güvenilmez.

Kör nokta denetimi de var: çeviri geri alınınca (gmsh'in ham sırası)
tetra10 testi kırmızıya düşmelidir; düşmüyorsa test boştur.
"""

import numpy as np
import pytest

pytest.importorskip("gmsh")

import test_hat_ortak as ortak                              # noqa: E402
from spine_mesh import mesh                                 # noqa: E402
from spine_mesh.boundary import facet_local_nodes           # noqa: E402
from spine_mesh.mesh import (GMSH_TO_VTK, MeshError, _flip_permutation,   # noqa: E402
                             check_mesh, make_mesh_model, mesh_measure)
from spine_mesh.model import CELL_TYPES, MIDSIDE_EDGES, MeshModel   # noqa: E402

MID_TOL = 1e-15        # [m]; koordinatlar 0,1 m mertebesinde, ortalama tek işlem


def _raw(model):
    """Salt okunur model dizilerinin yazılabilir kopyaları."""
    return model.points.copy(), model.cells.copy()


# ---------------------------------------------------------------------------
# Orta düğümler tablodaki köşe çiftinin tam ortasında
# ---------------------------------------------------------------------------

def test_triangle6_orta_dugumler_duz_kenarli_cad():
    """Bütün CAD kenarları düz (keskin köşeli L): eğri eleman seçeneğine dokunulmadan."""
    m = ortak.bracket(size=0.008, order=2)
    assert m.cell_type == "triangle6"
    assert ortak.midside_deviation(m.points, m.cells, "triangle6") <= MID_TOL


def test_triangle6_orta_dugumler_duz_kenarli_secenek():
    m = ortak.plate(size=0.01, order=2, curved=False)
    assert ortak.midside_deviation(m.points, m.cells, "triangle6") <= MID_TOL


def test_tetra10_orta_dugumler():
    m = ortak.block(order=2, curved=False)
    assert m.cell_type == "tetra10"
    assert ortak.midside_deviation(m.points, m.cells, "tetra10") <= MID_TOL


def test_egri_kenarli_meshte_ic_orta_dugumler_de_ortada():
    """Eğri eleman seçeneğinde yalnız eğri SINIRDAKİ orta düğümler kayar."""
    m = ortak.block(order=2, curved=True)
    table = MIDSIDE_EDGES["tetra10"]
    hole = set(m.set_nodes("delik").tolist())
    moved = 0
    for mid, (a, b) in table.items():
        gap = np.abs(m.points[m.cells[:, mid]]
                     - 0.5 * (m.points[m.cells[:, a]] + m.points[m.cells[:, b]])).max(axis=1)
        off = np.nonzero(gap > MID_TOL)[0]
        moved += len(off)
        # Ortadan sapan her düğüm delik yüzündedir.
        assert all(int(n) in hole for n in m.cells[off, mid])
    assert moved > 0


def test_kor_nokta_ham_gmsh_sirasi_tetra10_testini_dusurur():
    """Çeviri geri alınırsa (8 ↔ 9) orta düğüm testi büyük sapma göstermeli."""
    m = ortak.block(order=2, curved=False)
    inverse = np.argsort(GMSH_TO_VTK["tetra10"])
    raw_cells = m.cells[:, inverse]
    assert not np.array_equal(raw_cells, m.cells)
    edge = np.linalg.norm(m.points[m.cells[:, 0]] - m.points[m.cells[:, 1]], axis=1).min()
    assert ortak.midside_deviation(m.points, raw_cells, "tetra10") > 0.05 * edge


def test_gmsh_vtk_cevirisi_gecerli_dizilim():
    for cell_type, perm in GMSH_TO_VTK.items():
        assert sorted(perm) == list(range(CELL_TYPES[cell_type][1])), cell_type
    # Köşeler yerinde kalır; yalnız tetra10'un son iki orta düğümü yer değiştirir.
    assert GMSH_TO_VTK["tetra10"] == (0, 1, 2, 3, 4, 5, 6, 7, 9, 8)


# ---------------------------------------------------------------------------
# Sınır elemanlarının düğüm sırası
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("build, facet_nodes", [
    (lambda: ortak.plate(order=2, curved=False), 3),
    (lambda: ortak.block(order=2, curved=False), 6),
])
def test_sinir_elemani_orta_dugumleri(build, facet_nodes):
    """line3 = (köşe0, köşe1, orta); triangle6 yüz = 3 köşe + (0-1), (1-2), (2-0)."""
    m = build()
    p = m.points
    for name, f in m.boundary_sets.items():
        assert f.shape[1] == facet_nodes
        if facet_nodes == 3:
            assert np.abs(p[f[:, 2]] - 0.5 * (p[f[:, 0]] + p[f[:, 1]])).max() <= MID_TOL, name
        else:
            for mid, (a, b) in MIDSIDE_EDGES["triangle6"].items():
                assert np.abs(p[f[:, mid]] - 0.5 * (p[f[:, a]] + p[f[:, b]])).max() <= MID_TOL, name


def test_yerel_sinir_dugumleri_tablodan_turetilir():
    assert facet_local_nodes("triangle") == ((0, 1), (1, 2), (2, 0))
    assert facet_local_nodes("triangle6") == ((0, 1, 3), (1, 2, 4), (2, 0, 5))
    tet = facet_local_nodes("tetra10")
    assert [f[:3] for f in tet] == list(facet_local_nodes("tetra"))
    # Birim dörtyüzlüde her yüzün orta düğümleri köşelerinin ortasında.
    p, c, _ = ortak.unit_tetra()
    p2, c2, _ = ortak.to_second_order(p, c, "tetra10")
    for face in tet:
        nodes = c2[0, list(face)]
        for mid, (a, b) in MIDSIDE_EDGES["triangle6"].items():
            assert np.allclose(p2[nodes[mid]], 0.5 * (p2[nodes[a]] + p2[nodes[b]]))


# ---------------------------------------------------------------------------
# Ters dönmüş eleman denetimi
# ---------------------------------------------------------------------------

def test_uretilen_meshlerde_jacobian_pozitif():
    for m in (ortak.plate(), ortak.notch(), ortak.bracket(fillet_radius=0.005),
              ortak.block()):
        q = m.meta["quality"]
        assert q["n_inverted"] == 0 and q["min_jacobian_ratio"] > 0


@pytest.mark.parametrize("cell_type", ["triangle", "triangle6", "tetra", "tetra10"])
def test_yon_cevirme_dizilimi(cell_type):
    """Çevrilmiş eleman: orta düğümler hâlâ tabloya uyar, det J işaret değiştirir."""
    base = ortak.unit_square if CELL_TYPES[cell_type][0] == 2 else ortak.unit_tetra
    linear = "triangle" if CELL_TYPES[cell_type][0] == 2 else "tetra"
    p, c, _ = base()
    if cell_type in MIDSIDE_EDGES:
        p, c, _ = ortak.to_second_order(p, c, cell_type)
    flipped = c[:, _flip_permutation(cell_type)]
    if cell_type in MIDSIDE_EDGES:
        assert ortak.midside_deviation(p, flipped, cell_type) <= MID_TOL
    bary = np.full((1, CELL_TYPES[linear][1]), 1.0 / CELL_TYPES[linear][1])
    det = mesh.jacobian_determinants(p, c, cell_type, bary)
    det_flipped = mesh.jacobian_determinants(p, flipped, cell_type, bary)
    assert np.all(det > 0) and np.allclose(det_flipped, -det)


def test_ters_eleman_hata_verir():
    """İki köşesi yer değiştirmiş tek eleman → MeshError."""
    p, c, s = ortak.unit_square()
    c = c.copy()
    c[1] = c[1, [0, 2, 1]]
    with pytest.raises(MeshError, match="ters dönmüş"):
        make_mesh_model(p, c, "triangle", s)


def test_orta_dugumu_fazla_cekilmis_eleman_hata_verir():
    """Köşeleri düzgün ama orta düğümü içeri fazla itilmiş eleman da ters döner."""
    points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0],
                       [0.5, 0.6, 0], [0.5, 0.5, 0], [0, 0.5, 0]], dtype=float)
    cells = np.array([[0, 1, 2, 3, 4, 5]])
    sets = {"hepsi": np.array([[0, 1, 3], [1, 2, 4], [2, 0, 5]])}
    with pytest.raises(MeshError, match="ters dönmüş"):
        make_mesh_model(points, cells, "triangle6", sets)
    # Aynı eleman, orta düğüm yerindeyken geçer.
    points[3] = [0.5, 0.0, 0.0]
    assert make_mesh_model(points, cells, "triangle6", sets).meta["measure"] == \
        pytest.approx(0.5)


def test_yoz_eleman_kalite_hatasi_verir():
    """İğne gibi üçgen: kalite 0,1'in altında → hata; eşik düşürülürse uyarı."""
    points = np.array([[0, 0, 0], [1, 0, 0], [0.5, 0.01, 0]], dtype=float)
    cells = np.array([[0, 1, 2]])
    sets = {"hepsi": np.array([[0, 1], [1, 2], [2, 0]])}
    with pytest.raises(MeshError, match="kalitesi hata eşiğinin"):
        make_mesh_model(points, cells, "triangle", sets)
    with pytest.warns(mesh.MeshQualityWarning, match="Mesh kalitesi düşük"):
        m = make_mesh_model(points, cells, "triangle", sets, min_quality=0.0)
    assert m.meta["quality"]["worst"] < 0.1
    with pytest.warns(mesh.MeshQualityWarning):
        report = check_mesh(m, min_quality=0.0)
    assert report["n_below_warn"] == 1


def test_uretilen_model_salt_okunur():
    m = ortak.plate(order=1)
    with pytest.raises(ValueError):
        m.points[0, 0] = 1.0
    with pytest.raises(ValueError):
        m.cells[0, 0] = 0
    with pytest.raises(ValueError):
        m.boundary_sets["delik"][0, 0] = 0
    assert isinstance(m, MeshModel)
    assert mesh_measure(m) == m.meta["measure"]


@pytest.mark.parametrize("cell_type", ["triangle6", "tetra10"])
def test_ters_gelen_eleman_uretimde_duzeltilir(cell_type):
    """gmsh ters yönlü eleman verirse hat onu çevirir: det J > 0, orta düğümler yerinde."""
    if cell_type == "triangle6":
        p, c, _ = ortak.square_frame()
    else:
        p, c, _ = ortak.unit_tetra()
        p = np.vstack([p, [[1.0, 1.0, 1.0]]])
        c = np.array([[0, 1, 2, 3], [1, 2, 3, 4]])
    p2, c2, _ = ortak.to_second_order(p, c, cell_type)
    broken = c2.copy()
    broken[0] = broken[0, _flip_permutation(cell_type)]
    linear = "triangle" if cell_type == "triangle6" else "tetra"
    bary = np.full((1, CELL_TYPES[linear][1]), 1.0 / CELL_TYPES[linear][1])
    assert mesh.jacobian_determinants(p2, broken, cell_type, bary)[0, 0] < 0
    fixed = mesh._orient(p2, broken, cell_type)
    assert np.all(mesh.jacobian_determinants(p2, fixed, cell_type, bary) > 0)
    assert ortak.midside_deviation(p2, fixed, cell_type) <= MID_TOL
    assert np.array_equal(fixed[1:], c2[1:])          # düzgün elemanlara dokunulmaz
