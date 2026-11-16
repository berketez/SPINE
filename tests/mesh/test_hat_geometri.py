"""
M0 çıkış ölçütü 1: geometriler uçtan uca mesh'lenir.

Her geometri için bağımsız referanslar:
    - sınır döngüsü sayısı (elle bilinen),
    - sınır kümelerinin düğümleri gerçekten o kenarda/yüzde mi (koordinattan),
    - düz kümelerin toplam uzunluğu/alanı (elle hesap),
    - mesh alanı / hacmi (analitik; CAD çekirdeğinden OKUNMAZ).
"""

import math

import numpy as np
import pytest

pytest.importorskip("gmsh")

import test_hat_ortak as ortak                              # noqa: E402
from spine_mesh import geometry, mesh                       # noqa: E402
from spine_mesh.boundary import (boundary_loops, boundary_shells,   # noqa: E402
                                 count_boundary_loops, loop_signed_areas)
from spine_mesh.geometry import GeometryError               # noqa: E402
from spine_mesh.model import CELL_TYPES, FACET_TYPES        # noqa: E402

TOL = 1e-12       # koordinat karşılaştırma payı [m]; parçalar 0,1 m mertebesinde


def set_measure(model, name):
    """Bir kümenin köşe düğümlerinden hesaplanan toplam uzunluğu / alanı."""
    f = model.boundary_sets[name]
    p = model.points
    if model.dim == 2:
        return float(np.linalg.norm(p[f[:, 1]] - p[f[:, 0]], axis=1).sum())
    cross = np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]])
    return float(0.5 * np.linalg.norm(cross, axis=1).sum())


# ---------------------------------------------------------------------------
# Delikli plaka
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("order, cell_type", [(1, "triangle"), (2, "triangle6")])
def test_delikli_plaka_uctan_uca(order, cell_type):
    m = ortak.plate(order=order)
    assert m.cell_type == cell_type and m.dim == 2
    assert m.points.dtype == np.float64 and m.points.shape[1] == 3
    assert m.cells.dtype == np.int64 and m.cells.shape[1] == CELL_TYPES[cell_type][1]
    assert np.all(m.points[:, 2] == 0.0)
    assert set(m.boundary_sets) == {"sol_kenar", "sag_kenar", "alt_kenar",
                                    "ust_kenar", "delik"}
    # Dış sınır + delik: iki döngü (eski kod yalnız birini buluyordu, M5).
    assert count_boundary_loops(m) == 2
    assert m.meta["boundary"]["n_loops"] == 2


def test_delikli_plaka_kumeler_dogru_yerde():
    m = ortak.plate()
    p = m.points
    w, h, r = ortak.PLATE["width"], ortak.PLATE["height"], ortak.PLATE["hole_radius"]
    assert np.all(np.abs(p[m.set_nodes("sol_kenar"), 0]) <= TOL)
    assert np.all(np.abs(p[m.set_nodes("sag_kenar"), 0] - w) <= TOL)
    assert np.all(np.abs(p[m.set_nodes("alt_kenar"), 1]) <= TOL)
    assert np.all(np.abs(p[m.set_nodes("ust_kenar"), 1] - h) <= TOL)
    # Delik düğümleri (eğri kenarlı elemanda orta düğümler de) çemberin üstünde.
    d = np.linalg.norm(p[m.set_nodes("delik"), :2] - [w / 2, h / 2], axis=1)
    assert np.all(np.abs(d - r) <= TOL)
    # Düz kenarların uzunluğu tam; delik çokgeni çemberden kısa ama yakın.
    assert set_measure(m, "sol_kenar") == pytest.approx(h, rel=1e-12)
    assert set_measure(m, "ust_kenar") == pytest.approx(w, rel=1e-12)
    hole = set_measure(m, "delik")
    assert 0.99 * 2 * math.pi * r < hole < 2 * math.pi * r


def test_delikli_plaka_dongu_alanlari():
    """Dış döngü saat yönünün tersine (+), delik saat yönünde (−) dolaşır."""
    m = ortak.plate(order=1)
    loops = boundary_loops(m.cells, m.cell_type)
    areas = sorted(loop_signed_areas(m.points, loops))
    w, h, r = ortak.PLATE["width"], ortak.PLATE["height"], ortak.PLATE["hole_radius"]
    assert areas[1] == pytest.approx(w * h, rel=1e-12)
    assert -math.pi * r ** 2 < areas[0] < -0.99 * math.pi * r ** 2
    # Döngü alanlarının toplamı = birinci derece mesh'in alanı.
    assert sum(areas) == pytest.approx(mesh.mesh_measure(m), rel=1e-12)


def test_delik_cevresi_siklastirilir():
    """Delik üzerindeki kenarlar küresel boyutun belirgin altında."""
    size = 0.01
    m = ortak.plate(size=size, order=1)
    p = m.points
    f = m.boundary_sets["delik"]
    hole_edge = np.linalg.norm(p[f[:, 1]] - p[f[:, 0]], axis=1).max()
    f = m.boundary_sets["sol_kenar"]
    far_edge = np.linalg.norm(p[f[:, 1]] - p[f[:, 0]], axis=1).mean()
    assert hole_edge < 0.5 * size
    assert far_edge > 0.6 * size
    # Sıklaştırma kapatılırsa delik kenarları küresel boyuta yaklaşır.
    coarse = mesh.build_mesh(geometry.plate_with_hole(**ortak.PLATE), size=size,
                             order=1, refine_ratio=1.0, elements_per_circle=0)
    f = coarse.boundary_sets["delik"]
    assert np.linalg.norm(coarse.points[f[:, 1]] - coarse.points[f[:, 0]],
                          axis=1).mean() > 0.6 * size


# ---------------------------------------------------------------------------
# Çentikli plaka
# ---------------------------------------------------------------------------

def test_centikli_plaka_uctan_uca():
    m = ortak.notch()
    assert m.cell_type == "triangle6"
    assert set(m.boundary_sets) == {"sol_kenar", "sag_kenar", "alt_kenar",
                                    "ust_kenar", "centik"}
    assert count_boundary_loops(m) == 1          # çentik dış sınırın parçası
    w, h = ortak.NOTCH["width"], ortak.NOTCH["height"]
    d, r = ortak.NOTCH["notch_depth"], ortak.NOTCH["notch_radius"]
    p = m.points
    # Üst kenar çentiğin iki yanında iki parça: toplam uzunluk w − 2r.
    assert set_measure(m, "ust_kenar") == pytest.approx(w - 2 * r, rel=1e-12)
    assert np.all(np.abs(p[m.set_nodes("ust_kenar"), 1] - h) <= TOL)
    # Çentik düğümleri: ya yanaklarda (x = w/2 ± r) ya dip yayında.
    c = p[m.set_nodes("centik")]
    on_flank = np.abs(np.abs(c[:, 0] - w / 2) - r) <= TOL
    on_root = np.abs(np.linalg.norm(c[:, :2] - [w / 2, h - d + r], axis=1) - r) <= TOL
    assert np.all(on_flank | on_root)
    assert c[:, 1].min() == pytest.approx(h - d, abs=1e-9)      # dip noktası
    assert m.meta["measure"] == pytest.approx(ortak.NOTCH_AREA, rel=1e-5)


def test_centik_derinligi_yaricapa_esit():
    """d = r: yanak yok, çentik yalnız yarım daire."""
    spec = geometry.notched_plate(0.2, 0.1, notch_depth=0.01, notch_radius=0.01)
    m = mesh.build_mesh(spec, size=0.01, order=2)
    exact = 0.2 * 0.1 - 0.5 * math.pi * 0.01 ** 2
    assert m.meta["measure"] == pytest.approx(exact, rel=1e-5)
    assert count_boundary_loops(m) == 1


# ---------------------------------------------------------------------------
# L braket
# ---------------------------------------------------------------------------

def test_l_keskin_koseli_uctan_uca():
    m = ortak.bracket()
    assert set(m.boundary_sets) == {"alt_kenar", "sol_kenar", "sag_uc", "ust_uc",
                                    "ic_yatay", "ic_dusey"}
    assert count_boundary_loops(m) == 1
    a, b, t = ortak.LEG["leg_x"], ortak.LEG["leg_y"], ortak.LEG["thickness"]
    for name, exact in [("alt_kenar", a), ("sol_kenar", b), ("sag_uc", t),
                        ("ust_uc", t), ("ic_yatay", a - t), ("ic_dusey", b - t)]:
        assert set_measure(m, name) == pytest.approx(exact, rel=1e-12), name
    p = m.points
    assert np.all(np.abs(p[m.set_nodes("ic_yatay"), 1] - t) <= TOL)
    assert np.all(np.abs(p[m.set_nodes("ic_dusey"), 0] - t) <= TOL)


def test_l_yuvarlatilmis_uctan_uca():
    r = 0.005
    m = ortak.bracket(fillet_radius=r)
    assert "ic_kose" in m.boundary_sets
    assert count_boundary_loops(m) == 1
    t = ortak.LEG["thickness"]
    # Yuvarlatma yayı GERÇEKTEN var: düğümleri (t+r, t+r) merkezli r çemberinde.
    c = m.points[m.set_nodes("ic_kose")]
    assert len(c) >= 3
    assert np.all(np.abs(np.linalg.norm(c[:, :2] - [t + r, t + r], axis=1) - r) <= TOL)
    # İç kenarlar yay kadar kısaldı.
    assert set_measure(m, "ic_yatay") == pytest.approx(ortak.LEG["leg_x"] - t - r, rel=1e-12)
    assert set_measure(m, "ic_dusey") == pytest.approx(ortak.LEG["leg_y"] - t - r, rel=1e-12)


# ---------------------------------------------------------------------------
# 3B delikli blok
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("order, cell_type", [(1, "tetra"), (2, "tetra10")])
def test_delikli_blok_uctan_uca(order, cell_type):
    m = ortak.block(order=order)
    assert m.cell_type == cell_type and m.dim == 3
    assert m.cells.shape[1] == CELL_TYPES[cell_type][1]
    assert set(m.boundary_sets) == {"sol_yuz", "sag_yuz", "on_yuz", "arka_yuz",
                                    "alt_yuz", "ust_yuz", "delik"}
    assert m.meta["facet_type"] == FACET_TYPES[cell_type]
    # Tek kapalı kabuk; boydan boya delik Euler karakteristiğini 2'den 0'a indirir.
    shells = boundary_shells(m.cells, m.cell_type)
    assert len(shells) == 1 and count_boundary_loops(m) == 1
    assert shells[0].euler == 0 and shells[0].genus == 1


def test_delikli_blok_kumeler_dogru_yerde():
    m = ortak.block()
    p = m.points
    ln, w, h, r = (ortak.BLOCK[k] for k in ("length", "width", "height", "hole_radius"))
    for name, axis, value in [("sol_yuz", 0, 0.0), ("sag_yuz", 0, ln),
                              ("on_yuz", 1, 0.0), ("arka_yuz", 1, w),
                              ("alt_yuz", 2, 0.0), ("ust_yuz", 2, h)]:
        assert np.all(np.abs(p[m.set_nodes(name), axis] - value) <= TOL), name
    d = np.linalg.norm(p[m.set_nodes("delik"), :2] - [ln / 2, w / 2], axis=1)
    assert np.all(np.abs(d - r) <= TOL)
    # Düz yüzlerin alanı: yan yüzler tam; alt/üst yüz delik çokgeni kadar eksik.
    assert set_measure(m, "sol_yuz") == pytest.approx(w * h, rel=1e-12)
    assert set_measure(m, "on_yuz") == pytest.approx(ln * h, rel=1e-12)
    top = set_measure(m, "ust_yuz")
    assert ln * w - math.pi * r ** 2 < top < ln * w - 0.97 * math.pi * r ** 2


def test_yuz_normalleri_disari_bakar():
    """Sınır yüzlerinin köşe sırası: normal (sağ el kuralı) parçadan dışarı."""
    m = ortak.block(order=1)
    p = m.points
    expected = {"sol_yuz": [-1, 0, 0], "sag_yuz": [1, 0, 0], "on_yuz": [0, -1, 0],
                "arka_yuz": [0, 1, 0], "alt_yuz": [0, 0, -1], "ust_yuz": [0, 0, 1]}
    for name, direction in expected.items():
        f = m.boundary_sets[name]
        n = np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]])
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        assert np.allclose(n, direction, atol=1e-9), name
    # Gauss (ıraksama) teoremi: kapalı yüzeyde ∮ x·n dA / 3 = hacim.
    total = 0.0
    for f in m.boundary_sets.values():
        normal_area = 0.5 * np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]])
        total += np.einsum("ij,ij->", p[f].mean(axis=1), normal_area) / 3.0
    assert total == pytest.approx(mesh.mesh_measure(m), rel=1e-10)


def test_kenar_yonu_parca_solda():
    """2B sınır kenarları: ∮ (x dy − y dx) / 2 = alan (Green teoremi)."""
    m = ortak.plate(order=1)
    p = m.points
    total = 0.0
    for f in m.boundary_sets.values():
        a, b = p[f[:, 0]], p[f[:, 1]]
        total += 0.5 * np.sum(a[:, 0] * b[:, 1] - b[:, 0] * a[:, 1])
    assert total == pytest.approx(mesh.mesh_measure(m), rel=1e-12)


# ---------------------------------------------------------------------------
# Girdi denetimi ve gmsh oturumu
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("make", [
    lambda: geometry.plate_with_hole(0.2, 0.1, 0.06),             # delik kenarı aşıyor
    lambda: geometry.plate_with_hole(0.2, -0.1, 0.01),
    lambda: geometry.notched_plate(0.2, 0.1, 0.005, 0.01),        # d < r
    lambda: geometry.notched_plate(0.2, 0.1, 0.2, 0.01),          # plakayı kesiyor
    lambda: geometry.l_bracket(0.1, 0.08, 0.02, fillet_radius=0.07),
    lambda: geometry.l_bracket(0.1, 0.08, 0.02, outer_radius=0.03),
    lambda: geometry.l_bracket(0.1, 0.08, 0.2),
    lambda: geometry.block_with_hole(0.1, 0.06, 0.02, 0.03),
])
def test_gecersiz_olcu_hata_verir(make):
    with pytest.raises(GeometryError):
        make()


@pytest.mark.parametrize("kwargs", [dict(size=0.0), dict(size=-1.0),
                                    dict(size=0.01, order=3),
                                    dict(size=0.01, refine_ratio=0.0)])
def test_gecersiz_mesh_ayari_hata_verir(kwargs):
    with pytest.raises(mesh.MeshError):
        mesh.build_mesh(geometry.plate_with_hole(**ortak.PLATE), **kwargs)


def test_oturum_hata_sonrasi_kapanir():
    import gmsh
    with pytest.raises(RuntimeError, match="deneme"):
        with geometry.gmsh_session():
            assert gmsh.isInitialized()
            raise RuntimeError("deneme")
    assert not gmsh.isInitialized()
    # Ardından normal iş yapılabiliyor.
    assert ortak.plate(order=1).meta["n_cells"] > 0


def test_ic_ice_oturum_hata_verir():
    import gmsh
    with geometry.gmsh_session():
        with pytest.raises(GeometryError, match="ikinci bir gmsh oturumu"):
            with geometry.gmsh_session():
                pass
        assert gmsh.isInitialized()          # dıştaki oturum bozulmadı
    assert not gmsh.isInitialized()


def test_baskasinin_actigi_gmsh_ezilmez():
    import gmsh
    gmsh.initialize(readConfigFiles=False, interruptible=False)
    try:
        gmsh.model.add("baskasinin_modeli")
        with pytest.raises(GeometryError, match="başka bir kod"):
            mesh.build_mesh(geometry.plate_with_hole(**ortak.PLATE), size=0.02)
        assert gmsh.isInitialized()
        assert gmsh.model.getCurrent() == "baskasinin_modeli"
    finally:
        gmsh.finalize()


def test_msh_dosyasi_yazilir(tmp_path):
    meshio = pytest.importorskip("meshio")
    path = tmp_path / "plaka.msh"
    m = mesh.build_mesh(geometry.plate_with_hole(**ortak.PLATE), size=0.02,
                        order=2, msh_path=path)
    # Bağımsız okuyucu (meshio) aynı eleman sayısını ve fiziksel grup adlarını görür.
    read = meshio.read(path)
    assert len(read.cells_dict["triangle6"]) == m.meta["n_cells"]
    assert set(m.boundary_sets) <= set(read.field_data)
    assert len(read.cells_dict["line3"]) == sum(len(v) for v in m.boundary_sets.values())
