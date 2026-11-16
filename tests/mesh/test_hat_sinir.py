"""
Sınır kümeleri: bütün döngüler bulunur, her sınır elemanı TAM OLARAK bir
kümededir, kümesiz sınır hatadır (M0 çıkış ölçütü 2'nin ilk maddesi).

Referanslar elle kurulmuş mesh'lerden gelir (kare, kare çerçeve, tek
dörtyüzlü, iki dörtyüzlü): sınır elemanı sayısı ve döngü sayısı kâğıt
üstünde bellidir.
"""

import numpy as np
import pytest

pytest.importorskip("gmsh")

import test_hat_ortak as ortak                              # noqa: E402
from spine_mesh import geometry, mesh                       # noqa: E402
from spine_mesh.boundary import (BoundaryError, assign_boundary_sets,   # noqa: E402
                                 boundary_loops, boundary_shells,
                                 check_boundary_cover, cylinder,
                                 extract_boundary_facets, in_box,
                                 loop_signed_areas, nearest, normal, plane_at,
                                 plane_max, plane_min, remaining)
from spine_mesh.mesh import make_mesh_model                 # noqa: E402
from spine_mesh.model import MeshModel                      # noqa: E402

pytestmark = pytest.mark.filterwarnings("ignore::spine_mesh.mesh.MeshQualityWarning")


# ---------------------------------------------------------------------------
# Bağlantıdan sınır çıkarma
# ---------------------------------------------------------------------------

def test_karenin_dort_sinir_kenari():
    p, c, _ = ortak.unit_square()
    facets = extract_boundary_facets(c, "triangle")
    # Köşegen (0-2) iki elemana ait, sınırda değil.
    assert sorted(map(tuple, np.sort(facets, axis=1).tolist())) == \
        [(0, 1), (0, 3), (1, 2), (2, 3)]
    loops = boundary_loops(c, "triangle")
    assert len(loops) == 1 and len(loops[0]) == 4
    assert loop_signed_areas(p, loops) == pytest.approx([1.0])     # saat yönünün tersi


def test_cercevede_iki_dongu():
    """Eski kodun kaçırdığı durum (denetim M5): delik ayrı bir döngüdür."""
    p, c, _ = ortak.square_frame()
    loops = boundary_loops(c, "triangle")
    assert len(loops) == 2
    areas = sorted(loop_signed_areas(p, loops))
    assert areas == pytest.approx([-1.0, 9.0])      # delik saat yönünde, dış ters yönde
    assert len(extract_boundary_facets(c, "triangle")) == 8


def test_dortyuzlu_sinir_yuzleri():
    p, c, _ = ortak.unit_tetra()
    assert len(extract_boundary_facets(c, "tetra")) == 4
    shells = boundary_shells(c, "tetra")
    assert len(shells) == 1 and shells[0].euler == 2 and shells[0].genus == 0
    # Ortak yüzle yapışık iki dörtyüzlü: 6 sınır yüzü, ortak yüz içeride.
    p2 = np.vstack([p, [[1.0, 1.0, 1.0]]])
    c2 = np.array([[0, 1, 2, 3], [1, 2, 3, 4]])
    facets = extract_boundary_facets(c2, "tetra")
    assert len(facets) == 6
    assert (1, 2, 3) not in set(map(tuple, np.sort(facets[:, :3], axis=1).tolist()))
    # Hacim: birim dörtyüzlü 1/6 + ikinci dörtyüzlü 1/3 (det = 2).
    m = make_mesh_model(p2, c2, "tetra", {"hepsi": facets})
    assert m.meta["measure"] == pytest.approx(0.5, abs=1e-15)
    assert m.meta["boundary"] == {"n_loops": 1, "euler": [2]}


def test_iki_ayri_govde_iki_kabuk():
    p, c, _ = ortak.unit_tetra()
    p2 = np.vstack([p, p + [5.0, 0.0, 0.0]])
    c2 = np.vstack([c, c + 4])
    assert [s.euler for s in boundary_shells(c2, "tetra")] == [2, 2]
    m = make_mesh_model(p2, c2, "tetra", {"hepsi": extract_boundary_facets(c2, "tetra")})
    assert m.meta["boundary"] == {"n_loops": 2, "euler": [2, 2]}
    assert m.meta["measure"] == pytest.approx(2.0 / 6.0, abs=1e-15)


def test_ikinci_derece_sinir_elemani_bicimi():
    p, c, _ = ortak.square_frame()
    p2, c2, mids = ortak.to_second_order(p, c, "triangle6")
    facets = extract_boundary_facets(c2, "triangle6")
    assert facets.shape == (8, 3)
    for a, b, mid in facets.tolist():
        assert mids[(min(a, b), max(a, b))] == mid
    assert len(boundary_loops(c2, "triangle6")) == 2


def test_ust_uste_binen_eleman_hata_verir():
    _, c, _ = ortak.unit_square()
    with pytest.raises(BoundaryError, match="ikiden çok elemana"):
        extract_boundary_facets(np.vstack([c, [[0, 2, 1]]]), "triangle")


# ---------------------------------------------------------------------------
# Kümesiz sınır → hata
# ---------------------------------------------------------------------------

def test_kumesiz_sinir_elemani_hata_verir():
    """Delik döngüsü hiçbir kümede değil: sessiz ankastre YOK, hata var."""
    p, c, s = ortak.square_frame()
    with pytest.raises(BoundaryError, match="4 sınır elemanı hiçbir kümede değil"):
        make_mesh_model(p, c, "triangle", {"dis": s["dis"]})


def test_tek_kumesiz_kenar_yeri_ile_bildirilir():
    p, c, s = ortak.unit_square()
    del s["ust"]
    with pytest.raises(BoundaryError) as err:
        make_mesh_model(p, c, "triangle", s)
    assert "1 sınır elemanı hiçbir kümede değil" in str(err.value)
    assert "(0.5, 1, 0)" in str(err.value)          # eksik kenarın merkezi


def test_hic_kume_yoksa_hata_verir():
    p, c, _ = ortak.unit_square()
    with pytest.raises(BoundaryError, match="hiç sınır kümesi yok"):
        make_mesh_model(p, c, "triangle", {})


def test_iki_kumede_birden_olan_kenar_hata_verir():
    p, c, s = ortak.unit_square()
    s["fazla"] = np.array([[1, 0]])                 # 'alt' ile aynı kenar, ters yönde
    with pytest.raises(BoundaryError, match="birden çok kez"):
        make_mesh_model(p, c, "triangle", s)


def test_sinirda_olmayan_kenar_kumede_olamaz():
    p, c, s = ortak.unit_square()
    s["kosegen"] = np.array([[0, 2]])
    with pytest.raises(BoundaryError, match="sınırında değil"):
        make_mesh_model(p, c, "triangle", s)


def test_yanlis_orta_dugumlu_sinir_elemani_hata_verir():
    p, c, s = ortak.unit_square()
    p2, c2, mids = ortak.to_second_order(p, c, "triangle6")
    sets = {n: np.array([[a, b, mids[(min(a, b), max(a, b))]] for a, b in v.tolist()])
            for n, v in s.items()}
    assert make_mesh_model(p2, c2, "triangle6", sets).meta["n_nodes"] == 9
    sets["alt"] = np.array([[0, 1, mids[(0, 2)]]])  # orta düğüm köşegenden alınmış
    with pytest.raises(BoundaryError, match="orta düğümleri"):
        make_mesh_model(p2, c2, "triangle6", sets)


def test_gecersiz_kume_adi_hata_verir():
    p, c, s = ortak.unit_square()
    s["üst kenar"] = s.pop("ust")
    with pytest.raises(BoundaryError, match="geçersiz"):
        make_mesh_model(p, c, "triangle", s)


def test_kume_yonu_ve_sirasi_baglantidan_alinir():
    """Bildirim ters yönlü ve karışık sıralı olsa da küme içeriği mesh'ten gelir."""
    p, c, s = ortak.square_frame()
    shuffled = {"dis": s["dis"][::-1, ::-1], "delik": s["delik"][[2, 0, 3, 1]]}
    out = assign_boundary_sets(c, "triangle", shuffled)
    ref = assign_boundary_sets(c, "triangle", s)
    for name in s:
        assert np.array_equal(out[name], ref[name])


def test_uretilen_her_meshte_kapsama_tam():
    for m in (ortak.plate(), ortak.notch(), ortak.bracket(fillet_radius=0.005),
              ortak.block()):
        check_boundary_cover(m)
        n_named = sum(len(v) for v in m.boundary_sets.values())
        assert n_named == len(extract_boundary_facets(m.cells, m.cell_type))


def test_kor_nokta_kumesi_silinmis_model_yakalanir():
    """Üretilmiş bir modelden 'delik' kümesi çıkarılırsa denetim kırmızıya düşer."""
    m = ortak.plate(order=1)
    sets = {k: v for k, v in m.boundary_sets.items() if k != "delik"}
    broken = MeshModel(m.points, m.cells, m.cell_type, sets, m.mesh_id)
    with pytest.raises(BoundaryError, match="hiçbir kümede değil"):
        check_boundary_cover(broken)


# ---------------------------------------------------------------------------
# Seçiciler (CAD düzeyi)
# ---------------------------------------------------------------------------

def _plate_spec(sets):
    return geometry.plate_with_hole(**ortak.PLATE).with_sets(sets)


def test_secicilerle_kume_kurma_2b():
    w, h, r = (ortak.PLATE[k] for k in ("width", "height", "hole_radius"))
    spec = _plate_spec({
        "tutulan": plane_min("x"),
        "yuklu": normal((1, 0, 0)),
        "delik": nearest((w / 2 + r, h / 2)),
        "alt": plane_at("y", 0.0),
        "ust": in_box((0.0, h), (w, h)),
    })
    m = mesh.build_mesh(spec, size=0.02, order=1)
    p = m.points
    assert np.allclose(p[m.set_nodes("tutulan"), 0], 0.0, atol=1e-12)
    assert np.allclose(p[m.set_nodes("yuklu"), 0], w, atol=1e-12)
    assert np.allclose(p[m.set_nodes("alt"), 1], 0.0, atol=1e-12)
    assert np.allclose(p[m.set_nodes("ust"), 1], h, atol=1e-12)
    d = np.linalg.norm(p[m.set_nodes("delik"), :2] - [w / 2, h / 2], axis=1)
    assert np.allclose(d, r, atol=1e-12)


def test_remaining_geri_kalani_alir():
    spec = _plate_spec({"tutulan": plane_min("x"), "serbest": remaining()})
    m = mesh.build_mesh(spec, size=0.02, order=1)
    assert set(m.boundary_sets) == {"tutulan", "serbest"}
    # Geri kalan = 3 düz kenar + delik; düğümlerinin hiçbiri x = 0'ın İÇİNDE değil.
    assert len(boundary_loops(m.cells, m.cell_type)) == 2
    assert len(m.boundary_sets["serbest"]) + len(m.boundary_sets["tutulan"]) == \
        len(extract_boundary_facets(m.cells, m.cell_type))


def test_ortulmeyen_sinir_cad_duzeyinde_hata_verir():
    """Delik için küme yazılmamış: mesh üretilmeden, adıyla hata."""
    spec = _plate_spec({"sol": plane_min("x"), "sag": plane_max("x"),
                        "alt": plane_min("y"), "ust": plane_max("y")})
    with pytest.raises(BoundaryError) as err:
        mesh.build_mesh(spec, size=0.02)
    assert "1 sınır hiçbir kümede değil" in str(err.value)
    assert "yarıçap 0.02 m" in str(err.value)


def test_kume_tanimsiz_tarif_hata_verir():
    with pytest.raises(BoundaryError, match="Hiç sınır kümesi tanımlanmamış"):
        mesh.build_mesh(_plate_spec({}), size=0.02)


def test_bos_secici_hata_verir():
    spec = _plate_spec({"delik": cylinder(0.5), "kalan": remaining()})
    with pytest.raises(BoundaryError, match="hiçbir sınırı seçmedi"):
        mesh.build_mesh(spec, size=0.02)


def test_cakisan_seciciler_hata_verir():
    spec = _plate_spec({"sol": plane_min("x"), "sol_yine": normal((-1, 0, 0)),
                        "kalan": remaining()})
    with pytest.raises(BoundaryError, match="hem 'sol' hem 'sol_yine'"):
        mesh.build_mesh(spec, size=0.02)


def test_en_yakin_secici_esitlikte_hata_verir():
    # (0, 0) köşesi sol ve alt kenara eşit uzaklıkta.
    spec = _plate_spec({"kose": nearest((0.0, 0.0)), "kalan": remaining()})
    with pytest.raises(BoundaryError, match="eşit uzaklıkta"):
        mesh.build_mesh(spec, size=0.02)


def test_en_yakin_secici_delik_icindeki_noktada_calisir():
    """Nokta deliğin ortasında: en yakın sınır delik çemberidir (uzaklık r)."""
    w, h = ortak.PLATE["width"], ortak.PLATE["height"]
    spec = _plate_spec({"delik": nearest((w / 2 + 0.001, h / 2)), "kalan": remaining()})
    m = mesh.build_mesh(spec, size=0.02, order=1)
    d = np.linalg.norm(m.points[m.set_nodes("delik"), :2] - [w / 2, h / 2], axis=1)
    assert np.allclose(d, ortak.PLATE["hole_radius"], atol=1e-12)


@pytest.mark.parametrize("make", [
    lambda: plane_min("w"), lambda: cylinder(-1.0),
    lambda: in_box((0, 0), (1, 1, 1)), lambda: in_box((1, 1), (0, 0)),
    lambda: normal((0, 0, 0)), lambda: nearest((1.0,)),
])
def test_gecersiz_secici_hata_verir(make):
    with pytest.raises(BoundaryError):
        make()


def test_iki_remaining_hata_verir():
    spec = _plate_spec({"a": remaining(), "b": remaining()})
    with pytest.raises(BoundaryError, match="yalnız bir kümede"):
        mesh.build_mesh(spec, size=0.02)


def test_yuz_haritasi_okunur():
    spec = geometry.inspect_geometry(geometry.block_with_hole(**ortak.BLOCK))
    assert len(spec.faces) == 7
    assert spec.size == pytest.approx((0.1, 0.06, 0.02), abs=1e-12)
    hole = [f for f in spec.faces if f.radius is not None]
    assert len(hole) == 1 and hole[0].radius == pytest.approx(0.01, rel=1e-9)
    flat = [f for f in spec.faces if f.flat]
    assert len(flat) == 6
    # Altı düz yüzün dış normalleri ±x, ±y, ±z; toplamları sıfır.
    normals = np.array([f.normal for f in flat])
    assert np.allclose(np.abs(normals).sum(axis=1), 1.0)
    assert np.allclose(normals.sum(axis=0), 0.0)
    assert "yarıçap 0.01 m" in spec.summary() and "100 × 60 × 20 mm" in spec.summary()
