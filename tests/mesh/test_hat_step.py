"""
STEP içe aktarma ve birim (M0 çıkış ölçütü 1'in beşinci geometrisi ve
ölçüt 2'nin "belirtilmemiş birim hata verir" maddesi).

İndirilmiş gerçek parça bu aşamada yok (M2'de). STEP yolu, gmsh'le üretilip
STEP'e yazılan ve geri okunan delikli blokla sınanır; referans, bloğun
bilinen ölçüleri ve analitik hacmidir.

Üç dosya türü kurulur:
    mm dosyası      sayılar milimetre (100 × 60 × 20), başlık milimetre → tutarlı
    tuzak dosyası   sayılar metre (0,1 × 0,06 × 0,02), başlık milimetre
                    (gmsh'in kendi yazdığı ham dosya; plan §3.3'teki prob)
    metre dosyası   sayılar metre, başlık metre (`write_step`) → tutarlı
"""

import logging

import numpy as np
import pytest

gmsh = pytest.importorskip("gmsh")

import test_hat_ortak as ortak                              # noqa: E402
from spine_mesh import geometry, mesh                       # noqa: E402
from spine_mesh.boundary import (BoundaryError, boundary_shells, cylinder,   # noqa: E402
                                 in_box, nearest, normal, plane_max,
                                 plane_min, remaining)
from spine_mesh.card import check_card                      # noqa: E402
from spine_mesh.geometry import GeometryError, import_step, read_step_length_unit   # noqa: E402
from spine_mesh.model import CardError                      # noqa: E402

pytestmark = pytest.mark.filterwarnings("ignore::spine_mesh.mesh.MeshQualityWarning")

SIZE_M = (0.1, 0.06, 0.02)          # bloğun gerçek boyutu [m]
RADIUS_M = 0.01


def _write_raw(spec, path):
    """gmsh'in ham STEP çıktısı: sayılar olduğu gibi, başlık her zaman milimetre."""
    with geometry.gmsh_session():
        spec.builder()
        gmsh.model.occ.synchronize()
        gmsh.write(str(path))
    return path


@pytest.fixture(scope="module")
def step_dir(tmp_path_factory):
    return tmp_path_factory.mktemp("step")


@pytest.fixture(scope="module")
def mm_file(step_dir):
    """Sayıları milimetre olan blok (100 × 60 × 20, delik r = 10); başlık mm."""
    return _write_raw(geometry.block_with_hole(100.0, 60.0, 20.0, 10.0),
                      step_dir / "blok_mm.step")


@pytest.fixture(scope="module")
def trap_file(step_dir):
    """Sayıları metre olan blok; başlık yine de milimetre diyor."""
    return _write_raw(geometry.block_with_hole(**ortak.BLOCK), step_dir / "blok_tuzak.step")


@pytest.fixture(scope="module")
def metre_file(step_dir):
    path = step_dir / "blok_metre.step"
    geometry.write_step(geometry.block_with_hole(**ortak.BLOCK), path)
    return path


SETS = {
    "tutulan": plane_min("x"),                        # "x'in en küçük olduğu yüz"
    "delik": cylinder(RADIUS_M),                      # yarıçapı 10 mm olan silindir
    "ust": normal((0, 0, 1)),                         # dış normali +z
    "yuklu": nearest((0.1, 0.03, 0.01)),              # noktaya en yakın yüz (x = 0,1)
    "on": in_box((0.0, 0.0, 0.0), (0.1, 0.0, 0.02)),  # y = 0 yüzünü saran kutu
    "serbest": remaining(),                           # geri kalan: alt ve arka yüz
}


# ---------------------------------------------------------------------------
# Birim
# ---------------------------------------------------------------------------

def test_birimsiz_step_hata_verir(mm_file):
    with pytest.raises(GeometryError, match="birim .unit. yazılmadı"):
        import_step(mm_file)
    with pytest.raises(GeometryError, match="birim .unit. yazılmadı"):
        import_step(mm_file, unit=None)


@pytest.mark.parametrize("unit", ["inch", "MM", "cm", 1e-3])
def test_taninmayan_birim_hata_verir(mm_file, unit):
    with pytest.raises(GeometryError, match="içinden olmalı"):
        import_step(mm_file, unit=unit)


def test_baslik_birimi_okunur(mm_file, trap_file, metre_file):
    assert read_step_length_unit(mm_file) == "mm"
    assert read_step_length_unit(trap_file) == "mm"      # gmsh hep mm yazar
    assert read_step_length_unit(metre_file) == "m"


def test_mm_dosyasi_metreye_cevrilir(mm_file, caplog):
    with caplog.at_level(logging.INFO, logger="spine_mesh"):
        spec = import_step(mm_file, unit="mm")
    # Dosyadaki 100 × 60 × 20 [mm] → 0,1 × 0,06 × 0,02 [m].
    assert spec.size == pytest.approx(SIZE_M, abs=1e-9)
    assert spec.bbox_min == pytest.approx((0.0, 0.0, 0.0), abs=1e-9)
    assert spec.dim == 3 and len(spec.faces) == 7
    # Kutu boyutu kullanıcıya gösterilir: hem dönen özet hem günlük.
    assert "Kutu boyutu: 100 × 60 × 20 mm" in spec.summary()
    assert "Birim beyanı: mm; dosya başlığındaki birim: mm." in spec.summary()
    assert "Kutu boyutu: 100 × 60 × 20 mm" in caplog.text
    assert "UYARI" not in spec.summary()


def test_metre_dosyasi_gidis_donus(metre_file):
    spec = import_step(metre_file, unit="m")
    assert spec.size == pytest.approx(SIZE_M, abs=1e-9)
    holes = [f for f in spec.faces if f.radius is not None]
    assert len(holes) == 1 and holes[0].radius == pytest.approx(RADIUS_M, rel=1e-9)


def test_baslikla_celisen_beyan_hata_verir(trap_file, metre_file):
    """Sessiz ölçekleme yok: çelişki iki yorumun kutu boyutuyla bildirilir."""
    with pytest.raises(GeometryError) as err:
        import_step(trap_file, unit="m")
    text = str(err.value)
    assert "siz 'm' dediniz, dosya başlığı 'mm' diyor" in text
    assert "Beyana göre (m) kutu 100 × 60 × 20 mm" in text
    assert "başlığa göre (mm) kutu 0.1 × 0.06 × 0.02 mm" in text
    with pytest.raises(GeometryError, match="siz 'mm' dediniz, dosya başlığı 'm' diyor"):
        import_step(metre_file, unit="mm")


def test_celiskide_beyan_esas_alinabilir(trap_file, caplog):
    with caplog.at_level(logging.WARNING, logger="spine_mesh"):
        spec = import_step(trap_file, unit="m", on_header_conflict="declared")
    assert spec.size == pytest.approx(SIZE_M, abs=1e-9)
    assert any("UYARI: başlık beyanla çelişiyor" in n for n in spec.notes)
    assert "BEYAN esas alındı" in caplog.text


def test_plan_probu_tuzak_dosya_kutu_boyutuyla_gorunur(trap_file):
    """Plan §3.3 probu: 0,1'lik model milimetre başlığıyla yazılmış.

    Beyan "mm" başlıkla tutarlı olduğundan hata yoktur; parça 0,1 mm gelir.
    Bunu yakalayan tek şey gösterilen kutu boyutudur — o yüzden boyut her
    zaman döndürülür.
    """
    spec = import_step(trap_file, unit="mm")
    assert spec.size == pytest.approx((1e-4, 6e-5, 2e-5), abs=1e-9)
    assert "Kutu boyutu: 0.1 × 0.06 × 0.02 mm" in spec.summary()


def test_hedef_birimi_olmayan_oran_elle_olceklenir(mm_file, step_dir):
    """Başlık santimetre, beyan milimetre: OCC'de uygun hedef birim yok, parça
    elle ölçeklenir. Yüzeyler spline'a döner; düzlük, yarıçap ve normal yine
    ölçülür (seçiciler türe değil eğriliğe bakar)."""
    text = mm_file.read_text().replace("SI_UNIT(.MILLI.,.METRE.)", "SI_UNIT(.CENTI.,.METRE.)")
    path = step_dir / "blok_cm.step"
    path.write_text(text)
    assert read_step_length_unit(path) == "cm"
    spec = import_step(path, unit="mm", on_header_conflict="declared")
    assert spec.size == pytest.approx(SIZE_M, abs=1e-9)
    assert sum(f.flat for f in spec.faces) == 6
    assert [f.radius for f in spec.faces if f.radius is not None] == \
        pytest.approx([RADIUS_M], rel=1e-6)
    m = mesh.build_mesh(spec.with_sets(SETS), size=0.012, order=1)
    assert set(m.boundary_sets) == set(SETS)


def test_basliksiz_ya_da_bozuk_dosya_hata_verir(mm_file, step_dir, tmp_path):
    text = mm_file.read_text().replace("SI_UNIT(.MILLI.,.METRE.)", "SI_UNIT(.MICRO.,.METRE.)")
    odd = step_dir / "blok_mikron.step"
    odd.write_text(text)
    assert read_step_length_unit(odd) == "belirsiz"
    with pytest.raises(GeometryError, match="tanınmadı"):
        import_step(odd, unit="mm")
    empty = tmp_path / "bos.step"
    empty.write_text("ISO-10303-21;\nHEADER;\nENDSEC;\nDATA;\nENDSEC;\nEND-ISO-10303-21;\n")
    assert read_step_length_unit(empty) is None
    with pytest.raises(GeometryError, match="bulunamadı"):
        import_step(empty, unit="mm")
    with pytest.raises(GeometryError, match="STEP dosyası bulunamadı"):
        import_step(tmp_path / "yok.step", unit="mm")
    other = tmp_path / "parca.txt"
    other.write_text("x")
    with pytest.raises(GeometryError, match="uzantısı"):
        import_step(other, unit="mm")


# ---------------------------------------------------------------------------
# STEP'ten mesh: adsız yüzler seçicilerle adlandırılır
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def step_model(mm_file):
    return mesh.build_mesh(import_step(mm_file, unit="mm", sets=SETS),
                           size=0.012, order=2)


def test_step_uctan_uca(step_model):
    m = step_model
    assert m.cell_type == "tetra10"
    assert set(m.boundary_sets) == set(SETS)
    shells = boundary_shells(m.cells, m.cell_type)
    assert len(shells) == 1 and shells[0].euler == 0        # boydan boya tek delik
    assert m.meta["measure"] == pytest.approx(ortak.BLOCK_VOLUME, rel=1e-4)
    assert m.meta["bbox_max"] == pytest.approx(SIZE_M, abs=1e-9)
    assert m.meta["params"]["unit"] == "mm"


def test_step_secicileri_dogru_yuzleri_secer(step_model):
    m = step_model
    p = m.points
    tol = 1e-9
    assert np.all(np.abs(p[m.set_nodes("tutulan"), 0]) <= tol)
    assert np.all(np.abs(p[m.set_nodes("yuklu"), 0] - SIZE_M[0]) <= tol)
    assert np.all(np.abs(p[m.set_nodes("ust"), 2] - SIZE_M[2]) <= tol)
    assert np.all(np.abs(p[m.set_nodes("on"), 1]) <= tol)
    d = np.linalg.norm(p[m.set_nodes("delik"), :2] - [0.05, 0.03], axis=1)
    assert np.all(np.abs(d - RADIUS_M) <= tol)
    # Geri kalan iki yüz: alt (z = 0) ve arka (y = 0,06).
    rest = p[m.set_nodes("serbest")]
    assert np.all((np.abs(rest[:, 2]) <= tol) | (np.abs(rest[:, 1] - SIZE_M[1]) <= tol))
    assert np.any(np.abs(rest[:, 2]) > tol) and np.any(np.abs(rest[:, 1] - SIZE_M[1]) > tol)


def test_step_meshi_kart_denetiminden_gecer(step_model):
    card = {"units": "SI", "analysis": "linear_static", "model": "solid3d",
            "material": {"E": 70e9, "nu": 0.33},
            "boundary": {"tutulan": {"type": "fixed"},
                         "yuklu": {"type": "traction", "t": [1e6, 0, 0]},
                         "delik": {"type": "free"}, "ust": {"type": "free"},
                         "on": {"type": "free"}, "serbest": {"type": "free"}}}
    assert check_card(step_model, card).rigid_rank == 6
    del card["boundary"]["serbest"]
    with pytest.raises(CardError, match="koşulu yazılmamış"):
        check_card(step_model, card)


def test_step_mm_ve_metre_dosyasi_ayni_parcayi_verir(mm_file, metre_file, step_model):
    """Aynı parça iki birimle yazılmış: mesh'ler aynı boyutta ve aynı hacimde."""
    other = mesh.build_mesh(import_step(metre_file, unit="m", sets=SETS),
                            size=0.012, order=2)
    assert other.meta["measure"] == pytest.approx(step_model.meta["measure"], rel=1e-6)
    assert other.meta["n_cells"] == pytest.approx(step_model.meta["n_cells"], rel=0.05)


def test_adsiz_step_yuzleri_kumesiz_birakilamaz(mm_file):
    spec = import_step(mm_file, unit="mm")
    with pytest.raises(BoundaryError, match="Hiç sınır kümesi tanımlanmamış"):
        mesh.build_mesh(spec, size=0.012)
    partial = spec.with_sets({"tutulan": plane_min("x"), "yuklu": plane_max("x")})
    with pytest.raises(BoundaryError) as err:
        mesh.build_mesh(partial, size=0.012)
    assert "5 sınır hiçbir kümede değil" in str(err.value)
    assert "Cylinder" in str(err.value)             # eksik yüzler adıyla listelenir


def test_en_yakin_yuz_deligin_agzindaki_noktada(mm_file):
    """Nokta üst yüzdeki deliğin tam ortasında (z = üst). gmsh'in ham izdüşümü
    onu üst yüzün düzlemine (uzaklık 0) düşürür; ama orası deliktir. Kırpılmış
    yüze gerçek uzaklık r'dir ve delik silindiriyle eşittir → belirsizlik hatası.
    Nokta biraz aşağı alınınca en yakın yüz silindirdir."""
    spec = import_step(mm_file, unit="mm")
    tie = spec.with_sets({"sec": nearest((0.05, 0.03, 0.02)), "kalan": remaining()})
    with pytest.raises(BoundaryError, match="eşit uzaklıkta"):
        mesh.build_mesh(tie, size=0.012)
    inside = spec.with_sets({"sec": nearest((0.05, 0.03, 0.01)), "kalan": remaining()})
    # Delik ekseninde, yüksekliğin ortasında: silindire uzaklık r = 10 mm,
    # alt/üst yüzlerin deliksiz kısmına uzaklık √(r² + 10²) mm > r.
    m = mesh.build_mesh(inside, size=0.012, order=1)
    d = np.linalg.norm(m.points[m.set_nodes("sec"), :2] - [0.05, 0.03], axis=1)
    assert np.allclose(d, RADIUS_M, atol=1e-9)


def test_write_step_yanlis_uzantida_dosya_yazmaz(tmp_path):
    with pytest.raises(GeometryError, match="uzantısı"):
        geometry.write_step(geometry.block_with_hole(**ortak.BLOCK), tmp_path / "blok.txt")
    assert not (tmp_path / "blok.txt").exists()
