"""
Kart–mesh denetimi (M0 çıkış ölçütü 2): koşulu yazılmamış küme, uzayda
serbest kalan parça ve belirtilmemiş birim HATA verir.

Rijit cisim denetiminin referansı fizikten gelir: hangi kısıt hangi
hareketi engeller, kâğıt üstünde bellidir (ör. x = 0 kenarında u_x = 0,
x ötelemesini ve düzlem içi dönmeyi engeller, y ötelemesini engellemez).
"""

import copy

import numpy as np
import pytest

pytest.importorskip("gmsh")

import test_hat_ortak as ortak                              # noqa: E402
from spine_mesh.card import (CardReport, check_card, constrained_dofs,   # noqa: E402
                             rigid_body_modes)
from spine_mesh.mesh import make_mesh_model                 # noqa: E402
from spine_mesh.model import CardError, MeshModel           # noqa: E402

pytestmark = pytest.mark.filterwarnings("ignore::spine_mesh.mesh.MeshQualityWarning")

FREE = {"type": "free"}
FIXED = {"type": "fixed"}


def plate_card(**boundary):
    """Delikli plaka için kart; verilmeyen kümeler açıkça serbest yazılır."""
    bnd = {name: FREE for name in ("sol_kenar", "sag_kenar", "alt_kenar",
                                   "ust_kenar", "delik")}
    bnd.update(boundary)
    return {"units": "SI", "analysis": "linear_static", "model": "plane_stress",
            "thickness": 0.002, "material": {"E": 70e9, "nu": 0.33},
            "boundary": bnd}


def block_card(**boundary):
    bnd = {name: FREE for name in ("sol_yuz", "sag_yuz", "on_yuz", "arka_yuz",
                                   "alt_yuz", "ust_yuz", "delik")}
    bnd.update(boundary)
    return {"units": "SI", "analysis": "linear_static", "model": "solid3d",
            "material": {"E": 210e9, "nu": 0.3}, "boundary": bnd}


PULL_X = {"type": "traction", "t": [1.0e6, 0.0, 0.0]}


def sym(axis):
    n = [0, 0, 0]
    n["xyz".index(axis)] = 1
    return {"type": "symmetry", "normal": n}


# ---------------------------------------------------------------------------
# Geçen kartlar
# ---------------------------------------------------------------------------

def test_gecerli_kart_2b():
    m = ortak.plate()
    report = check_card(m, plate_card(sol_kenar=FIXED, sag_kenar=PULL_X))
    assert isinstance(report, CardReport)
    assert report.n_rigid_modes == 3 and report.rigid_rank == 3
    assert report.n_constrained_dofs == 2 * len(m.set_nodes("sol_kenar"))
    assert report.loaded_sets == ("sag_kenar",)
    assert report.free_sets == ("alt_kenar", "delik", "ust_kenar")
    assert 0 < report.min_singular_ratio <= 1


def test_gecerli_kart_3b():
    m = ortak.block()
    report = check_card(m, block_card(sol_yuz=FIXED, sag_yuz=PULL_X))
    assert report.n_rigid_modes == 6 and report.rigid_rank == 6
    assert report.n_constrained_dofs == 3 * len(m.set_nodes("sol_yuz"))


def test_ceyrek_simetri_2b_yeterli():
    """x = 0'da u_x = 0 (x ötelemesi + dönme), y = 0'da u_y = 0 (y ötelemesi)."""
    report = check_card(ortak.plate(), plate_card(
        sol_kenar=sym("x"), alt_kenar=sym("y"), sag_kenar=PULL_X))
    assert report.rigid_rank == 3


def test_uc_simetri_duzlemi_3b_yeterli():
    report = check_card(ortak.block(), block_card(
        sol_yuz=sym("x"), on_yuz=sym("y"), alt_yuz=sym("z"), sag_yuz=PULL_X))
    assert report.rigid_rank == 6


def test_verilmis_yer_degistirme_de_kisittir():
    card = plate_card(sol_kenar={"type": "displacement", "u": [0.0, 0.0, None]},
                      sag_kenar={"type": "displacement", "u": [1e-4, None, None]})
    assert check_card(ortak.plate(), card).rigid_rank == 3


# ---------------------------------------------------------------------------
# Birim
# ---------------------------------------------------------------------------

def test_birimsiz_kart_hata_verir():
    card = plate_card(sol_kenar=FIXED)
    del card["units"]
    with pytest.raises(CardError, match="birim yazılmamış"):
        check_card(ortak.plate(), card)


@pytest.mark.parametrize("units", ["mm", "si", None, ""])
def test_si_olmayan_birim_hata_verir(units):
    card = plate_card(sol_kenar=FIXED)
    card["units"] = units
    with pytest.raises(CardError, match="SI"):
        check_card(ortak.plate(), card)


# ---------------------------------------------------------------------------
# Küme adları
# ---------------------------------------------------------------------------

def test_kosulu_yazilmamis_kume_hata_verir():
    """'delik' kartta yok: serbest SAYILMAZ, hata."""
    card = plate_card(sol_kenar=FIXED)
    del card["boundary"]["delik"]
    with pytest.raises(CardError) as err:
        check_card(ortak.plate(), card)
    assert "koşulu yazılmamış sınır kümeleri: ['delik']" in str(err.value)


def test_meshte_olmayan_kume_hata_verir():
    card = plate_card(sol_kenar=FIXED, olmayan_kenar=FREE)
    with pytest.raises(CardError) as err:
        check_card(ortak.plate(), card)
    assert "mesh'te olmayan küme adları: ['olmayan_kenar']" in str(err.value)


def test_eksik_ve_fazla_birlikte_bildirilir():
    card = plate_card(sol_kenar=FIXED, hole=FREE)
    del card["boundary"]["delik"]
    with pytest.raises(CardError) as err:
        check_card(ortak.plate(), card)
    assert "['delik']" in str(err.value) and "['hole']" in str(err.value)


# ---------------------------------------------------------------------------
# Rijit cisim
# ---------------------------------------------------------------------------

def test_yalniz_yuklu_parca_hata_verir():
    with pytest.raises(CardError, match="tamamen serbest"):
        check_card(ortak.plate(), plate_card(sag_kenar=PULL_X))


def test_tek_simetri_kosulu_2b_y_otelemesini_birakir():
    """Yalnız x = 0'da simetri: parça y yönünde kayabilir."""
    with pytest.raises(CardError) as err:
        check_card(ortak.plate(), plate_card(sol_kenar=sym("x"), sag_kenar=PULL_X))
    text = str(err.value)
    assert "3 rijit cisim hareketinden 1 tanesi" in text
    assert "  - y yönünde öteleme" in text
    assert "x yönünde öteleme" not in text and "dönme" not in text


def test_iki_simetri_duzlemi_3b_z_otelemesini_birakir():
    with pytest.raises(CardError) as err:
        check_card(ortak.block(), block_card(sol_yuz=sym("x"), on_yuz=sym("y"),
                                             sag_yuz=PULL_X))
    text = str(err.value)
    assert "6 rijit cisim hareketinden 1 tanesi" in text
    assert "  - z yönünde öteleme" in text


def test_tek_yuzde_tek_bilesen_3b_uc_hareket_birakir():
    """x = 0 yüzünde yalnız u_x = 0: y ve z ötelemesi + x çevresinde dönme serbest."""
    card = block_card(sol_yuz={"type": "displacement", "u": [0.0, None, None]},
                      sag_yuz=PULL_X)
    with pytest.raises(CardError) as err:
        check_card(ortak.block(), card)
    text = str(err.value)
    assert "6 rijit cisim hareketinden 3 tanesi" in text
    for motion in ("y yönünde öteleme", "z yönünde öteleme", "x ekseni çevresinde dönme"):
        assert motion in text


def test_yalniz_dusey_kisit_x_otelemesini_birakir():
    """Alt ve üst kenarda yalnız u_y = 0: dönme engelli, x ötelemesi serbest."""
    card = plate_card(alt_kenar={"type": "displacement", "u": [None, 0.0, None]},
                      ust_kenar={"type": "displacement", "u": [None, 0.0, None]})
    with pytest.raises(CardError) as err:
        check_card(ortak.plate(), card)
    assert "  - x yönünde öteleme" in str(err.value)
    assert "dönme" not in str(err.value)


def test_yalniz_donme_serbest_kalirsa_yakalanir():
    """Alt kenarda (y = 0) u_x = 0, sol kenarda (x = 0) u_y = 0.

    İki öteleme de engelli; ama (0, 0) köşesi çevresinde dönme u = θ·(−y, x)
    alt kenarda u_x = 0, sol kenarda u_y = 0 verir: iki kısıtı da sağlar,
    yani serbesttir. Kısıt sayısı çok olsa da parça dönebilir.
    """
    card = plate_card(alt_kenar={"type": "displacement", "u": [0.0, None, None]},
                      sol_kenar={"type": "displacement", "u": [None, 0.0, None]},
                      sag_kenar=PULL_X)
    m = ortak.plate()
    assert len(constrained_dofs(m, card)) > 20
    with pytest.raises(CardError) as err:
        check_card(m, card)
    text = str(err.value)
    assert "3 rijit cisim hareketinden 1 tanesi" in text
    assert "z ekseni çevresinde dönme" in text
    # Aynı kısıtlar ötelemeleri de tutan bileşenlerle verilirse geçer.
    card["boundary"]["sol_kenar"] = {"type": "displacement", "u": [0.0, 0.0, None]}
    assert check_card(m, card).rigid_rank == 3


def test_rijit_modlar_gercekten_rijit():
    """Bağımsız tanım: rijit harekette hiçbir düğüm çiftinin uzaklığı (birinci
    mertebede) değişmez: (x_i − x_j)·(u_i − u_j) = 0."""
    rng = np.random.default_rng(1)
    for m, n_modes in ((ortak.plate(order=1), 3), (ortak.block(order=1), 6)):
        modes, names = rigid_body_modes(m.points, m.dim)
        assert modes.shape == (len(m.points), m.dim, n_modes) and len(names) == n_modes
        i, j = rng.integers(0, len(m.points), size=(2, 500))
        dx = (m.points[i] - m.points[j])[:, :m.dim]
        for k in range(n_modes):
            du = modes[i, :, k] - modes[j, :, k]
            assert np.abs(np.einsum("ij,ij->i", dx, du)).max() <= 1e-15
        # Modlar doğrusal bağımsız.
        flat = modes.reshape(-1, n_modes)
        assert np.linalg.matrix_rank(flat) == n_modes


def test_kisitli_serbestlikler_dogru_sayilir():
    m = ortak.plate()
    card = plate_card(sol_kenar=FIXED, alt_kenar=sym("y"))
    dofs = constrained_dofs(m, card)
    left, bottom = m.set_nodes("sol_kenar"), m.set_nodes("alt_kenar")
    # Köşe düğümü (0,0) iki kümede de var; (düğüm, y) çifti bir kez sayılır.
    shared = np.intersect1d(left, bottom)
    assert len(shared) == 1
    assert len(dofs) == 2 * len(left) + len(bottom) - 1
    assert len(np.unique(dofs, axis=0)) == len(dofs)


# ---------------------------------------------------------------------------
# Model ↔ mesh
# ---------------------------------------------------------------------------

def test_model_boyutu_uyusmazligi_hata_verir():
    with pytest.raises(CardError, match="3B mesh ister"):
        check_card(ortak.plate(), {**block_card(), "boundary": plate_card(sol_kenar=FIXED)["boundary"]})
    with pytest.raises(CardError, match="2B mesh ister"):
        check_card(ortak.block(), {**plate_card(), "boundary": block_card(sol_yuz=FIXED)["boundary"]})


@pytest.mark.parametrize("bad", [
    {"sol_kenar": sym("z")},
    {"sol_kenar": {"type": "displacement", "u": [None, None, 0.0]}},
    {"sol_kenar": {"type": "displacement", "u": [0.0, 0.0, 1e-3]}},
    {"sol_kenar": FIXED, "sag_kenar": {"type": "traction", "t": [0.0, 0.0, 1.0]}},
])
def test_duzlem_disi_kosul_2b_hata_verir(bad):
    with pytest.raises(CardError, match="2B modelde"):
        check_card(ortak.plate(), plate_card(**bad))


def test_sema_hatasi_kart_denetiminden_gecer():
    card = plate_card(sol_kenar={"type": "ankastre"})
    with pytest.raises(CardError, match="type"):
        check_card(ortak.plate(), card)
    card = plate_card(sol_kenar=FIXED)
    del card["thickness"]
    with pytest.raises(CardError, match="thickness"):
        check_card(ortak.plate(), card)


def test_kimligi_tutmayan_mesh_reddedilir():
    """Kimliği hesaplandıktan sonra bir düğümü kaymış mesh çözücüye gitmez."""
    m = ortak.plate(order=1)
    moved = m.points.copy()
    moved[0, 0] += 1e-9
    tampered = MeshModel(moved, m.cells, m.cell_type, m.boundary_sets, m.mesh_id)
    with pytest.raises(CardError, match="mesh_id dizilerle uyuşmuyor"):
        check_card(tampered, plate_card(sol_kenar=FIXED))


def test_kumesiz_sinirli_mesh_kartla_reddedilir():
    p, c, s = ortak.square_frame()
    m = make_mesh_model(p, c, "triangle", s)
    sets = {"dis": m.boundary_sets["dis"]}
    from spine_mesh.identity import compute_mesh_id
    broken = MeshModel(m.points, m.cells, m.cell_type, sets,
                       compute_mesh_id(m.points, m.cells, m.cell_type, sets))
    card = plate_card()
    card["boundary"] = {"dis": FIXED}
    with pytest.raises(CardError, match="hiçbir kümede değil"):
        check_card(broken, card)


def test_denetim_karti_degistirmez():
    card = plate_card(sol_kenar=FIXED, sag_kenar=PULL_X)
    before = copy.deepcopy(card)
    check_card(ortak.plate(), card)
    assert card == before
