"""
Malzeme kütüphanesi API'si (denetim 2026-10-27, Ç13 / M9, M11, M12, M13).

M9  MaterialLibrary.get paylaşılan, değiştirilebilir nesneyi döndürüyordu:
    get('steel_304').E = 1.0 sonrası yeni get de 1.0 veriyordu.
    add_custom var olan anahtarı sessizce eziyordu; kategori listelerinde
    görünmüyordu.
M11 carbon_epoxy_T700 E1 = 230 GPa lifin kendi modülüydü; katman (%60 lif,
    epoksi) 0° modülü Toray veri sayfasında 134 GPa (19 Msi, ASTM D3039;
    T700S Data Sheet, rev. 2025; eski CFA-005 sürümü 135 GPa).
M12 AdvancedMaterialNeuron.forward torch.tensor kopyasıyla grafı koparıyordu;
    float32 scale float64 girdiyi float32'ye indiriyordu.
M13 info() eksik mukavemetli malzemede TypeError; izotropik katmanlı laminat
    AttributeError; stacking_sequence 22,5°'yi "22" yazıyordu.

Bağımsız referanslar: izotropik katmanda Q̄ = Q (dönmeden bağımsız) ve tek
katmanın D11 = Eh³/12(1−ν²); türevde dD/dE = h³/12(1−ν²) analitik.
"""

import copy
import math

import pytest
import torch

from materials import (AdvancedMaterialNeuron, CompositeLaminate, IsotropicMaterial,
                       MaterialLibrary, OrthotropicMaterial, Ply)


# ---------------------------------------------------------------------------
# M9 — paylaşılan nesne, add_custom
# ---------------------------------------------------------------------------

def test_get_bagimsiz_kopya_dondurur():
    E0 = MaterialLibrary.get("steel_304").E
    m = MaterialLibrary.get("steel_304")
    m.E = 1.0
    assert MaterialLibrary.get("steel_304").E == E0


def test_add_custom_kategori_ve_ezme_korumasi():
    anahtar = "test_ozel_celik_c13"
    mat = IsotropicMaterial("Test çeliği", E=190e9, nu=0.29, rho=7800)
    try:
        MaterialLibrary.add_custom(anahtar, mat, category="metal")
        assert anahtar in MaterialLibrary.list_all()
        assert anahtar in MaterialLibrary.list_metals()
        mat.E = 1.0                                   # dışarıdaki nesneyi değiştirmek
        assert MaterialLibrary.get(anahtar).E == 190e9  # kütüphaneyi bozmaz
        with pytest.raises(ValueError):
            MaterialLibrary.add_custom("steel_304", mat)          # ezme yok
        with pytest.raises(ValueError):
            MaterialLibrary.add_custom(anahtar + "2", mat, category="yok")
    finally:
        MaterialLibrary.remove_custom(anahtar)
    assert anahtar not in MaterialLibrary.list_all()
    assert anahtar not in MaterialLibrary.list_metals()


def test_kutuphane_malzemesi_silinemez():
    with pytest.raises(ValueError):
        MaterialLibrary.remove_custom("steel_304")


# ---------------------------------------------------------------------------
# M11 — T700 katman modülü
# ---------------------------------------------------------------------------

def test_T700_katman_modulu_lif_modulu_degil():
    """Toray T700S: lif 230 GPa, %60 lifli epoksi katman 0° 134 GPa."""
    E1 = MaterialLibrary.get("carbon_epoxy_T700").E1
    assert abs(E1 - 134e9) / 134e9 < 1e-12


# ---------------------------------------------------------------------------
# M12 — AdvancedMaterialNeuron gradyanı ve dtype
# ---------------------------------------------------------------------------

def test_material_neuron_forward_gradyan_ve_float64():
    E = torch.tensor(70e9, dtype=torch.float64, requires_grad=True)
    nu = torch.tensor(0.33, dtype=torch.float64)
    h = torch.tensor(2e-3, dtype=torch.float64)
    mat = IsotropicMaterial("t", E=E, nu=nu)
    out = AdvancedMaterialNeuron()(mat, h)
    D = out["D"]
    assert D.dtype == torch.float64
    D.sum().backward()
    ref = (2e-3) ** 3 / (12 * (1 - 0.33**2))
    assert E.grad is not None and abs(E.grad.item() - ref) / ref < 1e-12


def test_material_neuron_ortotropik_gradyan():
    E1 = torch.tensor(134e9, dtype=torch.float64, requires_grad=True)
    mat = OrthotropicMaterial("t", E1=E1, E2=10e9, G12=5e9, nu12=0.3)
    h = torch.tensor(1e-3, dtype=torch.float64)
    out = AdvancedMaterialNeuron()(mat, h)
    assert out["D11"].dtype == torch.float64
    out["D11"].sum().backward()
    assert E1.grad is not None and torch.isfinite(E1.grad)


# ---------------------------------------------------------------------------
# M13 — info, izotropik katman, açı yazımı
# ---------------------------------------------------------------------------

def test_info_butun_malzemelerde_calisir():
    for ad in MaterialLibrary.list_all():
        metin = MaterialLibrary.info(ad)
        assert ad and isinstance(metin, str) and len(metin) > 0


def test_info_eksik_mukavemeti_isaretler():
    metin = MaterialLibrary.info("bamboo")
    assert "S12" in metin and "—" in metin   # bambu S12'siz


def test_izotropik_katmanli_laminat():
    """Tek izotropik katman: D11 = Eh³/12(1−ν²), D12 = ν·D11, D66 = (1−ν)/2·D11,
    açıdan bağımsız; B = 0."""
    al = MaterialLibrary.get("aluminum_2024_T3")
    h = 2e-3
    D_ref = al.E * h**3 / (12 * (1 - al.nu**2))
    for aci in (0.0, 30.0, 45.0):
        lam = CompositeLaminate([Ply(aci, h, "aluminum_2024_T3")])
        _, B, D = lam.get_ABD_matrices()
        assert abs(D[0, 0] - D_ref) / D_ref < 1e-12
        assert abs(D[0, 1] - al.nu * D_ref) / D_ref < 1e-12
        assert abs(D[2, 2] - (1 - al.nu) / 2 * D_ref) / D_ref < 1e-12
        assert abs(D[0, 2]) < 1e-12 * D_ref
        assert abs(B).max() < 1e-12 * D_ref / h


def test_karma_laminat_metal_kompozit():
    """[Al/0/0/Al] (GLARE benzeri, simetrik): D11 elle, Σ Q11_k (z_üst³ − z_alt³)/3;
    B = 0; lifler x yönünde olduğundan D11 > D22."""
    al = MaterialLibrary.get("aluminum_2024_T3")
    cf = MaterialLibrary.get("carbon_epoxy_T300")
    ta, tc = 0.3e-3, 0.125e-3
    lam = CompositeLaminate([Ply(0, ta, "aluminum_2024_T3"), Ply(0, tc, "carbon_epoxy_T300"),
                             Ply(0, tc, "carbon_epoxy_T300"), Ply(0, ta, "aluminum_2024_T3")])
    _, B, D = lam.get_ABD_matrices()
    Q11_al = al.E / (1 - al.nu**2)
    Q11_cf = cf.E1 / (1 - cf.nu12 * cf.nu12 * cf.E2 / cf.E1)
    zc, zt = tc, tc + ta                           # orta düzlemden kotlar
    D11_ref = 2 * (Q11_cf * zc**3 + Q11_al * (zt**3 - zc**3)) / 3
    assert abs(D[0, 0] - D11_ref) / D11_ref < 1e-12
    assert abs(B).max() < 1e-9 * D11_ref / zt
    assert D[0, 0] > D[1, 1] > 0


def test_istifleme_dizisi_ondalik_aci():
    lam = CompositeLaminate([Ply(a, 0.125e-3, "carbon_epoxy_T300") for a in (0, 22.5, -22.5, 90)])
    assert lam.stacking_sequence() == "[0/22.5/-22.5/90]"
