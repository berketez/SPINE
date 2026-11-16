"""
Laminat yolu (denetim 2026-10-27, Ç3): SPINE.from_laminate / from_material.

Düzeltilen hatalar:
  M3  from_laminate, D matrisini yalnız get_critical_load_orthotropic'te
      kullanıyordu; get_critical_load, forward momentleri, burkulma rezidüeli
      ve gerilme uyarısız olarak √(D11·D22), ν=0,3 eşdeğer izotropiğe
      düşüyordu. [0/90]s, 1,0×0,5 m: get_critical_load 117,43 N/m, CLT 82,94
      N/m (1,42× güvensiz).
  M8  from_material ortotropik malzemede E=√(E1·E2), payda (1−ν12²)
      kullanıyordu. T300, h=1 mm: 616,53 N/m, tek katman CLT 399,10 N/m
      (1,55× güvensiz).

Bağımsız referans: Q̄ bu dosyada açık formülle (Jones, Mechanics of
Composite Materials, 2. bs., denk. 2.85) yeniden kurulur; materials.py'nin
T-matris yolu kullanılmaz. Kritik yük kapalı formu (özel ortotropik,
dört kenarı basit mesnetli):
    N_x,cr = π²[D11 m⁴/a⁴ + 2(D12+2D66) m²n²/(a²b²) + D22 n⁴/b⁴] / (m²/a²)
Momentler ve rezidü, FFT ızgarasında periyodik tek bir Fourier modunun
elle alınan türevleriyle karşılaştırılır.
"""

import math
import warnings

import pytest
import torch

from materials import CompositeLaminate, MaterialLibrary, Ply
from spine import SPINE

T300 = MaterialLibrary.get("carbon_epoxy_T300")
T_KAT = 0.125e-3


# ---------------------------------------------------------------------------
# Bağımsız CLT (Jones 2.85)
# ---------------------------------------------------------------------------

def _qbar(mat, aci_derece):
    E1, E2, G12, n12 = mat.E1, mat.E2, mat.G12, mat.nu12
    n21 = n12 * E2 / E1
    p = 1 - n12 * n21
    Q11, Q22, Q12, Q66 = E1 / p, E2 / p, n12 * E2 / p, G12
    c, s = math.cos(math.radians(aci_derece)), math.sin(math.radians(aci_derece))
    Qb11 = Q11 * c**4 + 2 * (Q12 + 2 * Q66) * s * s * c * c + Q22 * s**4
    Qb12 = (Q11 + Q22 - 4 * Q66) * s * s * c * c + Q12 * (s**4 + c**4)
    Qb22 = Q11 * s**4 + 2 * (Q12 + 2 * Q66) * s * s * c * c + Q22 * c**4
    Qb16 = (Q11 - Q12 - 2 * Q66) * s * c**3 + (Q12 - Q22 + 2 * Q66) * s**3 * c
    Qb26 = (Q11 - Q12 - 2 * Q66) * s**3 * c + (Q12 - Q22 + 2 * Q66) * s * c**3
    Qb66 = (Q11 + Q22 - 2 * Q12 - 2 * Q66) * s * s * c * c + Q66 * (s**4 + c**4)
    return [[Qb11, Qb12, Qb16], [Qb12, Qb22, Qb26], [Qb16, Qb26, Qb66]]


def _abd(mat, acilar, t):
    """(A, B, D) — 3×3 liste; alttan üste katmanlar, orta düzlemden z."""
    h = t * len(acilar)
    A = [[0.0] * 3 for _ in range(3)]
    B = [[0.0] * 3 for _ in range(3)]
    D = [[0.0] * 3 for _ in range(3)]
    z = -h / 2
    for aci in acilar:
        Q = _qbar(mat, aci)
        z0, z1 = z, z + t
        for i in range(3):
            for j in range(3):
                A[i][j] += Q[i][j] * (z1 - z0)
                B[i][j] += Q[i][j] * (z1**2 - z0**2) / 2
                D[i][j] += Q[i][j] * (z1**3 - z0**3) / 3
        z = z1
    return A, B, D


def _K(D, al, be):
    """D11 α⁴ + 2(D12+2D66) α²β² + D22 β⁴ (D16, D26 bu formda yok)."""
    return (D[0][0] * al**4 + 2 * (D[0][1] + 2 * D[2][2]) * al**2 * be**2
            + D[1][1] * be**4)


def _kapali_tarama(D, a, b, m_ust=80, n_ust=12):
    return min((math.pi**2 * (D[0][0] * m**4 / a**4
                              + 2 * (D[0][1] + 2 * D[2][2]) * m * m * n * n / (a * a * b * b)
                              + D[1][1] * n**4 / b**4) / (m * m / a**2), m, n)
               for m in range(1, m_ust) for n in range(1, n_ust))


def _laminat(acilar):
    return CompositeLaminate([Ply(a, T_KAT, "carbon_epoxy_T300") for a in acilar])


CAPRAZ = (0, 90, 90, 0)                       # [0/90]s: B=0, D16=D26=0
QI_SIM = (0, 45, -45, 90, 90, -45, 45, 0)     # [0/45/-45/90]s: B=0, D16, D26 ≠ 0


# ---------------------------------------------------------------------------
# Periyodik test alanı (FFT ızgarası: x_j = j·Lx/N)
# ---------------------------------------------------------------------------

N_IZGARA = 32
A_PL, B_PL = 1.0, 0.5
ALFA = 2 * math.pi * 1 / A_PL
BETA = 2 * math.pi * 2 / B_PL


def _periyodik_alan():
    x = torch.arange(N_IZGARA, dtype=torch.float64) * A_PL / N_IZGARA
    y = torch.arange(N_IZGARA, dtype=torch.float64) * B_PL / N_IZGARA
    X, Y = torch.meshgrid(x, y, indexing="ij")
    ss = torch.sin(ALFA * X) * torch.sin(BETA * Y)
    cc = torch.cos(ALFA * X) * torch.cos(BETA * Y)
    return ss, cc


def _bagil(got, ref):
    return (torch.norm(got - ref) / torch.norm(ref)).item()


# ---------------------------------------------------------------------------
# M8 — from_material ortotropik
# ---------------------------------------------------------------------------

def test_from_material_ortotropik_tek_kat_clt():
    """T300, h=1 mm, 1,0×0,5: tek 0° katman CLT'si; eski kod 616,53 N/m."""
    h = 1e-3
    _, _, D = _abd(T300, [0], h)
    ref, m_ref, n_ref = _kapali_tarama(D, A_PL, B_PL)
    with warnings.catch_warnings():
        warnings.simplefilter("error")   # 0° tek katman: uyarı gerektiren bir şey yok
        model = SPINE.from_material("carbon_epoxy_T300", h=h, Lx=A_PL, Ly=B_PL)
    kritik = model.buckling.critical_mode()
    assert abs(model.get_critical_load() - ref) / ref < 1e-12
    assert (kritik["m"], kritik["n"]) == (m_ref, n_ref)
    assert abs(ref - 399.098) < 1e-3


def test_from_material_izotropik_degismedi():
    """İzotropik yol eski formülle bit-bit aynı kalır (D = Eh³/12(1−ν²))."""
    model = SPINE.from_material("aluminum_7075_T6", h=0.003, Lx=0.8, Ly=0.4)
    assert model.D_matrix is None
    mat = MaterialLibrary.get("aluminum_7075_T6")
    assert model.material.D == mat.E * 0.003**3 / (12 * (1 - mat.nu**2))


# ---------------------------------------------------------------------------
# M3 — from_laminate'in bütün yolları D matrisini kullanır
# ---------------------------------------------------------------------------

def test_from_laminate_kritik_yuk_clt():
    """[0/90]s, 1,0×0,5: argümansız get_critical_load CLT taraması; eski 117,43."""
    _, _, D = _abd(T300, CAPRAZ, T_KAT)
    ref, _, _ = _kapali_tarama(D, A_PL, B_PL)
    model = SPINE.from_laminate(_laminat(CAPRAZ), Lx=A_PL, Ly=B_PL)
    assert abs(model.get_critical_load() - ref) / ref < 1e-12
    assert abs(model.get_critical_load_orthotropic() - ref) / ref < 1e-12
    assert abs(model.buckling.find_critical_modes()[0]["N_cr"] - ref) / ref < 1e-12
    assert abs(ref - 82.9398) < 1e-3


@pytest.mark.parametrize("yukleme,yon", [("uniaxial", "y"), ("biaxial", "x")])
def test_from_laminate_y_ve_iki_eksenli(yukleme, yon):
    """D11α⁴+2(D12+2D66)α²β²+D22β⁴ = N_x α² + N_y β²: y yönü ve N_x=N_y."""
    _, _, D = _abd(T300, CAPRAZ, T_KAT)
    model = SPINE.from_laminate(_laminat(CAPRAZ), Lx=A_PL, Ly=B_PL)
    for m, n in [(1, 1), (2, 1), (1, 3)]:
        al, be = m * math.pi / A_PL, n * math.pi / B_PL
        payda = be**2 if yukleme == "uniaxial" else al**2 + be**2
        ref = _K(D, al, be) / payda
        got = model.buckling.analytical_critical_load(m, n, loading=yukleme, direction=yon)
        assert abs(got - ref) / ref < 1e-12


def test_from_laminate_explain_D_bilesenlerini_yazar(capsys):
    model = SPINE.from_laminate(_laminat(CAPRAZ), Lx=A_PL, Ly=B_PL)
    model.buckling.analytical_critical_load(1, 1, explain=True)
    cikti = capsys.readouterr().out
    assert "D11" in cikti and "D66" in cikti


def test_laminat_mindlin_desteklenmiyor():
    model = SPINE.from_laminate(_laminat(CAPRAZ), Lx=A_PL, Ly=B_PL)
    with pytest.raises(NotImplementedError):
        model.buckling.analytical_critical_load(1, 1, mindlin=True)


def test_laminat_momentleri_tam_D_matrisi():
    """QI simetrik (D16, D26 ≠ 0): M = −(D11 w_xx + D12 w_yy + 2D16 w_xy, …)."""
    _, _, D = _abd(T300, QI_SIM, T_KAT)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = SPINE.from_laminate(_laminat(QI_SIM), Lx=A_PL, Ly=B_PL,
                                    resolution=N_IZGARA)
    ss, cc = _periyodik_alan()
    w = ss
    w_xx, w_yy, w_xy = -ALFA**2 * ss, -BETA**2 * ss, ALFA * BETA * cc
    durum = model.forward(w)
    ref_xx = -(D[0][0] * w_xx + D[0][1] * w_yy + 2 * D[0][2] * w_xy)
    ref_yy = -(D[0][1] * w_xx + D[1][1] * w_yy + 2 * D[1][2] * w_xy)
    ref_xy = -(D[0][2] * w_xx + D[1][2] * w_yy + 2 * D[2][2] * w_xy)
    for got, ref, ad in [(durum.M_xx, ref_xx, "M_xx"), (durum.M_yy, ref_yy, "M_yy"),
                         (durum.M_xy, ref_xy, "M_xy")]:
        assert _bagil(got, ref) < 1e-5, f"{ad}: bağıl fark {_bagil(got, ref):.3e}"


def test_laminat_burkulma_rezidusu():
    """Rezidü = D11 w_xxxx + 4D16 w_xxxy + 2(D12+2D66) w_xxyy + 4D26 w_xyyy
    + D22 w_yyyy + N_x w_xx (Whitney 1987, denk. 2.33)."""
    _, _, D = _abd(T300, QI_SIM, T_KAT)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = SPINE.from_laminate(_laminat(QI_SIM), Lx=A_PL, Ly=B_PL,
                                    resolution=N_IZGARA)
    ss, cc = _periyodik_alan()
    Nx = 123.0
    ref = (_K(D, ALFA, BETA) * ss
           - 4 * D[0][2] * ALFA**3 * BETA * cc
           - 4 * D[1][2] * ALFA * BETA**3 * cc
           - Nx * ALFA**2 * ss)
    got = model.buckling_residual(ss, torch.tensor(Nx, dtype=torch.float64))
    assert _bagil(got, ref) < 1e-5


def test_laminat_rayleigh_tek_modda_rezidu_sifir():
    """Özel ortotropik plakada tek Fourier modu bir öz-fonksiyondur: Rayleigh
    kestirimiyle rezidü sıfıra iner (eski izotropik eşdeğer bunu sağlamaz)."""
    model = SPINE.from_laminate(_laminat(CAPRAZ), Lx=A_PL, Ly=B_PL, resolution=N_IZGARA)
    ss, _ = _periyodik_alan()
    rezidu = model.buckling_residual(ss)
    olcek = (model.D_matrix[0][0] * ALFA**4 * ss).norm()
    assert (rezidu.norm() / olcek).item() < 1e-5


def test_laminat_tanilama_enerjisi():
    """½·ortalama(κᵀDκ), κ = (−w_xx, −w_yy, −2w_xy); tek modda
    (D11α⁴ + 2D12α²β² + D22β⁴ + 4D66α²β²)/8."""
    _, _, D = _abd(T300, CAPRAZ, T_KAT)
    model = SPINE.from_laminate(_laminat(CAPRAZ), Lx=A_PL, Ly=B_PL, resolution=N_IZGARA)
    ss, _ = _periyodik_alan()
    ref = (D[0][0] * ALFA**4 + 2 * D[0][1] * ALFA**2 * BETA**2 + D[1][1] * BETA**4
           + 4 * D[2][2] * ALFA**2 * BETA**2) / 8
    got = model.get_diagnostics(ss)["strain_energy"]
    assert abs(got - ref) / ref < 1e-5


def test_laminat_tek_E_ile_gerilme_vermez():
    """Laminatta gerilme katmandan katmana değişir; tek E/ν'lü StressNeuron
    sessizce sayı üretmez."""
    model = SPINE.from_laminate(_laminat(CAPRAZ), Lx=A_PL, Ly=B_PL, resolution=N_IZGARA)
    ss, _ = _periyodik_alan()
    kxx, kyy, kxy = model.strain(ss)
    with pytest.raises(NotImplementedError):
        model.stress(kxx, kyy, kxy)
    with pytest.raises(NotImplementedError):
        model.stress.plate_surface_stress(kxx, kyy, kxy, z=2.5e-4)


# ---------------------------------------------------------------------------
# M4 — B ≠ 0 (simetrik olmayan laminat) ve D16/D26 ≠ 0
# ---------------------------------------------------------------------------
#
# B ≠ 0 iken eğilmeye eşlik eden düzlem içi şekil değiştirme serbest
# bırakılırsa (ΔN = 0) M = D*κ, D* = D − B·A⁻¹·B. Gerçek düzlem içi mesnet
# bunu ancak kısıtlayabileceği için N_cr(D*) çatallanma yükünün alt sınırıdır;
# B'yi atan N_cr(D) ise u=v=0 seçimine karşılık gelen üst sınırdır (enerji
# yöntemi, Ashton 1969 "reduced bending stiffness"). Kod alt sınırı kullanır.

README_LAM = (0, 45, -45, 90)


def _coz3(A, b):
    """3×3 doğrusal sistem (Cramer) — numpy'siz bağımsız çözüm."""
    def det(M):
        return (M[0][0] * (M[1][1] * M[2][2] - M[1][2] * M[2][1])
                - M[0][1] * (M[1][0] * M[2][2] - M[1][2] * M[2][0])
                + M[0][2] * (M[1][0] * M[2][1] - M[1][1] * M[2][0]))
    d = det(A)
    out = []
    for k in range(3):
        Mk = [[b[i] if j == k else A[i][j] for j in range(3)] for i in range(3)]
        out.append(det(Mk) / d)
    return out


def _D_yildiz(A, B, D):
    # A⁻¹·B sütun sütun, sonra D − B·(A⁻¹B)
    AinvB_cols = [_coz3(A, [B[i][j] for i in range(3)]) for j in range(3)]
    AinvB = [[AinvB_cols[j][i] for j in range(3)] for i in range(3)]
    return [[D[i][j] - sum(B[i][k] * AinvB[k][j] for k in range(3)) for j in range(3)]
            for i in range(3)]


def test_simetrik_olmayan_laminat_D_yildiz_ve_aralik():
    """README laminatı [0/45/−45/90]: eski 185,64 N/m (m=1, B atılmış)."""
    A, B, D = _abd(T300, README_LAM, T_KAT)
    Dy = _D_yildiz(A, B, D)
    alt, _, _ = _kapali_tarama(Dy, A_PL, B_PL)
    ust, _, _ = _kapali_tarama(D, A_PL, B_PL)
    with pytest.warns(UserWarning, match="simetrik olmayan") as kayit:
        model = SPINE.from_laminate(_laminat(README_LAM), Lx=A_PL, Ly=B_PL)
    assert abs(model.get_critical_load() - alt) / alt < 1e-9
    for i in range(3):
        for j in range(3):
            assert abs(model.D_matrix[i][j] - Dy[i][j]) <= 1e-9 * Dy[0][0]
    mesaj = " ".join(str(k.message) for k in kayit)
    assert f"{alt:.4g}" in mesaj and f"{ust:.4g}" in mesaj
    assert abs(alt - 45.7319) < 1e-3 and abs(ust - 101.304) < 1e-3


def test_bukulme_burulma_bagi_uyarisi():
    """QI simetrik: δ = D16/(D11³D22)^¼, γ = D26/(D11D22³)^¼ uyarıda yazılır."""
    _, _, D = _abd(T300, QI_SIM, T_KAT)
    delta = D[0][2] / (D[0][0] ** 3 * D[1][1]) ** 0.25
    gamma = D[1][2] / (D[0][0] * D[1][1] ** 3) ** 0.25
    with pytest.warns(UserWarning, match="bükülme-burulma") as kayit:
        SPINE.from_laminate(_laminat(QI_SIM), Lx=A_PL, Ly=B_PL)
    mesaj = " ".join(str(k.message) for k in kayit)
    assert f"{delta:.3f}" in mesaj and f"{gamma:.3f}" in mesaj


def test_ozel_ortotropik_laminat_uyarisiz():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        SPINE.from_laminate(_laminat(CAPRAZ), Lx=A_PL, Ly=B_PL)


def test_esdeger_modul_tam_ABD_tersinden():
    """E_x = 1/(h·[ABD⁻¹]₁₁) (M = 0, laminat eğilmekte serbest). B=0 iken A⁻¹
    ile aynıdır; README laminatında eski A⁻¹ değeri 69,68 GPa, doğrusu 28,41."""
    import numpy as np
    for acilar, beklenen in [(README_LAM, 28.4116), (QI_SIM, None)]:
        A, B, D = _abd(T300, acilar, T_KAT)
        h = T_KAT * len(acilar)
        abd = np.linalg.inv(np.block([[np.array(A), np.array(B)],
                                      [np.array(B), np.array(D)]]))
        Ex, Ey = 1 / (h * abd[0, 0]), 1 / (h * abd[1, 1])
        lam = _laminat(acilar)
        assert abs(lam.equivalent_Ex() - Ex) / Ex < 1e-9
        assert abs(lam.equivalent_Ey() - Ey) / Ey < 1e-9
        if beklenen is not None:
            assert abs(Ex / 1e9 - beklenen) < 1e-3
