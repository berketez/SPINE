"""
Mindlin (FSDT) düzeltmesi (denetim 2026-10-27, Ç5 / A2).

Hata: plate_critical_load kritik yükü N_K/(1 + N_K/(κGh)) ile düzeltiyordu.
Kesin FSDT sonucu N_K/(1 + D·s/(κGh)), s = α_m² + α_n². İkisi yalnız iki
eksenli yükte (N_K = D·s) çakışır; tek eksenli yükte eski formül yükü fazla
düşürüyordu (örnek 1'in kritik (1,2) modunda 5888,1 yerine 6230,2 kN/m,
−%5,5; (1,1)'de −%12,9 — güvenli tarafta ama yanlış). solve_navier'in
pdelta_mindlin dalı aynı formülle P-Δ oranını büyütüyordu.

Bağımsız referans: kapalı form kullanılmadan FSDT'nin (w, φx, φy) Navier
sistemi (Reddy, Theory and Analysis of Elastic Plates and Shells, 2. bs.,
böl. 10) 3×3 matris olarak kurulur. Kritik yük det M(λ) = 0'dan (λ
yalnız ilk satırda doğrusal), P-Δ'lı statik çökme M·[W,X,Y] = [−q_mn,0,0]
çözümünden alınır.

    satır 1: [−S·s + N_x α² + N_y β,  −S α,  −S β]
    satır 2: [−S α,  −D α² − c β² − S,  −(Dν + c) αβ]
    satır 3: [−S β,  −(Dν + c) αβ,  −D β² − c α² − S]
    S = κ_s G h,  c = D(1−ν)/2,  w = W sin αx sin βy,
    φx = X cos αx sin βy,  φy = Y sin αx cos βy
"""

import math

import numpy as np
import pytest
import torch

from spine import MaterialProperties, StaticNeuron, plate_critical_load

KAPPA_S = 5.0 / 6.0


def _M(E, nu, h, a, b, m, n, Nx, Ny):
    D = E * h**3 / (12 * (1 - nu**2))
    S = KAPPA_S * E / (2 * (1 + nu)) * h
    al, be = m * math.pi / a, n * math.pi / b
    c = D * (1 - nu) / 2
    return np.array([
        [-S * (al**2 + be**2) + Nx * al**2 + Ny * be**2, -S * al, -S * be],
        [-S * al, -D * al**2 - c * be**2 - S, -(D * nu + c) * al * be],
        [-S * be, -(D * nu + c) * al * be, -D * be**2 - c * al**2 - S],
    ])


def _fsdt_ncr(E, nu, h, a, b, m, n, kx, ky):
    """Yük vektörü (kx, ky)·λ için det M(λ) = 0'ın kökü.

    λ yalnız M[0,0]'da: det M(λ) = det(M₂₂)·(M₀[0,0] + λ·p − rᵀM₂₂⁻¹r),
    p = kx α² + ky β², r = M[1:,0]. Determinant farkı yerine bu Schur
    tümleyeni kullanılır (det farkı küçük yükte sayısal olarak sönüyordu).
    """
    M0 = _M(E, nu, h, a, b, m, n, 0.0, 0.0)
    al, be = m * math.pi / a, n * math.pi / b
    p = kx * al**2 + ky * be**2
    r = M0[1:, 0]
    return (r @ np.linalg.solve(M0[1:, 1:], r) - M0[0, 0]) / p


# Kalın plakalar: kayma etkisi belirgin olsun (h/b = 0,05–0,1)
VAKALAR = [
    # (E, nu, h, a, b)
    (3.5e9, 0.36, 0.05, 0.5, 1.0),      # örnek 1 (PLA)
    (73.1e9, 0.33, 0.03, 0.6, 0.3),     # örnek 2 malzemesi, kalınlaştırılmış
    (200e9, 0.30, 0.10, 1.0, 1.0),
]


@pytest.mark.parametrize("E,nu,h,a,b", VAKALAR)
@pytest.mark.parametrize("yukleme,yon,kx,ky", [
    ("uniaxial", "x", 1.0, 0.0),
    ("uniaxial", "y", 0.0, 1.0),
    ("biaxial", "x", 1.0, 1.0),
])
def test_mindlin_kritik_yuk_fsdt_determinanti(E, nu, h, a, b, yukleme, yon, kx, ky):
    D = E * h**3 / (12 * (1 - nu**2))
    for m, n in [(1, 1), (1, 2), (2, 1), (3, 2)]:
        ref = _fsdt_ncr(E, nu, h, a, b, m, n, kx, ky)
        got, _ = plate_critical_load(D, a, b, m, n, loading=yukleme, direction=yon,
                                     mindlin=True, E=E, nu=nu, h=h)
        assert abs(got - ref) / ref < 1e-10, f"({m},{n}) {yukleme}-{yon}: {got} ≠ {ref}"


def test_ornek1_kritik_mod_denetim_degeri():
    """Denetimin bağımsız determinantı: örnek 1 (1,2) modu 6230,2 kN/m."""
    E, nu, h, a, b = 3.5e9, 0.36, 0.05, 0.5, 1.0
    D = E * h**3 / (12 * (1 - nu**2))
    got, _ = plate_critical_load(D, a, b, 1, 2, loading="uniaxial", direction="y",
                                 mindlin=True, E=E, nu=nu, h=h)
    assert abs(got / 1e3 - 6230.2) < 0.05


@pytest.mark.parametrize("yuk_orani", [0.3, 0.8, -0.5])  # −: çekme
@pytest.mark.parametrize("Nx_birim,Ny_birim", [(1.0, 0.0), (0.0, 1.0), (1.0, 1.0)])
def test_pdelta_mindlin_fsdt_statik_cozum(yuk_orani, Nx_birim, Ny_birim):
    """Tek mod (n_modes=1): solve_navier'in çökmesi FSDT 3×3 statik çözümüne eşit."""
    E, nu, h, a, b, RES = 3.5e9, 0.36, 0.05, 0.5, 1.0, 33
    q = 1e5
    N = yuk_orani * _fsdt_ncr(E, nu, h, a, b, 1, 1, Nx_birim, Ny_birim)
    Nx, Ny = N * Nx_birim, N * Ny_birim
    q11 = 16 * q / math.pi**2
    W, _, _ = np.linalg.solve(_M(E, nu, h, a, b, 1, 1, Nx, Ny), [-q11, 0.0, 0.0])

    sn = StaticNeuron(resolution=RES, Lx=a, Ly=b,
                      material=MaterialProperties(E=E, nu=nu, h=h),
                      n_modes=1, dtype=torch.float64)
    out = sn.solve_navier(q=q, N_x=Nx, N_y=Ny, mindlin=True, pdelta_mindlin=True, n_modes=1)
    ref = W * torch.sin(math.pi * sn.X / a) * torch.sin(math.pi * sn.Y / b)
    fark = ((out["w"] - ref).abs().max() / ref.abs().max()).item()
    assert fark < 1e-10, f"bağıl fark {fark:.3e}"
