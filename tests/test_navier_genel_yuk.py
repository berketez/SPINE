"""
StaticNeuron genel (tensör) yük yolu (denetim 2026-10-27, Ç9 / P1).

Hata: navier_coefficients yükü linspace(0, L, N) ızgarasında
(q·φ).mean()·Lx·Ly ile integre ediyordu — düğüm aralığı L/N alınıyor,
doğrusu L/(N−1). Her katsayı ((N−1)/N)² küçük çıkıyordu (N=64'te −%3,1):
aynı uniform yükte tensör yolu kapalı form yolundan %3,1 az çökme veriyordu.

Bağımsız referanslar:
  1. Tek sinüs modu yük q = q₀ sin(πx/L) sin(πy/W): eşit aralıklı ızgarada
     Σ_{i=1}^{M−1} sin²(πi/M) = M/2 (ayrık diklik, M = N−1) olduğundan
     yamuk kuralı katsayıyı TAM verir; çözüm w = q₀/(D s²)·φ, s = (π/L)²+(π/W)².
  2. Uniform yük: tensör yolu kapalı form yoluna (16q/π²mn) yamuk kuralının
     O(1/N²) hatasıyla yakınsar (N iki katına çıkınca hata ~4 kat düşer).
"""

import math

import pytest
import torch

from spine import MaterialProperties, StaticNeuron

MAT = MaterialProperties(E=200e9, nu=0.3, h=0.005)


@pytest.mark.parametrize("N", [33, 64, 65])
def test_tek_sinus_modu_yuk_tam(N):
    Lx, Ly, q0 = 1.0, 0.5, 1000.0
    sn = StaticNeuron(resolution=N, Lx=Lx, Ly=Ly, material=MAT, n_modes=5, dtype=torch.float64)
    phi = torch.sin(math.pi * sn.X / Lx) * torch.sin(math.pi * sn.Y / Ly)
    with torch.no_grad():
        w = sn.solve(q0 * phi)
    s = (math.pi / Lx) ** 2 + (math.pi / Ly) ** 2
    ref = q0 / (MAT.D * s**2) * phi
    fark = ((w - ref).abs().max() / ref.abs().max()).item()
    assert fark < 1e-10, f"N={N}: bağıl fark {fark:.3e}"


def test_uniform_yuk_kapali_forma_yakinsar():
    hatalar = []
    for N in (33, 65, 129):
        sn = StaticNeuron(resolution=N, Lx=1.0, Ly=1.0, material=MAT, n_modes=9, dtype=torch.float64)
        with torch.no_grad():
            wf = sn.solve(1000.0)
            wt = sn.solve(torch.full((N, N), 1000.0, dtype=torch.float64))
        c = N // 2
        hatalar.append(abs(wt[c, c].item() / wf[c, c].item() - 1))
    assert hatalar[1] < 1e-3                       # eski kod N=65'te %3,0
    assert 3.0 < hatalar[0] / hatalar[1] < 5.0      # ikinci mertebe yakınsama
    assert 3.0 < hatalar[1] / hatalar[2] < 5.0


def test_batch_yuk_acik_hata():
    """Batch yük eskiden sessizce batch ortalamasına iniyordu (P13 sınıfı)."""
    sn = StaticNeuron(resolution=17, Lx=1.0, Ly=1.0, material=MAT, n_modes=3, dtype=torch.float64)
    with pytest.raises(NotImplementedError):
        sn.solve(torch.ones(2, 17, 17, dtype=torch.float64))
