"""
P-Δ büyütmesi (denetim 2026-10-27, Ç8 / P2 + A15).

Hata: solve_navier mod büyütmesini 1/(1 − min(r, 0,99)) ile hesaplıyordu;
0,99 ≤ r < 1'de büyütme sessizce 100'de kesiliyordu (r = 0,999'da doğrusu
1000 — güvensiz yönde), r ≥ 1'de 50'ye düşüyordu: çökme r = 0,995'te
181,7 mm, r = 1,001'de 90,8 mm (monoton değil). Rapor "50 ile sınırlı"
diyordu (A15).

Düzeltme: r < 1'de kesin 1/(1 − r); r ≥ 1'de (burkulmuş mod) lineer P-Δ
geçersizdir — sonlu yer tutucu (max_amplification) korunur ama `buckled`
bayrağı ve açık uyarıyla.

Bağımsız referans: tek modlu (n_modes=1) Navier çözümünde çökme tam olarak
W₀/(1 − r), W₀ = q₁₁/(D·s²) (Timoshenko & Woinowsky-Krieger, kirişe benzer
büyütme çarpanı); merkez düğüm tek çözünürlükte tam merkezde.
"""

import math
import warnings

import pytest
import torch

from spine import MaterialProperties, StaticNeuron, plate_critical_load

MAT = MaterialProperties(E=200e9, nu=0.3, h=0.005)
RES = 65   # tek: merkez düğüm plakanın tam ortasında


def _model():
    return StaticNeuron(resolution=RES, Lx=1.0, Ly=1.0, material=MAT, n_modes=1,
                        dtype=torch.float64)


def _w0():
    s = 2 * math.pi**2                       # (π/1)² + (π/1)²
    return 16 * 1000.0 / math.pi**2 / (MAT.D * s**2)


@pytest.mark.parametrize("r", [0.5, 0.98, 0.995, 0.999])
def test_buyutme_kesin_1_bolu_1_eksi_r(r):
    N_cr, _ = plate_critical_load(MAT.D, 1.0, 1.0, 1, 1, loading="uniaxial")
    with warnings.catch_warnings():
        warnings.simplefilter("error")       # r < 1'de uyarı olmamalı
        out = _model().solve_navier(q=1000.0, N_x=r * N_cr, n_modes=1)
    ref = _w0() / (1 - r)
    got = out["w"][RES // 2, RES // 2].item()
    assert abs(got - ref) / ref < 1e-9, f"r={r}: {got:.6e} ≠ {ref:.6e}"
    assert not out["buckled"]


def test_buyutme_monoton_burkulmaya_kadar():
    N_cr, _ = plate_critical_load(MAT.D, 1.0, 1.0, 1, 1, loading="uniaxial")
    ws = [_model().solve_navier(q=1000.0, N_x=r * N_cr, n_modes=1)["w_max"].item()
          for r in (0.9, 0.99, 0.995, 0.999, 0.9999)]
    assert all(b > a for a, b in zip(ws, ws[1:]))


def test_burkulma_otesi_uyari_ve_bayrak():
    N_cr, _ = plate_critical_load(MAT.D, 1.0, 1.0, 1, 1, loading="uniaxial")
    with pytest.warns(UserWarning, match="burkul"):
        out = _model().solve_navier(q=1000.0, N_x=1.001 * N_cr, n_modes=1)
    assert out["buckled"]
    assert torch.isfinite(out["w"]).all()


def test_acik_ratio_cap_uyarir():
    N_cr, _ = plate_critical_load(MAT.D, 1.0, 1.0, 1, 1, loading="uniaxial")
    with pytest.warns(UserWarning, match="ratio_cap"):
        out = _model().solve_navier(q=1000.0, N_x=0.999 * N_cr, n_modes=1, ratio_cap=0.99)
    got = out["w"][RES // 2, RES // 2].item()
    assert abs(got - _w0() / (1 - 0.99)) / got < 1e-9   # açık istenen kırpma uygulanır
