"""
SPINE konvansiyonları (denetim 2026-10-27, Ç12a / P11 + birim/κ_xy ikilikleri).

Mesh katmanı (spine_mesh) aynı tanımları kullanacağı için bunlar M0 bitmeden
tek tanıma bağlanır (MESH_PLANI §6.1):

1. Izgara eksen düzeni: ilk uzaysal eksen x, ikinci y (`meshgrid(..., indexing='ij')`),
   yani alanlar [..., Nx, Ny]. Belgeler [B, Ny, Nx] diyordu; o düzende veri veren
   kullanıcı hata almadan yanlış sonuç alıyordu (P11: Lx≠Ly'de laplasyen %53 sapma, mesaj yok).
2. Eğrilik: StrainNeuron TENSÖR eğriliği verir (κ_xy = −w_xy);
   ShellNeuron3D MÜHENDİSLİK burulma eğriliği verir (κ_xy = −2w_xy). İkisi kendi
   moment formülüyle tutarlıdır ve aynı M_xy'yi verir — bu test ikisini kilitler.
3. Frekans birimi: natural_frequency her nöronda rad/s, natural_frequency_hz Hz.
   BeamNeuron3D.natural_frequency eskiden Hz döndürüyordu (ModalNeuron rad/s).

Tolerans 1e-6: spektral dalga sayıları float32 hesaplanıp saklanıyor; .double()
sonrası da türevlerin bağıl doğruluğu ~1e-7'de kalır (ayrı bilinen konu, Ç12b).
"""

import math

import torch

from spine import (BeamNeuron3D, MaterialProperties, ModalNeuron, ShellNeuron3D,
                   SpectralOps2DStruct, SPINE)

SPEKTRAL_TOL = 1e-6


def _ij_izgara(N, Lx, Ly):
    x = torch.arange(N, dtype=torch.float64) * Lx / N
    y = torch.arange(N, dtype=torch.float64) * Ly / N
    return torch.meshgrid(x, y, indexing="ij")


def test_eksen_duzeni_ilk_eksen_x():
    """x ve y'de farklı dalga sayısı: eksenler karışırsa sonuç değişir."""
    N, Lx, Ly = 32, 1.0, 0.5
    ops = SpectralOps2DStruct(N, Lx, Ly).double()
    X, Y = _ij_izgara(N, Lx, Ly)
    ax, ay = 2 * math.pi / Lx, 4 * math.pi / Ly
    f = torch.sin(ax * X) * torch.sin(ay * Y)
    fx, fy = ops.gradient(f)
    ref_fx = ax * torch.cos(ax * X) * torch.sin(ay * Y)
    ref_fy = ay * torch.sin(ax * X) * torch.cos(ay * Y)
    assert (fx - ref_fx).abs().max() < SPEKTRAL_TOL * ax
    assert (fy - ref_fy).abs().max() < SPEKTRAL_TOL * ay
    lap_ref = -(ax**2 + ay**2) * f
    assert (ops.laplacian(f) - lap_ref).abs().max() < SPEKTRAL_TOL * (ax**2 + ay**2)


def test_mod_sekli_ilk_eksen_x():
    model = SPINE(resolution=17, Lx=2.0, Ly=0.5, material=MaterialProperties(70e9, 0.3, 1e-3))
    w = model.get_mode_shape(m=2, n=1)
    # x boyunca (ilk eksen) iki yarım dalga: ortadaki satır sıfır, y ortası tepe
    assert abs(w[8, 8].item()) < 1e-6
    assert abs(abs(w[4, 8].item()) - 1.0) < 1e-6


def test_kappa_xy_iki_tanim_ayni_momenti_verir():
    """StrainNeuron tensör, ShellNeuron3D mühendislik eğriliği; M_xy aynı."""
    N, Lx, Ly, E, nu, h = 32, 1.0, 0.5, 70e9, 0.3, 2e-3
    mat = MaterialProperties(E, nu, h)
    model = SPINE(resolution=N, Lx=Lx, Ly=Ly, material=mat)
    shell = ShellNeuron3D(resolution=N, Lx=Lx, Ly=Ly, E=E, nu=nu, h=h).double()
    X, Y = _ij_izgara(N, Lx, Ly)
    w = torch.sin(2 * math.pi * X / Lx) * torch.cos(2 * math.pi * Y / Ly) * 1e-3
    _, _, w_xy = model.spectral_ops.second_derivatives(w)
    kxx_t, kyy_t, kxy_t = model.strain(w)
    kx_e, ky_e, kxy_e = shell.curvatures(w)
    assert torch.allclose(kxy_t, -w_xy, rtol=0, atol=SPEKTRAL_TOL * w_xy.abs().max().item())
    assert torch.allclose(kxy_e, -2 * w_xy, rtol=0, atol=SPEKTRAL_TOL * w_xy.abs().max().item())
    Mxy_spine = model.forward(w).M_xy
    _, _, Mxy_shell = shell.bending_moments(kx_e, ky_e, kxy_e)
    olcek = Mxy_spine.abs().max().item()
    assert (Mxy_spine - Mxy_shell).abs().max().item() < 1e-6 * olcek


def test_dogal_frekans_birimi_her_noronda_rad_s():
    E, nu, rho = 200e9, 0.3, 7850.0
    L, I, A = 2.0, 8.33e-6, 0.01
    beam = BeamNeuron3D(length=L, resolution=64, E=E, I=I, A=A, rho=rho, nu=nu)
    omega_ref = (math.pi / L) ** 2 * math.sqrt(E * I / (rho * A))
    assert abs(beam.natural_frequency(1) - omega_ref) / omega_ref < 1e-12
    assert abs(beam.natural_frequency_hz(1) - omega_ref / (2 * math.pi)) / omega_ref < 1e-12

    mat = MaterialProperties(E, nu, 5e-3)
    modal = ModalNeuron(32, 1.0, 1.0, mat, rho=rho)
    D = mat.D
    omega_plaka = (2 * math.pi**2) * math.sqrt(D / (rho * mat.h))   # (π²/a²+π²/b²)√(D/ρh), a=b=1
    assert abs(modal.natural_frequency(1, 1) - omega_plaka) / omega_plaka < 1e-12
    assert abs(modal.natural_frequency_hz(1, 1) - omega_plaka / (2 * math.pi)) < 1e-9
