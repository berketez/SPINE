"""
FFT türevlerinin periyodik OLMAYAN alanda kullanımı (denetim 2026-10-27, Ç10).

SpectralOps2DStruct ve BeamNeuron3D.derivative alanı periyodik sayar. Basit
mesnetli sin(mπx/L) alanı FFT penceresinde periyodik değildir; bu alanda
alınan türevler bütün ızgaraya yayılan Gibbs hatası taşır. Eski sayılar
(bu dosyanın testleri eski kodla koşulunca, kırmızı):
  - StaticNeuron.max_stress: σ kare plakada 20,6× (N=64), 2:1'de 15,6–23,5×
  - BeamNeuron3D moment 24–96×, kesme 490–7800× (N=64…256); w_max −%1,6
    (yük katsayısında dx = L/N)
  - BucklingNeuron.rayleigh_quotient: λ (1,1) modunda 18× (kare), 24× (2:1)
  - ModalNeuron.rayleigh_quotient: ω (1,1) modunda 5×
Düzeltme: basit mesnetli dikdörtgende sinüs tabanı (analitik Navier
eğrilikleri, DST-I katsayıları). Periyodik varsayımı kalan kamu yolları
(SPINE.forward, BucklingNeuron.forward, BiharmonicNeuron.forward,
BeamNeuron3D.derivative) davranış değiştirmeden bir kez uyarır.

Bağımsız referanslar (formül kendisiyle sınanmaz):
  - Plaka: Lévy tek serisi (Timoshenko & Woinowsky-Krieger §30) — Navier'in
    çift serisinden ayrı bir çözüm; moment sonlu farkla alınır. Lévy
    referansı ayrıca T&WK Tablo 8 değerleriyle (ν = 0,3; ezberden) denetlenir.
  - Kiriş: statikten kapalı formlar M = qx(L−x)/2, V = q(L/2−x),
    w_max = 5qL⁴/(384EI); üçgen yükte M = q₀x(L²−x²)/(6L), V = q₀(L²−3x²)/(6L).
  - Rayleigh: tek modda analitik N_cr(m,n) ve ω_mn; çok modlu laminat
    alanında (D16, D26 ≠ 0) analitik türevlerin ince ızgarada Simpson
    integrali; gradyan için λ(θ)'nın kapalı türevi.
"""

import math
import warnings

import numpy as np
import pytest
import torch

import spine
from spine import (BeamNeuron3D, BiharmonicNeuron, BucklingNeuron,
                   MaterialProperties, ModalNeuron, SPINE, StaticNeuron)

MAT = MaterialProperties(E=200e9, nu=0.3, h=0.005)
Q = 1000.0          # Pa (plaka) / N/m (kiriş)


# ---------------------------------------------------------------------------
# Bağımsız referans: Lévy tek serisi (uniform yük, dört kenar basit mesnet)
# ---------------------------------------------------------------------------

def _levy_w(X, Y, a, b, q, D, m_max=399):
    """x ∈ [0,a], y ∈ [0,b]; T&WK §30 denk. (b), y merkezden η = (2y−b)/b."""
    ae = np.abs((2.0 * Y - b) / b)
    s = np.zeros_like(X, dtype=float)
    for m in range(1, m_max + 1, 2):
        al = m * math.pi * b / (2.0 * a)
        payda = 1.0 + math.exp(-2.0 * al)
        ch = (np.exp(al * (ae - 1.0)) + np.exp(-al * (ae + 1.0))) / payda   # cosh(αη)/cosh α
        sh = (np.exp(al * (ae - 1.0)) - np.exp(-al * (ae + 1.0))) / payda   # sinh(α|η|)/cosh α
        parantez = 1.0 - 0.5 * (al * math.tanh(al) + 2.0) * ch + 0.5 * al * ae * sh
        s = s + parantez / m ** 5 * np.sin(m * math.pi * X / a)
    return 4.0 * q * a ** 4 / (math.pi ** 5 * D) * s


def _levy_moments(X, Y, a, b, q, D, nu):
    """M_x, M_y = −D(w_xx + ν w_yy), −D(w_yy + ν w_xx); ikinci türev merkezi farkla."""
    h = 1e-4 * min(a, b)
    w0 = _levy_w(X, Y, a, b, q, D)
    w_xx = (_levy_w(X + h, Y, a, b, q, D) - 2 * w0 + _levy_w(X - h, Y, a, b, q, D)) / h ** 2
    w_yy = (_levy_w(X, Y + h, a, b, q, D) - 2 * w0 + _levy_w(X, Y - h, a, b, q, D)) / h ** 2
    return w0, -D * (w_xx + nu * w_yy), -D * (w_yy + nu * w_xx)


def _izgara(a, b, N):
    x = np.linspace(0.0, a, N)
    y = np.linspace(0.0, b, N)
    return np.meshgrid(x, y, indexing="ij")


def test_levy_referansi_tablo_ile_uyumlu():
    """Referansın kendisi: T&WK Tablo 8 (ν = 0,3; ezberden). a kısa kenar.
    Kare: w = 0,00406 qa⁴/D, M = 0,0479 qa². b/a = 2: w = 0,01013 qa⁴/D,
    M_x = 0,1017 qa², M_y = 0,0464 qa²."""
    for (a, b), (w_t, mx_t, my_t) in [((1.0, 1.0), (0.00406, 0.0479, 0.0479)),
                                      ((1.0, 2.0), (0.01013, 0.1017, 0.0464))]:
        w0, Mx, My = _levy_moments(np.array(a / 2), np.array(b / 2), a, b, 1.0, 1.0, 0.3)
        assert abs(float(w0) / w_t - 1) < 2e-3
        assert abs(float(Mx) / mx_t - 1) < 2e-3
        assert abs(float(My) / my_t - 1) < 2e-3


# ---------------------------------------------------------------------------
# 1) StaticNeuron.max_stress
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("Lx,Ly", [(1.0, 1.0), (1.0, 0.5)])
@pytest.mark.parametrize("N,dtype", [(64, torch.float32), (65, torch.float64)])
def test_max_stress_levy_referansi(Lx, Ly, N, dtype):
    """max_stress = ızgara düğümlerinde |σ| en büyüğü, z = h/2. Referans: aynı
    düğümlerde Lévy momentlerinden σ = 6M/h². 2:1 plakada uzun yöndeki σ_x
    merkezde değil x ≈ 0,4·Lx'te en büyüktür; referans bunu kendisi bulur.
    Eski FFT yolu: 15,6–23,5×."""
    sn = StaticNeuron(resolution=N, Lx=Lx, Ly=Ly, material=MAT, dtype=dtype)
    sx, sy = sn.max_stress(Q)
    X, Y = _izgara(Lx, Ly, N)
    _, Mx, My = _levy_moments(X, Y, Lx, Ly, Q, MAT.D, MAT.nu)
    sx_ref = 6.0 * np.abs(Mx).max() / MAT.h ** 2
    sy_ref = 6.0 * np.abs(My).max() / MAT.h ** 2
    assert abs(sx / sx_ref - 1) < 3e-3, f"σ_x/ref = {sx / sx_ref:.4f}"
    assert abs(sy / sy_ref - 1) < 3e-3, f"σ_y/ref = {sy / sy_ref:.4f}"


def test_max_stress_rijitlik_olceginden_bagimsiz():
    """stiffness_modulator bir E çarpanıdır (Ç11): çözüm s·D, gerilme s·E ile
    kurulur. Homojen plakada yük kontrollü saf eğilme gerilmesi E'den
    bağımsızdır; s = 2,5'te de Lévy referansını vermeli."""
    N = 65
    sn = StaticNeuron(resolution=N, Lx=1.0, Ly=1.0, material=MAT, dtype=torch.float64)
    with torch.no_grad():
        sn.stiffness_modulator.fill_(2.5)
    sx, _ = sn.max_stress(Q)
    X, Y = _izgara(1.0, 1.0, N)
    _, Mx, _ = _levy_moments(X, Y, 1.0, 1.0, Q, MAT.D, MAT.nu)
    sx_ref = 6.0 * np.abs(Mx).max() / MAT.h ** 2
    assert abs(sx / sx_ref - 1) < 3e-3, f"σ_x/ref = {sx / sx_ref:.4f}"


# ---------------------------------------------------------------------------
# 2) BeamNeuron3D moment / kesme
# ---------------------------------------------------------------------------

L_K, E_K, I_K = 1.0, 200e9, 1e-6


def _kiris(N, **kw):
    return BeamNeuron3D(length=L_K, resolution=N, E=E_K, I=I_K, A=1e-3, nu=0.3, **kw)


@pytest.mark.parametrize("N,dtype", [(64, torch.float32), (101, torch.float64),
                                     (256, torch.float64)])
def test_kiris_uniform_yuk_kapali_form(N, dtype):
    """forward(q): M = qx(L−x)/2, V = q(L/2−x), w_max = 5qL⁴/(384EI).
    Kesme serisi mesnette ~1/n_modes yakınsar (N=64'te %1,2); iç bölgede ve
    momentte hata ≤ 1e-3. Eski FFT yolu: M 24–96×, V 490–7800×."""
    b = _kiris(N)
    with torch.no_grad():
        o = b.forward(torch.full((N,), Q, dtype=dtype))
    x = np.linspace(0.0, L_K, N)
    M_ref = Q * x * (L_K - x) / 2
    V_ref = Q * (L_K / 2 - x)
    M = o["moment"].double().numpy()
    V = o["shear"].double().numpy()
    ic = (x > 0.1 * L_K) & (x < 0.9 * L_K)
    assert np.abs(M - M_ref).max() / (Q * L_K ** 2 / 8) < 1e-3
    assert np.abs(V - V_ref)[ic].max() / (Q * L_K / 2) < 1e-3
    assert np.abs(V - V_ref).max() / (Q * L_K / 2) < 1.5e-2
    w_ref = 5 * Q * L_K ** 4 / (384 * E_K * I_K)
    assert abs(o["max_displacement"] / w_ref - 1) < 1e-3


def test_kiris_ucgen_yuk_kapali_form():
    """Simetrik olmayan yük q = q₀x/L: R_A = q₀L/6,
    M = q₀x(L²−x²)/(6L), V = q₀(L²−3x²)/(6L)."""
    N = 101
    b = _kiris(N)
    x_t = torch.linspace(0.0, L_K, N, dtype=torch.float64)
    with torch.no_grad():
        f = b.euler_bernoulli_fields(Q * x_t / L_K)
    x = x_t.numpy()
    M_ref = Q * x * (L_K ** 2 - x ** 2) / (6 * L_K)
    V_ref = Q * (L_K ** 2 - 3 * x ** 2) / (6 * L_K)
    ic = (x > 0.1 * L_K) & (x < 0.9 * L_K)
    assert np.abs(f["moment"].numpy() - M_ref).max() / np.abs(M_ref).max() < 1e-3
    assert np.abs(f["shear"].numpy() - V_ref)[ic].max() / np.abs(V_ref).max() < 1e-3


def test_kiris_w_den_moment_ve_gerilme():
    """bending_moment / shear_force / max_stress(w, c) w'yi sinüs tabanına
    izdüşürür (float64 w). σ_max = (qL²/8)·c/I."""
    N = 101
    b = _kiris(N)
    with torch.no_grad():
        w = b.euler_bernoulli_solve(torch.full((N,), Q, dtype=torch.float64))
        M = b.bending_moment(w).numpy()
        V = b.shear_force(w).numpy()
    x = np.linspace(0.0, L_K, N)
    assert np.abs(M - Q * x * (L_K - x) / 2).max() / (Q * L_K ** 2 / 8) < 1e-3
    ic = (x > 0.1 * L_K) & (x < 0.9 * L_K)
    assert np.abs(V - Q * (L_K / 2 - x))[ic].max() / (Q * L_K / 2) < 1e-3
    c = 0.05
    s_ref = Q * L_K ** 2 / 8 * c / I_K
    assert abs(b.max_stress(w, c=c) / s_ref - 1) < 1e-3


def test_kiris_moment_gradyani_etki_cizgisi():
    """Ters problem: ∂M(L/2)/∂q_j yüke akar ve etki çizgisini verir:
    tekil P için M(L/2) = P·min(x_P, L−x_P)/2, yamuk ağırlığı dx ile.
    Etki çizgisi L/2'de kırıklı: sinüs serisi orada ~1/n_modes yakınsar
    (N=101'de %0,4); kırıktan uzakta hata ≤ 1e-4."""
    N = 101
    b = _kiris(N)
    q = torch.full((N,), Q, dtype=torch.float64, requires_grad=True)
    M_orta = b.euler_bernoulli_fields(q)["moment"][N // 2]
    M_orta.backward()
    x = np.linspace(0.0, L_K, N)
    dx = L_K / (N - 1)
    g_ref = dx * np.minimum(x, L_K - x) / 2
    g_ref[0] = g_ref[-1] = 0.0
    g = q.grad.numpy()
    uzak = np.abs(x - L_K / 2) > 0.1 * L_K
    assert np.abs(g - g_ref)[uzak].max() / g_ref.max() < 1e-4
    assert np.abs(g - g_ref).max() / g_ref.max() < 1e-2


def test_kiris_n_modes_sinirlari():
    with pytest.raises(ValueError):
        _kiris(16, n_modes=15)            # en çok resolution − 2 = 14
    assert _kiris(16).n_modes == 14


# ---------------------------------------------------------------------------
# 3) BucklingNeuron.rayleigh_quotient (ve ModalNeuron)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("Lx,Ly", [(1.0, 1.0), (1.0, 0.5), (0.6, 0.9)])
@pytest.mark.parametrize("m,n", [(1, 1), (2, 1), (1, 2), (3, 2)])
def test_rayleigh_izotrop_tek_mod_analitik_Ncr(Lx, Ly, m, n):
    """mode_shape(m,n) için λ·D = D(α²+β²)²/α² (dört kenar basit mesnet,
    tek eksenli x basısı). Eski FFT: (1,1) karede 18×, 2:1'de 24×."""
    bn = BucklingNeuron(64, Lx, Ly, MAT)
    lam = bn.rayleigh_quotient(bn.mode_shape(m, n)).item()
    al2, be2 = (m * math.pi / Lx) ** 2, (n * math.pi / Ly) ** 2
    ref = (al2 + be2) ** 2 / al2
    assert abs(lam / ref - 1) < 1e-5, f"λ/ref = {lam / ref:.6f}"


# Bağımsız rakamlarla bir laminat D matrisi (N·m); materials.py kullanılmaz.
D_ORT = [[52.0, 6.5, 0.0], [6.5, 21.0, 0.0], [0.0, 0.0, 8.0]]
D_ANI = [[52.0, 6.5, 4.0], [6.5, 21.0, 3.0], [4.0, 3.0, 8.0]]


@pytest.mark.parametrize("m,n", [(1, 1), (2, 1), (1, 3)])
def test_rayleigh_ozel_ortotropik_tek_mod(m, n):
    """D16 = D26 = 0: tek mod öz-fonksiyon, λ·D = (D11α⁴ + 2(D12+2D66)α²β²
    + D22β⁴)/α²."""
    Lx, Ly = 1.0, 0.5
    bn = BucklingNeuron(48, Lx, Ly, MAT, D_matrix=D_ORT)
    lam = bn.rayleigh_quotient(bn.mode_shape(m, n)).item()
    a, b = m * math.pi / Lx, n * math.pi / Ly
    D = D_ORT
    ref = (D[0][0] * a ** 4 + 2 * (D[0][1] + 2 * D[2][2]) * a * a * b * b
           + D[1][1] * b ** 4) / a ** 2 / MAT.D
    assert abs(lam / ref - 1) < 1e-5, f"λ/ref = {lam / ref:.6f}"


def _simpson(n, L):
    w = np.ones(n)
    w[1:-1:2] = 4.0
    w[2:-1:2] = 2.0
    return w * (L / (n - 1)) / 3.0


def test_rayleigh_laminat_D16_D26_cok_mod_simpson():
    """D16, D26 ≠ 0 ve çok modlu w: sin ve cos tabanları dik olmadığından
    ∫w_xx·w_xy ≠ 0. Referans: analitik türevlerin ince ızgarada (401²)
    Simpson integrali, λ = ∫κᵀDκ / (D·∫w_x²)."""
    Lx, Ly, N = 1.0, 0.5, 33
    modlar = [(1, 1, 1.0), (2, 1, 0.45), (1, 2, -0.3), (2, 2, 0.2), (3, 2, 0.1)]

    def alan(X, Y, lib):
        w = wx = wxx = wyy = wxy = 0.0
        for m, n, c in modlar:
            a, b = m * math.pi / Lx, n * math.pi / Ly
            sx, cx = lib.sin(a * X), lib.cos(a * X)
            sy, cy = lib.sin(b * Y), lib.cos(b * Y)
            w = w + c * sx * sy
            wx = wx + c * a * cx * sy
            wxx = wxx - c * a * a * sx * sy
            wyy = wyy - c * b * b * sx * sy
            wxy = wxy + c * a * b * cx * cy
        return w, wx, wxx, wyy, wxy

    NQ = 401
    X, Y = _izgara(Lx, Ly, NQ)
    _, wx, wxx, wyy, wxy = alan(X, Y, np)
    D = D_ANI
    U = (D[0][0] * wxx ** 2 + 2 * D[0][1] * wxx * wyy + D[1][1] * wyy ** 2
         + 4 * D[2][2] * wxy ** 2 + 4 * D[0][2] * wxx * wxy + 4 * D[1][2] * wyy * wxy)
    agirlik = np.outer(_simpson(NQ, Lx), _simpson(NQ, Ly))
    ref = (U * agirlik).sum() / (MAT.D * (wx ** 2 * agirlik).sum())

    x = torch.linspace(0.0, Lx, N, dtype=torch.float64)
    y = torch.linspace(0.0, Ly, N, dtype=torch.float64)
    Xt, Yt = torch.meshgrid(x, y, indexing="ij")
    w = alan(Xt, Yt, torch)[0]
    bn = BucklingNeuron(N, Lx, Ly, MAT, D_matrix=D_ANI)
    lam = bn.rayleigh_quotient(w).item()
    assert abs(lam / ref - 1) < 1e-8, f"λ/ref = {lam / ref:.10f}"

    # Bağlaşım terimleri gerçekten devrede: D16 = D26 = 0 ile sonuç farklı
    bn0 = BucklingNeuron(N, Lx, Ly, MAT, D_matrix=D_ORT)
    assert abs(bn0.rayleigh_quotient(w).item() / lam - 1) > 1e-3


def test_rayleigh_gradyani_kapali_form():
    """w(θ) = s11 + θ·s31 (kare, izotrop): λ(θ) = (A1 + θ²A3)/(B1 + θ²B3),
    A_m = (α_m² + β²)², B_m = α_m². autograd dλ/dθ kapalı türeve eşit olmalı
    (ters problem bu yola dayanıyor)."""
    N, L = 41, 1.0
    bn = BucklingNeuron(N, L, L, MAT)
    x = torch.linspace(0.0, L, N, dtype=torch.float64)
    X, Y = torch.meshgrid(x, x, indexing="ij")
    s11 = torch.sin(math.pi * X / L) * torch.sin(math.pi * Y / L)
    s31 = torch.sin(3 * math.pi * X / L) * torch.sin(math.pi * Y / L)
    theta = torch.tensor(0.3, dtype=torch.float64, requires_grad=True)
    lam = bn.rayleigh_quotient(s11 + theta * s31)
    lam.backward()
    b2 = (math.pi / L) ** 2
    A1, A3 = (b2 + b2) ** 2, (9 * b2 + b2) ** 2
    B1, B3 = b2, 9 * b2
    t = 0.3
    lam_ref = (A1 + t * t * A3) / (B1 + t * t * B3)
    g_ref = 2 * t * (A3 * B1 - A1 * B3) / (B1 + t * t * B3) ** 2
    assert abs(lam.item() / lam_ref - 1) < 1e-10
    assert abs(theta.grad.item() / g_ref - 1) < 1e-8


def test_rayleigh_sinirda_sifir_olmayan_alan_uyarir():
    spine._TEK_SEFERLIK_UYARILAR.discard("sinir:BucklingNeuron.rayleigh_quotient")
    bn = BucklingNeuron(32, 1.0, 1.0, MAT)
    with pytest.warns(UserWarning, match="sınırda"):
        bn.rayleigh_quotient(bn.mode_shape(1, 1) + 0.1)


@pytest.mark.parametrize("m,n", [(1, 1), (2, 3)])
def test_modal_rayleigh_analitik_frekans(m, n):
    """ω = (α_m² + β_n²)·√(D/ρh). Eski FFT: (1,1)'de 5×."""
    rho = 7850.0
    Lx, Ly = 1.0, 0.5
    mn = ModalNeuron(64, Lx, Ly, MAT, rho=rho)
    om = mn.rayleigh_quotient(mn.mode_shape(m, n)).item()
    ref = ((m * math.pi / Lx) ** 2 + (n * math.pi / Ly) ** 2) * math.sqrt(MAT.D / (rho * MAT.h))
    assert abs(om / ref - 1) < 1e-5, f"ω/ref = {om / ref:.6f}"


# ---------------------------------------------------------------------------
# 4) Periyodik varsayımı kalan kamu yolları: bir kez uyarı
# ---------------------------------------------------------------------------

def _uyari_temizle():
    for k in list(spine._TEK_SEFERLIK_UYARILAR):
        if k.startswith("periyodik:"):
            spine._TEK_SEFERLIK_UYARILAR.discard(k)


def test_periyodik_yollar_bir_kez_uyarir():
    _uyari_temizle()
    model = SPINE(resolution=16, Lx=1.0, Ly=1.0, material=MAT)
    w = model.get_mode_shape(1, 1)
    cagrilar = [
        ("SPINE.forward", lambda: model.forward(w)),
        ("BucklingNeuron.forward", lambda: model.buckling_residual(w)),
        ("BiharmonicNeuron.forward", lambda: BiharmonicNeuron(16)(w)),
        ("BeamNeuron3D.derivative", lambda: _kiris(16).derivative(torch.zeros(16), 2)),
    ]
    for ad, f in cagrilar:
        with pytest.warns(UserWarning, match="PERİYODİK") as kayit:
            f()
        assert any(ad in str(k.message) for k in kayit), ad
        with warnings.catch_warnings():
            warnings.simplefilter("error")      # ikinci çağrı sessiz
            f()
