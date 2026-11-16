"""T0 prototipinin doğruluk testleri (küçük, saniyeler içinde).

Çalıştırma: cd prototip/t0_tavan && ~/SPINE-calisma/env/bin/python -m pytest -q test_t0.py
"""
import numpy as np
import pytest
import scipy.sparse as sp
import scipy.sparse.linalg as spla

import sabitler as S
import fazalani as fa
import cozuculer as cz
import kehanet as kh


def kare_mesh(n):
    xs = np.linspace(0, 1, n + 1)
    X, Y = np.meshgrid(xs, xs, indexing='ij')
    p = np.column_stack([X.ravel(), Y.ravel()])
    idx = np.arange((n + 1) ** 2).reshape(n + 1, n + 1)
    a, b, c, d = idx[:-1, :-1].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel(), idx[:-1, 1:].ravel()
    t = np.concatenate([np.column_stack([a, b, c]), np.column_stack([a, c, d])])
    return p, t


def sinir_dof(p, tol=1e-12):
    kenar = (np.abs(p[:, 0]) < tol) | (np.abs(p[:, 0] - 1) < tol) | (np.abs(p[:, 1]) < tol) | (np.abs(p[:, 1] - 1) < tol)
    dug = np.where(kenar)[0]
    return np.sort(np.concatenate([2 * dug, 2 * dug + 1]))


@pytest.fixture(scope='module')
def sent_kucuk():
    p, t = fa.sent_mesh(0.03, 0.08, bant_yari=0.08)
    sabit, e = fa.sent_sinir(p)
    return fa.Model(p, t, sabit, e, ell=0.06)


# ------------------------------------------------------------------ montaj: scikit-fem ile eşitlik
def test_montaj_skfem_ile_ayni(sent_kucuk):
    from skfem import MeshTri, Basis, ElementTriP1, ElementTriP0, ElementVector, BilinearForm, LinearForm
    from skfem.helpers import ddot, sym_grad, trace, dot, grad
    m = sent_kucuk
    mesh = MeshTri(m.p.T.copy(), m.t.T.copy())
    vb = Basis(mesh, ElementVector(ElementTriP1()), intorder=2)
    sb = Basis(mesh, ElementTriP1(), intorder=2)
    b0 = Basis(mesh, ElementTriP0(), intorder=2)
    rng = np.random.default_rng(1)
    d = rng.uniform(0, 1, m.nn)
    H = rng.uniform(0, 500.0, m.ne)

    @BilinearForm
    def a(u, v, w):
        g = (1.0 - w['d']) ** 2 + m.k_res
        return g * (2 * m.mu * ddot(sym_grad(u), sym_grad(v)) + m.lam * trace(sym_grad(u)) * trace(sym_grad(v)))

    Kref = a.assemble(vb, d=sb.interpolate(d)).tocsr()
    K = m.K_serbest(m.g(d))
    assert abs(K - Kref).max() < 1e-9 * abs(Kref).max()

    @BilinearForm
    def ad(u, v, w):
        return m.Gc * m.ell * dot(grad(u), grad(v)) + (m.Gc / m.ell + 2 * w['H']) * u * v

    @LinearForm
    def ld(v, w):
        return 2 * w['H'] * v

    Aref = ad.assemble(sb, H=b0.interpolate(H)).tocsr()
    assert abs(m.Ad(H) - Aref).max() < 1e-10 * abs(Aref).max()
    assert np.allclose(m.bd(H), ld.assemble(sb, H=b0.interpolate(H)), rtol=1e-12, atol=1e-12)


def test_kisitli_yol_elemeye_esit(sent_kucuk):
    m = sent_kucuk
    d = np.random.default_rng(2).uniform(0, 0.9, m.nn)
    g = m.g(d)
    ubar = 3e-3
    K, b = m.K(g), m.b(g, ubar)
    Ks = m.K_serbest(g)
    f = np.where(m.serbest)[0]
    uD = ubar * m.desen
    u_ref = uD.copy()
    u_ref[f] = spla.spsolve(Ks[f][:, f].tocsc(), -(Ks @ uD)[f])
    u = spla.spsolve(K.tocsc(), b)
    assert np.allclose(u, u_ref, rtol=1e-9, atol=1e-14)
    assert abs(K - K.T).max() < 1e-9 * abs(K).max()
    # tepki kuvveti = üst kenar y-serbestliklerindeki iç kuvvet toplamı
    assert np.isclose(m.kuvvet(g, u), (Ks @ u)[m.desen > 0].sum(), rtol=1e-10)


# ------------------------------------------------------------------ u-adımı: yama testi ve MMS
def test_u_yama_testi():
    p, t = kare_mesh(6)
    p = p + 0.03 * np.random.default_rng(3).uniform(-1, 1, p.shape) * ((p > 0.01) & (p < 0.99))
    sabit = sinir_dof(p)
    m = fa.Model(p, t, sabit, np.zeros(2 * len(p)))
    g = m.g(np.full(m.nn, 0.3))
    u_tam = np.zeros(m.ndof)
    u_tam[0::2] = 1e-3 * (2 * p[:, 0] + 0.5 * p[:, 1])
    u_tam[1::2] = 1e-3 * (-0.3 * p[:, 0] + 1.5 * p[:, 1])
    Ks = m.K_serbest(g)
    f = np.where(m.serbest)[0]
    uD = np.where(m.serbest, 0.0, u_tam)
    u = uD.copy()
    u[f] = spla.spsolve(Ks[f][:, f].tocsc(), -(Ks @ uD)[f])
    assert np.max(np.abs(u - u_tam)) < 1e-12


def _mms_hata(n):
    """u* = (sin πx · sin πy, 0):  f = -div σ = ((λ+3μ)π² sin·sin, -(λ+μ)π² cos·cos). Düğüm hatası O(h²)."""
    p, t = kare_mesh(n)
    sabit = sinir_dof(p)
    m = fa.Model(p, t, sabit, np.zeros(2 * len(p)), k_res=0.0)
    g = m.g(np.zeros(m.nn))
    sx, sy = np.sin(np.pi * p[:, 0]), np.sin(np.pi * p[:, 1])
    cx, cy = np.cos(np.pi * p[:, 0]), np.cos(np.pi * p[:, 1])
    u_tam = np.zeros(m.ndof)
    u_tam[0::2] = sx * sy
    Sm, ind, ptr, _ = m._Ad_M
    Mk = sp.csr_matrix((Sm @ np.ones(m.ne), ind, ptr), shape=(m.nn, m.nn))   # tutarlı kütle
    yuk = np.zeros(m.ndof)
    yuk[0::2] = Mk @ ((m.lam + 3 * m.mu) * np.pi ** 2 * sx * sy)
    yuk[1::2] = Mk @ (-(m.lam + m.mu) * np.pi ** 2 * cx * cy)
    Ks = m.K_serbest(g)
    f = np.where(m.serbest)[0]
    uD = np.where(m.serbest, 0.0, u_tam)
    u = uD.copy()
    u[f] = spla.spsolve(Ks[f][:, f].tocsc(), (yuk - Ks @ uD)[f])
    return np.max(np.abs(u - u_tam))


def test_u_mms_yakinsama():
    e1, e2 = _mms_hata(8), _mms_hata(16)
    assert e2 < e1
    assert 3.0 < e1 / e2 < 5.0, (e1, e2)       # ikinci mertebe


# ------------------------------------------------------------------ psi+
def test_psi_arti_ozdeger_tanimi():
    p, t = kare_mesh(4)
    m = fa.Model(p, t, np.array([0]), np.zeros(2 * len(p)))
    u = np.random.default_rng(4).normal(0, 1e-3, m.ndof)
    e = m.gerinim(u)
    ref = np.empty(m.ne)
    for i in range(m.ne):
        T = np.array([[e[i, 0], e[i, 2] / 2, 0], [e[i, 2] / 2, e[i, 1], 0], [0, 0, 0.0]])
        w = np.linalg.eigvalsh(T)
        ref[i] = 0.5 * m.lam * max(w.sum(), 0) ** 2 + m.mu * np.sum(np.maximum(w, 0) ** 2)
    assert np.allclose(m.psi_arti(u), ref, rtol=1e-12)
    # saf çekme: psi+ = psi; saf bası: psi+ = 0
    uc = np.zeros(m.ndof)
    uc[0::2], uc[1::2] = 1e-3 * p[:, 0], 2e-3 * p[:, 1]
    assert np.allclose(m.psi_arti(uc), m.psi_tam(uc), rtol=1e-12)
    assert np.all(m.psi_arti(-uc) == 0.0)


# ------------------------------------------------------------------ d-adımı
def test_d_duzgun_H_analitik():
    p, t = kare_mesh(8)
    m = fa.Model(p, t, np.array([0]), np.zeros(2 * len(p)))
    H0 = 400.0
    H = np.full(m.ne, H0)
    d = spla.spsolve(m.Ad(H).tocsc(), m.bd(H))
    assert np.allclose(d, 2 * H0 / (m.Gc / m.ell + 2 * H0), rtol=1e-12)


def _d_profil_hata(nx):
    """H = 0, d(0, y) = 1: d(x) = cosh((L-x)/ell)/cosh(L/ell). ell = 0.1, L = 1."""
    ell = 0.1
    ny = 2
    xs, ys = np.linspace(0, 1, nx + 1), np.linspace(0, 2.0 / nx, ny + 1)
    X, Y = np.meshgrid(xs, ys, indexing='ij')
    p = np.column_stack([X.ravel(), Y.ravel()])
    idx = np.arange((nx + 1) * (ny + 1)).reshape(nx + 1, ny + 1)
    a, b, c, dd = idx[:-1, :-1].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel(), idx[:-1, 1:].ravel()
    t = np.concatenate([np.column_stack([a, b, c]), np.column_stack([a, c, dd])])
    m = fa.Model(p, t, np.array([0]), np.zeros(2 * len(p)), ell=ell)
    A = m.Ad(np.zeros(m.ne)).tocsr()
    sol = np.where(p[:, 0] < 1e-12)[0]
    ic = np.setdiff1d(np.arange(m.nn), sol)
    dD = np.zeros(m.nn)
    dD[sol] = 1.0
    d = dD.copy()
    d[ic] = spla.spsolve(A[ic][:, ic].tocsc(), -(A @ dD)[ic])
    tam = np.cosh((1 - p[:, 0]) / ell) / np.cosh(1 / ell)
    return np.max(np.abs(d - tam))


def test_d_ustel_profil_yakinsama():
    e1, e2 = _d_profil_hata(40), _d_profil_hata(80)
    assert e2 < 2e-3
    assert 3.0 < e1 / e2 < 5.0, (e1, e2)


# ------------------------------------------------------------------ çözücüler
def test_pcg_ve_deflasyon(sent_kucuk):
    m = sent_kucuk
    d = np.zeros(m.nn)
    # çatlak: y = 0.5 çevresinde x > 0.5 boyunca d ≈ 1 → küçük özdeğerler
    d[(np.abs(m.p[:, 1] - 0.5) < 0.02) & (m.p[:, 0] > 0.45) & (m.p[:, 0] < 0.9)] = 0.999
    g = m.g(d)
    K, b = m.K(g), m.b(g, 1e-3)
    x_ref = spla.spsolve(K.tocsc(), b)
    kinv = 1.0 / K.diagonal()
    M = lambda r: kinv * r
    ref = cz.ref_norm(b, M)
    x, n0 = cz.pcg(K, b, None, M, ref, maxiter=20000)
    assert np.linalg.norm(x - x_ref) < 1e-6 * np.linalg.norm(x_ref)
    lu = kh.lu_kur(K)
    lam, Z = kh.oz_ham(K, lu, 8)
    assert np.allclose(K @ Z, Z * lam, atol=1e-6 * lam.max() * 10)
    df = cz.Deflasyon(K, Z)
    x2, n1 = cz.pcg(K, b, None, M, ref, maxiter=20000, defl=df)
    assert np.linalg.norm(x2 - x_ref) < 1e-6 * np.linalg.norm(x_ref)
    assert n1 < n0
    # bozuk Z ile de doğru çözüm (deflasyon yalnız hızı etkiler)
    Zb = kh.boz(Z, 0.3, np.random.default_rng(0), m.serbest)
    x3, _ = cz.pcg(K, b, None, M, ref, maxiter=20000, defl=cz.Deflasyon(K, Zb))
    assert np.linalg.norm(x3 - x_ref) < 1e-6 * np.linalg.norm(x_ref)


def test_bozma_acisi(sent_kucuk):
    m = sent_kucuk
    Z = np.random.default_rng(5).standard_normal((m.ndof, 6))
    Z[~m.serbest] = 0
    Q, _ = np.linalg.qr(Z)
    for s in (0.1, 0.3):
        Zb = kh.boz(Z, s, np.random.default_rng(6), m.serbest)
        assert np.max(np.abs(Zb[~m.serbest])) < 1e-14
        # her sütun kesin alt uzaya tam θ açısı yapar
        kalan = np.linalg.norm(Zb - Q @ (Q.T @ Zb), axis=0) / np.linalg.norm(Zb, axis=0)
        assert np.allclose(kalan, s, rtol=1e-10)
        Qb, _ = np.linalg.qr(Zb)
        assert np.allclose(kh.asal_aci_sin(Q, Qb), s, rtol=0.1)
    assert np.allclose(kh.asal_aci_sin(Q, np.linalg.qr(kh.boz(Z, 0.0, None, m.serbest))[0]), 0, atol=1e-7)


def test_onkosullu_ozcift(sent_kucuk):
    m = sent_kucuk
    d = np.zeros(m.nn)
    d[(np.abs(m.p[:, 1] - 0.5) < 0.02) & (m.p[:, 0] > 0.45)] = 0.999
    K = m.K(m.g(d))
    ml = cz.amg_kur(K, m.rijit_modlar())
    M = cz.v_dongu(ml)
    # V döngüsü doğrusal ve simetrik olmalı (PCG ön koşullayıcısı)
    r1, r2 = np.random.default_rng(7).standard_normal((2, m.ndof))
    assert np.isclose(r1 @ M(r2), r2 @ M(r1), rtol=1e-8)
    assert np.allclose(M(2.5 * r1 + r2), 2.5 * M(r1) + M(r2), rtol=1e-9, atol=1e-12)
    lam, Z, yak = kh.oz_onkosullu(K, M, kh.lu_kur(K), 6, tohum=1)
    assert yak
    for j in range(6):
        z = Z[:, j]
        assert np.linalg.norm(M(K @ z) - lam[j] * z) < 1e-4 * np.linalg.norm(z)
    assert np.all(np.diff(lam) >= 0) and lam[0] > 0


def test_b1_b2_ayni_cozum(sent_kucuk):
    m = sent_kucuk
    d = np.zeros(m.nn)
    d[(np.abs(m.p[:, 1] - 0.5) < 0.02) & (m.p[:, 0] > 0.45) & (m.p[:, 0] < 0.8)] = 0.99
    g = m.g(d)
    K, b = m.K(g), m.b(g, 2e-3)
    x_ref = spla.spsolve(K.tocsc(), b)
    for coz in (cz.DogrudanLU(), cz.DogrudanLU(sirala_bir_kez=False)):
        for _ in range(2):          # ikinci çağrı saklı sıralamayı kullanır
            x, *_ = coz.coz(K, b, d)
            assert np.linalg.norm(x - x_ref) < 1e-9 * np.linalg.norm(x_ref)
    for amg in (dict(strength=('symmetric', {'theta': 0.0})), dict(strength=('evolution', {}))):
        for m_gd in (0, 3):
            b2 = cz.AmgPcg(m.rijit_modlar(), tau=0.2, geri_donusum=m_gd, amg=amg)
            b2.yeni_adim(0.0, 2e-3)
            for _ in range(3):
                x, n, *_ = b2.coz(K, b, d)
                assert np.linalg.norm(x - x_ref) < 1e-6 * np.linalg.norm(x_ref)
            # gerçek ön koşullu göreli rezidü ölçütü sağlanıyor mu?
            r = b - K @ x
            assert np.sqrt(r @ b2.M(r)) <= 1.01 * S.TOL_DOGRUSAL * np.sqrt(b @ b2.M(b))


def test_kademeli_yontemler_ayni_egri(sent_kucuk):
    """Küçük SENT (ell = 0.06): B1 ve B2 aynı kuvvet–yer değiştirme eğrisini vermeli."""
    m = sent_kucuk
    ub = np.linspace(2e-3, 1.4e-2, 7)
    r1 = fa.kos_tam(m, ub, cz.DogrudanLU(), cz.DCozLU(), maks_dis=400)
    r2 = fa.kos_tam(m, ub, cz.AmgPcg(m.rijit_modlar(), tau=0.2), cz.DCozPcg('jacobi'), maks_dis=400)
    assert r1.gecerli and r2.gecerli
    assert np.allclose(r1.kuvvet, r2.kuvvet, rtol=5e-3, atol=1e-3 * r1.kuvvet.max())
    assert abs(r1.kuvvet.max() - r2.kuvvet.max()) <= 1e-4 * r1.kuvvet.max()
    assert r1.kuvvet.max() > 5 * r1.kuvvet[-1]          # tepe sonrası yumuşama yakalandı
    assert 0.9 < r1.d_son.max() < 1.0 + 1e-6
