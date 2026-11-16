"""T0 tavan testi — AT2 hibrit faz-alanı, P1 üçgen, kademeli çözüm (atılacak prototip).

Formülasyon (ön kayıt §2; Ambati–Gerasimov–De Lorenzis 2015, ezberden):
  u-adımı : div( g(d) C : eps(u) ) = 0,           g(d) = (1-d)^2 + k_res   (bütün rijitlik bozunur)
  d-adımı : (G_c/ell + 2H) d - G_c ell lap(d) = 2H, H = max psi+ (Miehe spektral ayrışımı)
  H yalnız KABUL EDİLEN yük adımında güncellenir; adım içinde H_deneme = max(H_kabul, psi+(u)).
İkisi de doğrusal SPD.

Montaj: eleman matrisleri bir kez hesaplanır; K(d).data = S @ g_e + sabit. Yani her kademeli
iterasyonda montaj tek bir seyrek matris-vektör çarpımıdır (taban güçlü olsun diye).
scikit-fem ile birebir eşitlik test_t0.py içinde sınanır.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp

import sabitler as S


# ----------------------------------------------------------------------------- mesh
def sent_mesh(h_bant: float, h_uzak: float, bant_yari: float = 0.05,
              bant_x0: float = 0.42, gecis: float = 0.25):
    """SENT karesi; çentik çift düğümlü yarık (sol kenardan (0.5, 0.5)'e).

    Alt ve üst yarı iki ayrı yüzeydir; yalnız x ∈ [0.5, 1] arayüzünü paylaşırlar. Yarığın iki
    dudağı ayrı eğridir (yerleşik çekirdekte çakışan noktalar birleştirilmez).
    Dönüş: p (N,2), t (M,3).
    """
    import gmsh
    L, cx, cy = S.KENAR, S.CENTIK_UCU_X, S.CENTIK_Y
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setNumber("General.NumThreads", 1)
        g = gmsh.model.geo
        P = lambda x, y: g.addPoint(x, y, 0.0)
        p1, p2, p3, p4, p5 = P(0, 0), P(L, 0), P(L, cy), P(cx, cy), P(0, cy)
        p6, p7, p8 = P(L, L), P(0, L), P(0, cy)
        l1, l2, l3 = g.addLine(p1, p2), g.addLine(p2, p3), g.addLine(p3, p4)
        l4, l5 = g.addLine(p4, p5), g.addLine(p5, p1)
        l6, l7, l8 = g.addLine(p3, p6), g.addLine(p6, p7), g.addLine(p7, p8)
        l9 = g.addLine(p8, p4)
        s1 = g.addPlaneSurface([g.addCurveLoop([l1, l2, l3, l4, l5])])
        s2 = g.addPlaneSurface([g.addCurveLoop([l9, -l3, l6, l7, l8])])
        g.synchronize()
        f = gmsh.model.mesh.field
        box = f.add("Box")
        f.setNumber(box, "VIn", h_bant)
        f.setNumber(box, "VOut", h_uzak)
        f.setNumber(box, "XMin", bant_x0)
        f.setNumber(box, "XMax", L + 1.0)
        f.setNumber(box, "YMin", cy - bant_yari)
        f.setNumber(box, "YMax", cy + bant_yari)
        f.setNumber(box, "Thickness", gecis)
        f.setAsBackgroundMesh(box)
        for ad in ("MeshSizeExtendFromBoundary", "MeshSizeFromPoints", "MeshSizeFromCurvature"):
            gmsh.option.setNumber("Mesh." + ad, 0)
        gmsh.option.setNumber("Mesh.Algorithm", 6)   # Frontal-Delaunay
        gmsh.model.mesh.generate(2)
        tags, xyz, _ = gmsh.model.mesh.getNodes()
        xyz = xyz.reshape(-1, 3)
        _, _, conn = gmsh.model.mesh.getElements(2)
        conn = np.asarray(conn[0], dtype=np.int64).reshape(-1, 3)
    finally:
        gmsh.finalize()
    kullanilan = np.unique(conn)
    harita = -np.ones(int(tags.max()) + 1, dtype=np.int64)
    sira = np.argsort(tags)
    harita[tags[sira].astype(np.int64)] = sira
    yeni = -np.ones(len(tags), dtype=np.int64)
    idx = harita[kullanilan]
    yeni[idx] = np.arange(len(idx))
    p = xyz[idx, :2].copy()
    t = yeni[harita[conn]]
    return p, t


def sent_sinir(p: np.ndarray, tol: float = 1e-9):
    """SENT sınır koşulu: alt kenar tam tutulu, üst kenarda u_y = ū (u_x serbest).

    Dönüş: (sabit serbestlik dereceleri, birim desen e). u_D = ū · e.
    """
    alt = np.where(np.abs(p[:, 1]) < tol)[0]
    ust = np.where(np.abs(p[:, 1] - S.KENAR) < tol)[0]
    sabit = np.concatenate([2 * alt, 2 * alt + 1, 2 * ust + 1])
    e = np.zeros(2 * len(p))
    e[2 * ust + 1] = 1.0
    return np.sort(sabit), e


# ----------------------------------------------------------------------------- model
class Model:
    """P1 üçgen ön hesap: K(d), b(d, ū), tepki kuvveti, psi+, A_d(H), b_d(H)."""

    def __init__(self, p, t, sabit, desen, E=S.E_MODUL, nu=S.POISSON, Gc=S.G_C,
                 ell=S.ELL, k_res=S.K_RES_ANA):
        p = np.asarray(p, float)
        t = np.asarray(t, np.int64).copy()
        x = p[t]
        d1, d2 = x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]
        det = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]
        ters = det < 0
        t[ters] = t[ters][:, [0, 2, 1]]
        x = p[t]
        d1, d2 = x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]
        det = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]
        if np.any(det <= 0):
            raise ValueError("dejenere eleman")
        self.p, self.t = p, t
        self.nn, self.ne = len(p), len(t)
        self.ndof = 2 * self.nn
        self.E, self.nu, self.Gc, self.ell, self.k_res = E, nu, Gc, ell, k_res
        self.lam = E * nu / ((1 + nu) * (1 - 2 * nu))      # düzlem şekil değiştirme
        self.mu = E / (2 * (1 + nu))
        A = 0.5 * det
        self.alan = A
        X, Y = x[:, :, 0], x[:, :, 1]
        bb = np.stack([Y[:, 1] - Y[:, 2], Y[:, 2] - Y[:, 0], Y[:, 0] - Y[:, 1]], 1) / det[:, None]
        cc = np.stack([X[:, 2] - X[:, 1], X[:, 0] - X[:, 2], X[:, 1] - X[:, 0]], 1) / det[:, None]
        self.dN = np.stack([bb, cc], 2)                     # (M,3,2)
        B = np.zeros((self.ne, 3, 6))
        B[:, 0, 0::2] = bb
        B[:, 1, 1::2] = cc
        B[:, 2, 0::2] = cc
        B[:, 2, 1::2] = bb
        self.B = B
        lam, mu = self.lam, self.mu
        self.C = np.array([[lam + 2 * mu, lam, 0.0], [lam, lam + 2 * mu, 0.0], [0.0, 0.0, mu]])
        Ke0 = A[:, None, None] * np.einsum('mki,kl,mlj->mij', B, self.C, B)
        self.Ke0 = Ke0
        self.edof = np.stack([2 * t, 2 * t + 1], 2).reshape(self.ne, 6)
        # gerinim için düz seyrek işlemci: eps (3M) = Bg @ u
        r = np.repeat(np.arange(3 * self.ne).reshape(self.ne, 3), 6, axis=1).ravel()
        c = np.repeat(self.edof, 3, axis=0).reshape(self.ne, 3, 6).ravel()
        self.Bg = sp.csr_matrix((B.ravel(), (r, c)), shape=(3 * self.ne, self.ndof))

        self.sabit = np.asarray(sabit, np.int64)
        self.desen = np.asarray(desen, float)
        serbest = np.ones(self.ndof, bool)
        serbest[self.sabit] = False
        self.serbest = serbest

        el = np.repeat(np.arange(self.ne), 36)
        R = np.repeat(self.edof, 6, axis=1).ravel()
        Cc = np.tile(self.edof, (1, 6)).ravel()
        V = Ke0.ravel()
        # kısıtsız K
        self._K_ser = self._desen_kur(R, Cc, V, el, self.ndof, self.ne)
        # kısıtlı K: sabit satır/sütunlar atılır, köşegene s_D konur
        kap = serbest[R] & serbest[Cc]
        K1 = self._K_ser[0] @ np.ones(self.ne)
        ind, ptr = self._K_ser[1], self._K_ser[2]
        satir = np.repeat(np.arange(self.ndof), np.diff(ptr))
        self.s_D = float(np.mean(K1[satir == ind]))
        self._K_kis = self._desen_kur(R[kap], Cc[kap], V[kap], el[kap], self.ndof, self.ne,
                                      ek_kosegen=self.sabit, ek_deger=self.s_D)
        # sağ taraf / tepki: G[:, e] = K_e0 · desen_e
        Gv = np.einsum('mij,mj->mi', Ke0, self.desen[self.edof])
        self.G = sp.csr_matrix((Gv.ravel(), (self.edof.ravel(), np.repeat(np.arange(self.ne), 6))),
                               shape=(self.ndof, self.ne))
        self._b_sabit = self.s_D * self.desen

        # d-adımı
        el9 = np.repeat(np.arange(self.ne), 9)
        Rd = np.repeat(t, 3, axis=1).ravel()
        Cd = np.tile(t, (1, 3)).ravel()
        Le = A[:, None, None] * np.einsum('mik,mjk->mij', self.dN, self.dN)
        Me = A[:, None, None] / 12.0 * (np.ones((3, 3)) + np.eye(3))[None]
        self._Ad_M = self._desen_kur(Rd, Cd, Me.ravel(), el9, self.nn, self.ne)
        tab = self._desen_kur(Rd, Cd, (Gc * ell * Le + Gc / ell * Me).ravel(), el9, self.nn, self.ne)
        self._Ad_taban = tab[0] @ np.ones(self.ne)
        assert np.array_equal(tab[1], self._Ad_M[1])
        self.Rm = sp.csr_matrix((np.repeat(A / 3.0, 3), (t.ravel(), np.repeat(np.arange(self.ne), 3))),
                                shape=(self.nn, self.ne))

    @staticmethod
    def _desen_kur(R, C, V, el, n, ne, ek_kosegen=None, ek_deger=0.0):
        """(satır, sütun) çiftlerini CSR sırasına dizer; data = Sm @ w (+ sabit)."""
        anahtar = R.astype(np.int64) * n + C
        hepsi = anahtar
        if ek_kosegen is not None:
            hepsi = np.concatenate([anahtar, ek_kosegen * n + ek_kosegen])
        tek = np.unique(hepsi)
        idx = np.searchsorted(tek, anahtar)
        Sm = sp.csr_matrix((V, (idx, el)), shape=(len(tek), ne))
        Sm.sum_duplicates()
        sabit = np.zeros(len(tek))
        if ek_kosegen is not None:
            sabit[np.searchsorted(tek, ek_kosegen * n + ek_kosegen)] = ek_deger
        indices = (tek % n).astype(np.int32)
        indptr = np.zeros(n + 1, dtype=np.int32)
        np.cumsum(np.bincount(tek // n, minlength=n), out=indptr[1:])
        return Sm, indices, indptr, sabit

    # ---- u-adımı
    def g(self, d: np.ndarray) -> np.ndarray:
        """Eleman başına bozunum: (1-d)^2'nin P1 elemanda TAM ortalaması + k_res."""
        a = 1.0 - d[self.t]
        a0, a1, a2 = a[:, 0], a[:, 1], a[:, 2]
        return (a0 * a0 + a1 * a1 + a2 * a2 + a0 * a1 + a1 * a2 + a2 * a0) / 6.0 + self.k_res

    def K(self, g: np.ndarray) -> sp.csr_matrix:
        Sm, ind, ptr, sabit = self._K_kis
        return sp.csr_matrix((Sm @ g + sabit, ind, ptr), shape=(self.ndof, self.ndof))

    def K_serbest(self, g: np.ndarray) -> sp.csr_matrix:
        Sm, ind, ptr, _ = self._K_ser
        return sp.csr_matrix((Sm @ g, ind, ptr), shape=(self.ndof, self.ndof))

    def b(self, g: np.ndarray, ubar: float) -> np.ndarray:
        v = self.G @ g
        return np.where(self.serbest, -ubar * v, ubar * self._b_sabit)

    def kuvvet(self, g: np.ndarray, u: np.ndarray) -> float:
        """Desenli kenardaki toplam tepki: eᵀ K_kısıtsız(g) u."""
        return float((self.G @ g) @ u)

    def gerinim(self, u: np.ndarray) -> np.ndarray:
        return (self.Bg @ u).reshape(self.ne, 3)

    def psi_arti(self, u: np.ndarray) -> np.ndarray:
        """Miehe spektral ayrışımı, düzlem şekil değiştirme (eps_zz = 0)."""
        e = self.gerinim(u)
        iz = e[:, 0] + e[:, 1]
        yar = np.sqrt((0.5 * (e[:, 0] - e[:, 1])) ** 2 + (0.5 * e[:, 2]) ** 2)
        e1, e2 = 0.5 * iz + yar, 0.5 * iz - yar
        izp, e1p, e2p = np.maximum(iz, 0), np.maximum(e1, 0), np.maximum(e2, 0)
        return 0.5 * self.lam * izp * izp + self.mu * (e1p * e1p + e2p * e2p)

    def psi_tam(self, u: np.ndarray) -> np.ndarray:
        e = self.gerinim(u)
        s = e @ self.C.T
        return 0.5 * np.einsum('mi,mi->m', e, s)

    # ---- d-adımı
    def Ad(self, H: np.ndarray) -> sp.csr_matrix:
        Sm, ind, ptr, _ = self._Ad_M
        return sp.csr_matrix((self._Ad_taban + Sm @ (2.0 * H), ind, ptr), shape=(self.nn, self.nn))

    def bd(self, H: np.ndarray) -> np.ndarray:
        return self.Rm @ (2.0 * H)

    def rijit_modlar(self) -> np.ndarray:
        """2B rijit cisim modları (3 sütun); sabit serbestlik derecelerinde sıfır."""
        Bm = np.zeros((self.ndof, 3))
        Bm[0::2, 0] = 1.0
        Bm[1::2, 1] = 1.0
        Bm[0::2, 2] = -(self.p[:, 1] - 0.5 * S.KENAR)
        Bm[1::2, 2] = self.p[:, 0] - 0.5 * S.KENAR
        Bm[self.sabit] = 0.0
        return Bm


# ----------------------------------------------------------------------------- sürücü
@dataclass
class Sonuc:
    ubar: np.ndarray
    kuvvet: np.ndarray
    dis_iter: np.ndarray                 # adım başına kademeli iterasyon sayısı
    sure: dict                           # kategori -> saniye
    toplam: float
    gunluk: dict = field(default_factory=dict)   # iterasyon başına diziler
    d_son: np.ndarray | None = None
    gecerli: bool = True


def kos_tam(model: Model, ubars, ucoz, dcoz, tol_d=S.TOL_KADEMELI, maks_dis=S.MAKS_DIS_ITER,
            gozlemci=None, maks_sure=None, d_kaydet=None) -> Sonuc:
    """Tam yük geçmişi. ucoz.coz(K, b, d, ctx) -> (u, n_it, t_kur, t_coz); dcoz.coz(A, b, x0) -> (d, n_it, t).

    gozlemci(ctx) her u-çözümünden sonra çağrılır; süresi 'gozlemci' kategorisine yazılır ve
    toplamdan DÜŞÜLÜR (ölçüm kancası, yöntemin parçası değil).
    """
    pc = time.perf_counter
    sure = dict(montaj_u=0.0, kurulum_u=0.0, cozum_u=0.0, psi=0.0, montaj_d=0.0, cozum_d=0.0,
                gozlemci=0.0)
    d = np.zeros(model.nn)
    H = np.zeros(model.ne)
    u = np.zeros(model.ndof)
    F, nit = [], []
    L = dict(adim=[], it=[], n_u=[], t_kur=[], t_coz=[], n_d=[], t_d=[], err=[])
    ubar_once = 0.0
    kure = 0
    gecerli = True
    t_bas = pc()
    for s, ubar in enumerate(ubars):
        ucoz.yeni_adim(ubar_once, ubar)
        it = 0
        while True:
            t0 = pc()
            g = model.g(d)
            K = model.K(g)
            b = model.b(g, ubar)
            t1 = pc()
            ctx = dict(adim=s, it=it, kure=kure, ubar=ubar, d=d, g=g, model=model)
            u, n_u, t_kur, t_coz = ucoz.coz(K, b, d, ctx)
            t2 = pc()
            if gozlemci is not None:
                ctx.update(K=K, b=b, u=u, ucoz=ucoz)
                gozlemci(ctx)
            t3 = pc()
            psi = model.psi_arti(u)
            Ht = np.maximum(H, psi)
            t4 = pc()
            Ad = model.Ad(Ht)
            bdv = model.bd(Ht)
            t5 = pc()
            d_yeni, n_d, _ = dcoz.coz(Ad, bdv, d)
            t6 = pc()
            err = float(np.max(np.abs(d_yeni - d)))
            d = d_yeni
            sure['montaj_u'] += t1 - t0
            sure['kurulum_u'] += t_kur
            sure['cozum_u'] += t_coz
            sure['gozlemci'] += t3 - t2
            sure['psi'] += t4 - t3
            sure['montaj_d'] += t5 - t4
            sure['cozum_d'] += t6 - t5
            for k_, v_ in zip(('adim', 'it', 'n_u', 't_kur', 't_coz', 'n_d', 't_d', 'err'),
                              (s, it, n_u, t_kur, t_coz, n_d, t6 - t5, err)):
                L[k_].append(v_)
            it += 1
            kure += 1
            if err <= tol_d:
                break
            if it >= maks_dis or (maks_sure is not None and pc() - t_bas > maks_sure):
                gecerli = False
                break
        H = Ht
        F.append(model.kuvvet(g, u))
        nit.append(it)
        ubar_once = ubar
        if d_kaydet is not None:
            d_kaydet(s, ubar, d, u)
        if not gecerli:
            break
    toplam = pc() - t_bas - sure['gozlemci']
    sure['diger'] = toplam - sum(v for k_, v in sure.items() if k_ != 'gozlemci')
    return Sonuc(np.asarray(ubars[:len(F)], float), np.asarray(F), np.asarray(nit), sure, toplam,
                 {k_: np.asarray(v) for k_, v in L.items()}, d, gecerli)


def yuk_programi(u_kaba=4.0e-3, du_kaba=5.0e-4, u_ince=6.5e-3, du_ince=5.0e-5,
                 n_son=5, du_son=2.5e-4):
    """Monoton üst kenar yer değiştirmesi [mm]: kaba → ince (tepe çevresi) → kaba (tepe sonrası)."""
    a = np.arange(1, int(round(u_kaba / du_kaba)) + 1) * du_kaba
    b_ = u_kaba + np.arange(1, int(round((u_ince - u_kaba) / du_ince)) + 1) * du_ince
    c = u_ince + np.arange(1, n_son + 1) * du_son
    return np.concatenate([a, b_, c])
