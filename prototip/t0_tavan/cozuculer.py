"""T0 tavan testi — doğrusal çözücüler: (deflasyonlu) PCG, B1 (SuperLU), B2 (SA-AMG), B3 (geri dönüşüm).

Durma ölçütü bütün Krylov yollarında aynıdır (ön kayıt §6):
    sqrt(rᵀ M⁻¹ r) <= TOL · sqrt(bᵀ M⁻¹ b)
Sıcak başlangıçta bᵀM⁻¹b ayrı bir ön koşullayıcı uygulaması ister; bu değer yük adımı ve hiyerarşi
değişmedikçe yeniden kullanılır (b ∝ ū; adım içinde yalnız üst kenar elemanlarının g'siyle değişir).
"""
from __future__ import annotations

import time
from collections import deque

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
import scipy.sparse.linalg as spla

import sabitler as S

pc = time.perf_counter


# ----------------------------------------------------------------------------- deflasyon
class Deflasyon:
    """Z ile deflasyon: AZ, E = ZᵀAZ (Cholesky). Kurulum süresi t_kur'da."""

    def __init__(self, A, Z, ortogonallestir=True):
        t0 = pc()
        if ortogonallestir:
            Z, _ = np.linalg.qr(Z)
        self.Z = np.ascontiguousarray(Z)
        self.AZ = np.ascontiguousarray(A @ self.Z)
        E = self.Z.T @ self.AZ
        self.cho = sla.cho_factor(0.5 * (E + E.T), check_finite=False)
        self.t_kur = pc() - t0
        self.t_uyg = 0.0

    def kaba(self, v):
        """Z E⁻¹ v'nin katsayıları."""
        return sla.cho_solve(self.cho, v, check_finite=False)


def pcg(A, b, x0, M, ref, maxiter=S.MAKS_PCG, defl: Deflasyon | None = None):
    """(Deflasyonlu) ön koşullu eşlenik gradyan (Saad–Yeung–Erhel–Guyomarc'h 2000 biçimi, ezberden).

    ref: mutlak eşik (TOL · sqrt(bᵀM⁻¹b)). Dönüş: (x, iterasyon).
    """
    x = np.zeros_like(b) if x0 is None else x0.copy()
    r = b - A @ x
    if defl is not None:
        mu = defl.kaba(defl.Z.T @ r)
        x += defl.Z @ mu
        r -= defl.AZ @ mu
    z = M(r)
    rz = float(r @ z)
    if rz <= ref * ref:
        return x, 0
    p = z - defl.Z @ defl.kaba(defl.AZ.T @ z) if defl is not None else z.copy()
    for k in range(1, maxiter + 1):
        Ap = A @ p
        alfa = rz / float(p @ Ap)
        x += alfa * p
        r -= alfa * Ap
        z = M(r)
        rz_y = float(r @ z)
        if rz_y <= ref * ref:
            return x, k
        beta = rz_y / rz
        rz = rz_y
        p *= beta
        p += z
        if defl is not None:
            p -= defl.Z @ defl.kaba(defl.AZ.T @ z)
    return x, maxiter


def geri_donusum_defl(K, G, ek=None):
    """B3 deflasyonu: G'nin (son m çözüm) sütun uzayı; ek verilirse [ek, G] birleşimi. QR + rank süzgeci."""
    Q, R = np.linalg.qr(G if ek is None else np.column_stack([ek, G]))
    cap = np.abs(np.diag(R))
    return Deflasyon(K, Q[:, cap > 1e-10 * cap.max()], ortogonallestir=False)


def ref_norm(b, M, tol=S.TOL_DOGRUSAL):
    return tol * float(np.sqrt(max(b @ M(b), 0.0)))


# ----------------------------------------------------------------------------- AMG
def v_dongu(ml):
    """pyamg hiyerarşisinin tek V döngüsü, sarmalayıcı yükü olmadan (sıfır başlangıç → doğrusal, simetrik)."""
    f = ml._MultilevelSolver__solve

    def M(r):
        x = np.zeros_like(r)
        f(0, x, r, 'V')
        return x
    return M


AMG_VARSAYILAN = dict(strength=('symmetric', {'theta': 0.0}),
                      smooth=('jacobi', {'omega': 4.0 / 3.0}),
                      presmoother=('gauss_seidel', {'sweep': 'symmetric', 'iterations': 1}),
                      postsmoother=('gauss_seidel', {'sweep': 'symmetric', 'iterations': 1}),
                      improve_candidates=None, max_coarse=50, blok=2, rbm=True)


def amg_kur(K, Bm, **kw):
    import pyamg
    a = dict(AMG_VARSAYILAN)
    a.update(kw)
    blok = a.pop('blok')
    rbm = a.pop('rbm')
    A = K.tobsr(blocksize=(blok, blok)) if blok > 1 else K
    return pyamg.smoothed_aggregation_solver(A, B=Bm if rbm else None, **a)


class AmgPcg:
    """B2: SA-AMG ön koşullu PCG; sıcak başlangıç; hiyerarşi hasar eşiğine kadar yeniden kullanılır.

    tau     : max|d - d_kurulum| > tau olunca hiyerarşi yeniden kurulur (None → her çözümde).
    it_carpan: PCG iterasyonu, son kurulumdan hemen sonraki sayının bu katını aşarsa da yeniden kurulur
               (None → kapalı).
    geri_donusum (B3): son m çözümden kurulan küçük Z ile deflasyon (0 → kapalı).
    """

    def __init__(self, Bm, tau=0.2, it_carpan=None, sicak=True, geri_donusum=0, amg=None,
                 tol=S.TOL_DOGRUSAL):
        self.Bm, self.tau, self.it_carpan, self.sicak = Bm, tau, it_carpan, sicak
        self.m = geri_donusum
        self.amg = amg or {}
        self.tol = tol
        self.ml = None
        self.M = None
        self.d_kur = None
        self.x_once = None
        self.ref = None
        self.it_taban = None
        self.yenile = True
        self.gecmis = deque(maxlen=max(self.m, 1))
        self.n_kur = 0
        self.son = {}

    def yeni_adim(self, ubar_once, ubar):
        """Yeni yük adımı: saklı çözümler ū oranıyla ölçeklenir (doğrusal dış değerleme)."""
        olcek = ubar / ubar_once if ubar_once > 0 else 1.0
        if olcek != 1.0:
            if self.x_once is not None:
                self.x_once = self.x_once * olcek
            for v in self.gecmis:
                v *= olcek
        self.ref = None

    def coz(self, K, b, d, ctx=None):
        t0 = pc()
        if (self.yenile or self.ml is None or self.tau is None
                or float(np.max(np.abs(d - self.d_kur))) > self.tau):
            self.ml = amg_kur(K, self.Bm, **self.amg)
            self.M = v_dongu(self.ml)
            self.d_kur = d.copy()
            self.ref = None
            self.it_taban = None
            self.yenile = False
            self.n_kur += 1
        t1 = pc()
        if self.ref is None:
            self.ref = ref_norm(b, self.M, self.tol)
        x0 = self.x_once if self.sicak else None
        defl = None
        G = None
        if self.m > 0 and len(self.gecmis) >= 1:
            # B3: son m çözümün gerdiği uzay (QR; neredeyse bağımlı yönler atılır)
            G = np.stack(self.gecmis, axis=1)
            defl = geri_donusum_defl(K, G)
        x, n = pcg(K, b, x0, self.M, self.ref, defl=defl)
        self.son = dict(M=self.M, x0=x0, ref=self.ref, n=n, taze=(self.it_taban is None), G=G)
        if self.m > 0:
            self.gecmis.append(x.copy())
        self.x_once = x
        if self.it_taban is None:
            self.it_taban = max(n, 1)
        elif self.it_carpan is not None and n > self.it_carpan * self.it_taban + 2:
            self.yenile = True
        t2 = pc()
        return x, n, t1 - t0, t2 - t1


# ----------------------------------------------------------------------------- B1
class DogrudanLU:
    """B1: SuperLU. Sıralama (sütun permütasyonu) bir kez hesaplanır ve yeniden kullanılır.

    scipy SuperLU sembolik çarpanlamayı dışarı vermez; yeniden kullanılabilen tek parça dolgu azaltan
    sıralamadır. Desen sabit olduğu için permütasyonlu matrisin verisi bir indeks haritasıyla alınır.
    """

    def __init__(self, permc='MMD_AT_PLUS_A', simetrik=True, sirala_bir_kez=True):
        self.permc, self.simetrik, self.bir_kez = permc, simetrik, sirala_bir_kez
        self.perm = None
        self.harita = None
        self.son = {}

    def _ayar(self):
        if self.simetrik:
            return dict(diag_pivot_thresh=0.0, options=dict(SymmetricMode=True))
        return {}

    def yeni_adim(self, ubar_once, ubar):
        pass

    def coz(self, K, b, d=None, ctx=None):
        t0 = pc()
        if not self.bir_kez:
            lu = spla.splu(sp.csc_matrix((K.data, K.indices, K.indptr), shape=K.shape),
                           permc_spec=self.permc, **self._ayar())
            x = lu.solve(b)
            return x, 0, 0.0, pc() - t0
        if self.perm is None:
            lu0 = spla.splu(sp.csc_matrix((K.data, K.indices, K.indptr), shape=K.shape),
                            permc_spec=self.permc, **self._ayar())
            self.perm = np.asarray(lu0.perm_c)
            n = K.shape[0]
            etiket = sp.csr_matrix((np.arange(1, K.nnz + 1, dtype=np.float64), K.indices, K.indptr),
                                   shape=K.shape)
            # SuperLU: A[:, perm_c] sütun sırası; simetrik permütasyon P A Pᵀ
            sira = np.argsort(self.perm)
            Kp = etiket[sira][:, sira].tocsc()
            Kp.sort_indices()
            self.harita = Kp.data.astype(np.int64) - 1
            self.ind, self.ptr, self.sira = Kp.indices.copy(), Kp.indptr.copy(), sira
        Kp = sp.csc_matrix((K.data[self.harita], self.ind, self.ptr), shape=K.shape)
        lu = spla.splu(Kp, permc_spec='NATURAL', **self._ayar())
        x = np.empty_like(b)
        x[self.sira] = lu.solve(b[self.sira])
        return x, 0, 0.0, pc() - t0


class LuOnKosulluPcg:
    """Ek (ön kayıtta yok; yalnız bilgi): bayat LU'yu ön koşullayıcı olarak kullanan PCG."""

    def __init__(self, it_esik=12, tol=S.TOL_DOGRUSAL):
        self.it_esik, self.tol = it_esik, tol
        self.lu = None
        self.x_once = None
        self.olcek = 1.0
        self.yenile = True
        self.ref = None
        self.n_kur = 0
        self.b1 = DogrudanLU()

    def yeni_adim(self, ubar_once, ubar):
        self.olcek = ubar / ubar_once if ubar_once > 0 else 1.0
        self.ref = None

    def coz(self, K, b, d=None, ctx=None):
        t0 = pc()
        if self.yenile or self.lu is None:
            self.lu = spla.splu(sp.csc_matrix((K.data, K.indices, K.indptr), shape=K.shape),
                                permc_spec='MMD_AT_PLUS_A', diag_pivot_thresh=0.0,
                                options=dict(SymmetricMode=True))
            self.yenile = False
            self.n_kur += 1
            self.ref = None
            x = self.lu.solve(b)
            self.x_once = x
            self.olcek = 1.0
            return x, 0, pc() - t0, 0.0
        t1 = pc()
        if self.ref is None:
            self.ref = ref_norm(b, self.lu.solve, self.tol)
        x0 = self.x_once * self.olcek
        x, n = pcg(K, b, x0, self.lu.solve, self.ref, maxiter=4 * self.it_esik)
        if n > self.it_esik:
            self.yenile = True
        self.x_once = x
        self.olcek = 1.0
        return x, n, t1 - t0, pc() - t1


# ----------------------------------------------------------------------------- d-adımı
class DCozLU:
    def coz(self, A, b, x0):
        t0 = pc()
        x = spla.splu(sp.csc_matrix((A.data, A.indices, A.indptr), shape=A.shape),
                      permc_spec='MMD_AT_PLUS_A', diag_pivot_thresh=0.0,
                      options=dict(SymmetricMode=True)).solve(b)
        return x, 0, pc() - t0


class DCozPcg:
    """d-adımı: Jacobi ya da (yeniden kullanılan) AMG ön koşullu PCG, sıcak başlangıç."""

    def __init__(self, tur='jacobi', yenile_her=50, tol=S.TOL_DOGRUSAL):
        self.tur, self.yenile_her, self.tol = tur, yenile_her, tol
        self.M = None
        self.say = 0

    def coz(self, A, b, x0):
        t0 = pc()
        if self.tur == 'jacobi':
            kinv = 1.0 / A.diagonal()
            M = lambda r: kinv * r
        else:
            if self.M is None or self.say % self.yenile_her == 0:
                import pyamg
                self.M = v_dongu(pyamg.smoothed_aggregation_solver(A, max_coarse=50))
            M = self.M
            self.say += 1
        x, n = pcg(A, b, x0, M, ref_norm(b, M, self.tol))
        return x, n, pc() - t0
