"""T0 tavan testi — kehanet ailesi (ön kayıt §5): öğrenilmiş Z'nin üst sınırı.

Z_k = u-adımı operatörünün en küçük k özdeğerine ait özvektörleri. İki kaynak ölçülür:
  'onk' : AMG ön koşullu operatör M⁻¹K (B2'nin o anda kullandığı M ile),
  'ham' : ham K.
Çözümü içeren Z (Z = [u*]) kullanılmaz: Z yalnız K ve M'den üretilir, b ve u hiç kullanılmaz.

M⁻¹K z = λ z  ⇔  M⁻¹ y = λ K⁻¹ y  (y = K z). İkinci biçim simetrik genel özdeğer problemidir;
ARPACK'in düzenli kipiyle (OP = K M⁻¹, iç çarpım K⁻¹) çözülür. Üretim maliyeti hiçbir sayıya girmez.
"""
from __future__ import annotations

import time

import numpy as np
import scipy.sparse as sp
import scipy.sparse.csgraph as csg
import scipy.sparse.linalg as spla

import sabitler as S
from cozuculer import Deflasyon, pcg, geri_donusum_defl

pc = time.perf_counter


def lu_kur(K):
    return spla.splu(sp.csc_matrix((K.data, K.indices, K.indptr), shape=K.shape),
                     permc_spec='MMD_AT_PLUS_A', diag_pivot_thresh=0.0,
                     options=dict(SymmetricMode=True))


def oz_onkosullu(K, M, lu, k, tol=1e-7, tohum=0, ncv=None, maxiter=None):
    """M⁻¹K'nın en küçük k özçifti. Dönüş: (λ artan, Z sütunları)."""
    n = K.shape[0]
    Aop = spla.LinearOperator((n, n), matvec=M, dtype=float)
    Bop = spla.LinearOperator((n, n), matvec=lu.solve, dtype=float)
    Binv = spla.LinearOperator((n, n), matvec=lambda x: K @ x, dtype=float)
    v0 = np.random.default_rng(tohum).standard_normal(n)
    ncv = ncv or min(n - 1, max(3 * k, 96))
    try:
        lam, Y = spla.eigsh(Aop, k=k, M=Bop, Minv=Binv, which='SA', tol=tol, v0=v0, ncv=ncv,
                            maxiter=maxiter)
        yakinsadi = True
    except spla.ArpackNoConvergence as e:      # yakınsayanlarla yetinilmez: koşu bunu raporlar
        lam, Y = e.eigenvalues, e.eigenvectors
        yakinsadi = False
    sira = np.argsort(lam)
    lam, Y = lam[sira], Y[:, sira]
    Z = np.column_stack([lu.solve(Y[:, j]) for j in range(Y.shape[1])])
    return lam, Z, yakinsadi


def oz_ham(K, lu, k, tohum=0):
    """Ham K'nın en küçük k özçifti (kaydır-ters çevir, sigma = 0)."""
    n = K.shape[0]
    OPinv = spla.LinearOperator((n, n), matvec=lu.solve, dtype=float)
    v0 = np.random.default_rng(tohum).standard_normal(n)
    lam, Z = spla.eigsh(K, k=k, sigma=0.0, which='LM', OPinv=OPinv, v0=v0)
    sira = np.argsort(lam)
    return lam[sira], Z[:, sira]


def boz(Z, sin_teta, rng, serbest):
    """Z̃: her sütun kesin alt uzaya tam θ açısı yapar (Öklid iç çarpımı), sin θ = sin_teta.

    R rastgele (Gauss), sabit serbestlik derecelerinde sıfır, span(Z)'ye dik ve birim sütunlu.
    Ortogonalleştirme (orth) Deflasyon kurulumunda yapılır ki süresi gerçekçi maliyete girsin.
    """
    Q, _ = np.linalg.qr(Z)
    if sin_teta == 0.0:
        return Q
    R = rng.standard_normal(Q.shape)
    R[~serbest] = 0.0
    R -= Q @ (Q.T @ R)
    R /= np.linalg.norm(R, axis=0)
    return np.sqrt(1.0 - sin_teta ** 2) * Q + sin_teta * R


def asal_aci_sin(Q1, Q2):
    """İki alt uzay arasındaki asal açıların sinüsleri (Q'lar ortonormal)."""
    s = np.linalg.svd(Q1.T @ Q2, compute_uv=False)
    return np.sqrt(np.clip(1.0 - s ** 2, 0.0, None))


def bilesen_say(model, d, esik=S.HASAR_ESIGI_BILESEN):
    """d > eşik düğümleri çıkarıldığında kalan mesh grafiğinin bağlı bileşen sayısı ve etiketleri."""
    t = model.t
    sag = d <= esik
    i = np.concatenate([t[:, 0], t[:, 1], t[:, 2]])
    j = np.concatenate([t[:, 1], t[:, 2], t[:, 0]])
    tut = sag[i] & sag[j]
    G = sp.coo_matrix((np.ones(tut.sum()), (i[tut], j[tut])), shape=(model.nn, model.nn))
    _, et = csg.connected_components(G, directed=False)
    et = np.where(sag, et, -1)
    kimlik = np.unique(et[et >= 0])
    return len(kimlik), et


def alt_cisim_rbm(model, et, en_az_dugum=10):
    """Klasik, öğrenmesiz Z: her bağlı bileşenin 3 rijit cisim modu (Jönsthövel ve ark. çizgisi)."""
    sut = []
    for c in np.unique(et[et >= 0]):
        dug = np.where(et == c)[0]
        if len(dug) < en_az_dugum:
            continue
        xm = model.p[dug].mean(axis=0)
        for mod in range(3):
            v = np.zeros(model.ndof)
            if mod == 0:
                v[2 * dug] = 1.0
            elif mod == 1:
                v[2 * dug + 1] = 1.0
            else:
                v[2 * dug] = -(model.p[dug, 1] - xm[1])
                v[2 * dug + 1] = model.p[dug, 0] - xm[0]
            v[model.sabit] = 0.0
            if np.linalg.norm(v) > 0:
                sut.append(v)
    return np.column_stack(sut) if sut else np.zeros((model.ndof, 0))


def _zamanla(f, tekrar):
    en = np.inf
    for _ in range(tekrar):
        t0 = pc()
        cik = f()
        en = min(en, pc() - t0)
    return en, cik


class KehanetGozlemci:
    """B2 koşusunun içinde, seçilen kademeli iterasyonlarda kehaneti ölçer (koşunun durumunu değiştirmez).

    Her anlık durumda B2'nin o iterasyonda kullandığı M, x0 ve eşik (ref) aynen kullanılır.
    Süreler: her ölçüm `tekrar` kez, en küçüğü alınır (taban için de aynı istatistik).
    """

    def __init__(self, sec, tekrar=3, k_liste=S.KEHANET_K, aci_liste=S.KEHANET_ACI,
                 ham=True, jacobi=True, rbm=True):
        self.sec, self.tekrar = sec, tekrar
        self.k_liste, self.aci_liste = tuple(k_liste), tuple(aci_liste)
        self.ham, self.jacobi, self.rbm = ham, jacobi, rbm
        self.satirlar = []       # ölçüm satırları (dict)
        self.anlik = []          # anlık durum özeti (dict)
        self.spektrum = []

    def __call__(self, ctx):
        if not self.sec(ctx):
            return
        K, b, model, d = ctx['K'], ctx['b'], ctx['model'], ctx['d']
        son = ctx['ucoz'].son
        M, x0, ref = son['M'], son['x0'], son['ref']
        kmax = max(self.k_liste)
        kimlik = dict(kure=ctx['kure'], adim=ctx['adim'], it=ctx['it'], ubar=ctx['ubar'])

        t_b2, (_, n_b2) = _zamanla(lambda: pcg(K, b, x0, M, ref), self.tekrar)
        G = son.get('G')
        if G is not None:          # koşunun kendi yöntemi (B3): aynı anlık durumda, aynı istatistikle
            t_baz, (_, n_baz) = _zamanla(lambda: pcg(K, b, x0, M, ref, defl=geri_donusum_defl(K, G)), self.tekrar)
        else:
            t_baz, n_baz = t_b2, n_b2
        t0 = pc()
        lu = lu_kur(K)
        xd = lu.solve(b)
        t_lu = pc() - t0
        t0 = pc()
        lam_p, Zp, yak = oz_onkosullu(K, M, lu, kmax, tohum=S.KEHANET_TOHUM)
        t_uret_onk = pc() - t0
        kaynaklar = {'onk': Zp}
        lam_h = None
        if self.ham:
            t0 = pc()
            lam_h, Zh = oz_ham(K, lu, kmax, tohum=S.KEHANET_TOHUM)
            t_uret_ham = pc() - t0
            kaynaklar['ham'] = Zh
        nb, et = bilesen_say(model, d)
        self.anlik.append(dict(kimlik, n_b2=n_b2, t_b2=t_b2, n_baz=n_baz, t_baz=t_baz, t_lu=t_lu, t_uret_onk=t_uret_onk,
                               t_uret_ham=t_uret_ham if self.ham else np.nan, onk_yakinsadi=yak,
                               d_maks=float(d.max()), bilesen=nb, taze=bool(son['taze'])))
        self.spektrum.append(dict(kimlik, lam_onk=lam_p, lam_ham=lam_h, bilesen=nb))

        for kaynak, Zt in kaynaklar.items():
            for k in self.k_liste:
                for aci in self.aci_liste:
                    rng = np.random.default_rng([S.KEHANET_TOHUM, ctx['kure'], k, int(round(aci * 100))])
                    Zb = boz(Zt[:, :k], aci, rng, model.serbest)

                    def coz():
                        df = Deflasyon(K, Zb, ortogonallestir=True)
                        x, n = pcg(K, b, x0, M, ref, defl=df)
                        return x, n, df.t_kur
                    t_g, (x, n, t_kur) = _zamanla(coz, self.tekrar)
                    hata = float(np.linalg.norm(x - xd) / max(np.linalg.norm(xd), 1e-300))
                    t_ideal = t_b2 * (n + 1.0) / (n_b2 + 1.0)        # [hesap]
                    self.satirlar.append(dict(kimlik, kaynak=kaynak, k=k, aci=aci, n=n, n_b2=n_b2,
                                              t_gercekci=t_g, t_ideal=t_ideal, t_kur=t_kur,
                                              t_b2=t_b2, hata=hata))
                    if G is not None and kaynak == 'onk':
                        # ek (ön kayıtta yok, aileye lehte): kehanet Z + B3'ün geri dönüşüm vektörleri
                        t_g2, (x, n2) = _zamanla(
                            lambda: pcg(K, b, x0, M, ref, defl=geri_donusum_defl(K, G, ek=Zb)), self.tekrar)
                        self.satirlar.append(dict(kimlik, kaynak='onk+gd', k=k, aci=aci, n=n2, n_b2=n_b2,
                                                  t_gercekci=t_g2, t_ideal=t_b2 * (n2 + 1.0) / (n_b2 + 1.0),
                                                  t_kur=np.nan, t_b2=t_b2,
                                                  hata=float(np.linalg.norm(x - xd) / max(np.linalg.norm(xd), 1e-300))))
        if self.rbm:
            # bilgi: klasik alt cisim rijit modları (öğrenmesiz) ile aynı deflasyon
            Zr = alt_cisim_rbm(model, et)
            if Zr.shape[1] > 0:
                def coz_r():
                    Q, R = np.linalg.qr(Zr)
                    cap = np.abs(np.diag(R))
                    df = Deflasyon(K, Q[:, cap > 1e-10 * cap.max()], ortogonallestir=False)
                    return pcg(K, b, x0, M, ref, defl=df)
                t_g, (x, n) = _zamanla(coz_r, self.tekrar)
                self.satirlar.append(dict(kimlik, kaynak='rbm', k=Zr.shape[1], aci=0.0, n=n, n_b2=n_b2,
                                          t_gercekci=t_g, t_ideal=t_b2 * (n + 1.0) / (n_b2 + 1.0),
                                          t_kur=np.nan, t_b2=t_b2,
                                          hata=float(np.linalg.norm(x - xd) / np.linalg.norm(xd))))
                # küçük özvektörler alt cisim RBM uzayında mı?
                Qr, _ = np.linalg.qr(Zr)
                for ad, Zt, lam in (('onk', Zp, lam_p),) + ((('ham', kaynaklar['ham'], lam_h),) if self.ham else ()):
                    Qz, _ = np.linalg.qr(Zt[:, :min(8, Zt.shape[1])])
                    kalan = np.linalg.norm(Qz - Qr @ (Qr.T @ Qz), axis=0)   # sütun başına sin(açı)
                    self.spektrum[-1]['rbm_sin_' + ad] = kalan
        if self.jacobi and self.ham and len(self.anlik) % 5 == 1:
            kinv = 1.0 / K.diagonal()
            Mj = lambda r: kinv * r
            refj = S.TOL_DOGRUSAL * float(np.sqrt(b @ Mj(b)))
            df = Deflasyon(K, kaynaklar['ham'], ortogonallestir=True)
            t0 = pc()
            x, n = pcg(K, b, x0, Mj, refj, maxiter=3000, defl=df)
            self.satirlar.append(dict(kimlik, kaynak='ham+jacobi', k=kmax, aci=0.0, n=n, n_b2=n_b2,
                                      t_gercekci=pc() - t0 + df.t_kur, t_ideal=np.nan, t_kur=df.t_kur,
                                      t_b2=t_b2, hata=float(np.linalg.norm(x - xd) / np.linalg.norm(xd))))
