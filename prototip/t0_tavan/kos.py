"""T0 tavan testi — koşu betiği. Her çağrının duvar saati butce.csv'ye yazılır (ön kayıt §8).

Kullanım: cd prototip/t0_tavan && nice -n 10 ~/SPINE-calisma/env/bin/python kos.py <komut> [seçenekler]
Tek iş parçacığı: bütün yöntemler aynı koşulda (SuperLU ve pyamg zaten seri).
"""
import os
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

import sabitler as S
import fazalani as fa
import cozuculer as cz
import kehanet as kh

VERI = Path.home() / "SPINE-calisma" / "veri" / "t0"
VERI.mkdir(parents=True, exist_ok=True)
pc = time.perf_counter


# ----------------------------------------------------------------------------- yardımcılar
def mesh_yukle(ad, k_res=S.K_RES_ANA):
    z = np.load(VERI / f"mesh_{ad}.npz")
    sabit, e = fa.sent_sinir(z['p'])
    return fa.Model(z['p'], z['t'], sabit, e, k_res=k_res)


def program(args):
    return fa.yuk_programi(args.u_kaba, args.du_kaba, args.u_ince, args.du_ince, args.n_son, args.du_son)


AMG_SECENEK = {
    'sym0': dict(strength=('symmetric', {'theta': 0.0})),
    'sym02': dict(strength=('symmetric', {'theta': 0.02})),
    'sym08': dict(strength=('symmetric', {'theta': 0.08})),
    'sym25': dict(strength=('symmetric', {'theta': 0.25})),
    'evo2': dict(strength=('evolution', {'epsilon': 2.0})),
    'evo4': dict(strength=('evolution', {'epsilon': 4.0})),
    'yok': dict(strength=None),
}
DUZGUN = {
    'gs': ('gauss_seidel', {'sweep': 'symmetric', 'iterations': 1}),
    'bgs': ('block_gauss_seidel', {'sweep': 'symmetric', 'iterations': 1}),
    'jac': ('jacobi', {'omega': 2.0 / 3.0, 'iterations': 2}),
}


def amg_ayar(strength='sym0', duzgun='gs', yumusat='jacobi', iyilestir=0, rbm=True, max_coarse=50):
    a = dict(AMG_SECENEK[strength])
    a['presmoother'] = a['postsmoother'] = DUZGUN[duzgun]
    a['smooth'] = {'jacobi': ('jacobi', {'omega': 4.0 / 3.0}), 'energy': ('energy', {'krylov': 'cg', 'maxiter': 4}),
                   'yok': None}[yumusat]
    if iyilestir:
        a['improve_candidates'] = [('block_gauss_seidel', {'sweep': 'symmetric', 'iterations': iyilestir}), None]
    a['rbm'] = rbm
    a['max_coarse'] = max_coarse
    return a


def u_cozucu(model, args):
    if args.yontem == 'b1':
        return cz.DogrudanLU(permc=args.permc, sirala_bir_kez=not args.b1_sirasiz)
    if args.yontem == 'b1p':
        return cz.LuOnKosulluPcg(it_esik=args.lu_it)
    amg = amg_ayar(args.strength, args.duzgun, args.yumusat, args.iyilestir, not args.rbm_yok)
    tau = None if args.tau < 0 else args.tau
    m = args.m if args.yontem == 'b3' else 0
    return cz.AmgPcg(model.rijit_modlar(), tau=tau, it_carpan=(args.it_carpan or None),
                     sicak=not args.soguk, geri_donusum=m, amg=amg)


def d_cozucu(args):
    return cz.DCozLU() if args.dcoz == 'lu' else cz.DCozPcg(args.dcoz)


def sonuc_yaz(etiket, r, ek=None):
    np.savez_compressed(VERI / f"kosu_{etiket}.npz", ubar=r.ubar, kuvvet=r.kuvvet, dis_iter=r.dis_iter,
                        d_son=r.d_son, **{"g_" + k: v for k, v in r.gunluk.items()})
    oz = dict(etiket=etiket, toplam=r.toplam, sure=r.sure, gecerli=bool(r.gecerli),
              tepe_yuk=float(r.kuvvet.max()), tepe_u=float(r.ubar[int(r.kuvvet.argmax())]),
              son_yuk=float(r.kuvvet[-1]), dis_iter_toplam=int(r.dis_iter.sum()),
              dis_iter_maks=int(r.dis_iter.max()), n_adim=int(len(r.ubar)),
              pcg_toplam=int(r.gunluk['n_u'].sum()), d_maks=float(r.d_son.max()))
    oz.update(ek or {})
    (VERI / f"kosu_{etiket}.json").write_text(json.dumps(oz, indent=1, default=float))
    return oz


def ozet_bas(oz):
    s = oz['sure']
    T = oz['toplam']
    print(f"[{oz['etiket']}] toplam {T:.2f} s | montaj_u {s['montaj_u']:.2f} kurulum_u {s['kurulum_u']:.2f} "
          f"cozum_u {s['cozum_u']:.2f} psi {s['psi']:.2f} montaj_d {s['montaj_d']:.2f} cozum_d {s['cozum_d']:.2f} "
          f"diger {s['diger']:.2f} | f_u {s['cozum_u'] / T:.3f} (kurulum dahil {(s['cozum_u'] + s['kurulum_u']) / T:.3f})")
    print(f"   dis iter {oz['dis_iter_toplam']} (maks {oz['dis_iter_maks']}), adim {oz['n_adim']}, pcg {oz['pcg_toplam']}, "
          f"tepe {oz['tepe_yuk']:.3f} N @ {oz['tepe_u']:.5f} mm, son {oz['son_yuk']:.3f} N, d_maks {oz['d_maks']:.4f}, "
          f"gecerli {oz['gecerli']}")


# ----------------------------------------------------------------------------- komutlar
def k_mesh(args):
    h = S.H_BOLU_ELL * S.ELL
    p, t = fa.sent_mesh(h, args.h_uzak, bant_yari=args.bant, bant_x0=args.bant_x0, gecis=args.gecis)
    np.savez_compressed(VERI / f"mesh_{args.mesh}.npz", p=p, t=t,
                        ayar=np.array([h, args.h_uzak, args.bant, args.bant_x0, args.gecis]))
    m = mesh_yukle(args.mesh)
    x = m.p[m.t]
    kenar = np.linalg.norm(x - np.roll(x, 1, axis=1), axis=2)
    mrk = x.mean(axis=1)
    bant = (np.abs(mrk[:, 1] - S.CENTIK_Y) < 4 * S.ELL) & (mrk[:, 0] > S.CENTIK_UCU_X - 4 * S.ELL)
    kalite = 4 * np.sqrt(3) * m.alan / (kenar ** 2).sum(axis=1)
    ust = np.where(m.desen > 0)[0]
    print(f"mesh {args.mesh}: dugum {m.nn}, eleman {m.ne}, u-DOF {m.ndof} (sabit {len(m.sabit)}), d-DOF {m.nn}")
    print(f"  bant (|y-0.5|<4l, x>0.5-4l) eleman {bant.sum()}: kenar ort {kenar[bant].mean():.5f} maks {kenar[bant].max():.5f} "
          f"(hedef h = {h}); genel kenar maks {kenar.max():.4f}; kalite min {kalite.min():.3f}")
    print(f"  ust kenar dugum {len(ust)}, cift dugum (yarik) kontrol: (0,0.5) sayisi "
          f"{int(np.sum(np.linalg.norm(m.p - [0, S.CENTIK_Y], axis=1) < 1e-9))}")


def k_tam(args):
    m = mesh_yukle(args.mesh, k_res=args.k_res)
    ub = program(args)
    uc, dc = u_cozucu(m, args), d_cozucu(args)
    goz = AnlikKayit(args.etiket) if args.anlik else None
    r = fa.kos_tam(m, ub, uc, dc, maks_sure=args.maks_sure, gozlemci=goz)
    if goz is not None:
        goz.yaz()
    oz = sonuc_yaz(args.etiket, r, dict(args=vars(args), n_kur=getattr(uc, 'n_kur', None), dof=m.ndof))
    ozet_bas(oz)
    if args.adimlar:
        for s in range(len(r.ubar)):
            sec = r.gunluk['adim'] == s
            print(f"   adim {s:3d} u={r.ubar[s]:.5f} F={r.kuvvet[s]:9.3f} dis={r.dis_iter[s]:5d} "
                  f"pcg/coz={r.gunluk['n_u'][sec].mean():5.1f} t_u={r.gunluk['t_coz'][sec].sum() + r.gunluk['t_kur'][sec].sum():.2f}")


ANLIK_ADIM = (3, 7, 25, 40, 45, 46, 50, 60)          # it == 1 iken
ANLIK_IT = (20, 50, 100, 150, 200, 250)              # yalnız kırılma adımı bu kadar uzun sürer


class AnlikKayit:
    """Çevrimdışı AMG ayarı için anlık durumlar: (d, ū, çözüm, sıcak başlangıç)."""

    def __init__(self, etiket):
        self.etiket, self.kayit = etiket, []
        self.u_once, self.ubar_once = None, None

    def __call__(self, ctx):
        if (ctx['it'] == 1 and ctx['adim'] in ANLIK_ADIM) or ctx['it'] in ANLIK_IT:
            x0 = self.u_once * (ctx['ubar'] / self.ubar_once)
            self.kayit.append(dict(adim=ctx['adim'], it=ctx['it'], kure=ctx['kure'], ubar=ctx['ubar'],
                                   d=ctx['d'].copy(), u=ctx['u'].copy(), x0=x0))
        self.u_once, self.ubar_once = ctx['u'], ctx['ubar']

    def yaz(self):
        np.savez_compressed(VERI / f"anlik_{self.etiket}.npz",
                            **{f"{k}_{i}": v for i, r in enumerate(self.kayit) for k, v in r.items()},
                            n=len(self.kayit))


def anlik_oku(etiket):
    z = np.load(VERI / f"anlik_{etiket}.npz")
    return [{k: z[f"{k}_{i}"] for k in ('adim', 'it', 'kure', 'ubar', 'd', 'u', 'x0')} for i in range(int(z['n']))]


def k_ayar_amg(args):
    """Çevrimdışı: anlık durumlarda taze hiyerarşi kurulumu + sıcak/soğuk PCG. Her ölçüm 2 kez, en küçüğü."""
    m = mesh_yukle(args.mesh, k_res=args.k_res)
    an = anlik_oku(args.anlik_etiket)
    Bm = m.rijit_modlar()
    adaylar = []
    for st in args.strengthler.split(','):
        adaylar.append((st, 'gs', 'jacobi', 0, True))
    for ek in args.ekler.split(';'):
        if ek:
            st, dz, ym, iy, rb = ek.split(',')
            adaylar.append((st, dz, ym, int(iy), rb == '1'))
    satirlar = []
    print(f"{'ayar':34s} {'kur[ms]':>8s} {'sicak it':>9s} {'sicak[ms]':>10s} {'soguk it':>9s} {'karm.':>6s}  (toplam, {len(an)} anlik durum)")
    for (st, dz, ym, iy, rb) in adaylar:
        amg = amg_ayar(st, dz, ym, iy, rb)
        T_kur = T_s = 0.0
        N_s = N_c = 0
        karm = []
        ayrinti = []
        en_hata = 0.0
        for a in an:
            g = m.g(a['d'])
            K, b = m.K(g), m.b(g, float(a['ubar']))
            t_kur = np.inf
            for _ in range(2):
                t0 = pc(); ml = cz.amg_kur(K, Bm, **amg); t_kur = min(t_kur, pc() - t0)
            M = cz.v_dongu(ml)
            ref = cz.ref_norm(b, M)
            t_s = np.inf
            for _ in range(2):
                t0 = pc(); x, n_s = cz.pcg(K, b, a['x0'], M, ref); t_s = min(t_s, pc() - t0)
            _, n_c = cz.pcg(K, b, None, M, ref)
            hata = np.linalg.norm(x - a['u']) / np.linalg.norm(a['u'])
            en_hata = max(en_hata, hata)
            T_kur += t_kur; T_s += t_s; N_s += n_s; N_c += n_c
            karm.append(ml.operator_complexity())
            ayrinti.append((int(a['adim']), int(a['it']), n_s, n_c, t_s, t_kur))
        ad = f"{st}/{dz}/{ym}/iy{iy}/rbm{int(rb)}"
        print(f"{ad:34s} {1e3 * T_kur:8.1f} {N_s:9d} {1e3 * T_s:10.1f} {N_c:9d} {np.mean(karm):6.2f}  en buyuk goreli cozum farki {en_hata:.1e}")
        satirlar.append(dict(ayar=ad, t_kur=T_kur, n_sicak=N_s, t_sicak=T_s, n_soguk=N_c, karmasiklik=float(np.mean(karm)), en_hata=en_hata,
                             ayrinti=ayrinti))
    (VERI / f"ayar_amg_{args.etiket}.json").write_text(json.dumps(satirlar, indent=1, default=float))


class Golge:
    """Birincil çözücünün yanında, aynı (K, b) dizisini kendi durumuyla çözen gölge çözücüler (ayar için)."""

    def __init__(self, cozuculer, sinir=60.0):
        self.c = cozuculer                  # ad -> çözücü
        self.sinir = sinir                  # gölge başına süre tavanı [s]; aşan gölge kesilir (bütçe koruması)
        self.kesildi = {}
        self.t_kur = {k: 0.0 for k in cozuculer}
        self.t_coz = {k: 0.0 for k in cozuculer}
        self.n = {k: 0 for k in cozuculer}
        self.ubar_once = 0.0
        self.adim = -1
        self.hata = {k: 0.0 for k in cozuculer}

    def __call__(self, ctx):
        if ctx['adim'] != self.adim:
            for c in self.c.values():
                c.yeni_adim(self.ubar_once, ctx['ubar'])
            self.adim, self.ubar_once = ctx['adim'], ctx['ubar']
        nu = np.linalg.norm(ctx['u'])
        for k, c in self.c.items():
            if k in self.kesildi:
                continue
            if self.t_kur[k] + self.t_coz[k] > self.sinir:
                self.kesildi[k] = ctx['kure']
                continue
            x, n, tk, tc = c.coz(ctx['K'], ctx['b'], ctx['d'], ctx)
            self.t_kur[k] += tk; self.t_coz[k] += tc; self.n[k] += n
            self.hata[k] = max(self.hata[k], float(np.linalg.norm(x - ctx['u']) / nu))


def k_golge(args):
    """Yeniden kullanım / B3 ayarı: adaylar 'ad=strength,duzgun,yumusat,iyilestir,tau,it_carpan,m' ; ile ayrılır."""
    m = mesh_yukle(args.mesh, k_res=args.k_res)
    Bm = m.rijit_modlar()
    coz = {}
    for ek in args.ekler.split(';'):
        ad, tarif = ek.split('=')
        if tarif.startswith('b1p'):
            coz[ad] = cz.LuOnKosulluPcg(it_esik=int(tarif.split(',')[1]))
            continue
        st, dz, ym, iy, tau, itc, mm = tarif.split(',')
        coz[ad] = cz.AmgPcg(Bm, tau=(None if float(tau) < 0 else float(tau)), it_carpan=(float(itc) or None),
                            geri_donusum=int(mm), amg=amg_ayar(st, dz, ym, int(iy)))
    goz = Golge(coz, sinir=args.golge_sinir)
    r = fa.kos_tam(m, program(args), u_cozucu(m, args), d_cozucu(args), maks_sure=args.maks_sure, gozlemci=goz)
    oz = sonuc_yaz(args.etiket, r, dict(args=vars(args), dof=m.ndof))
    ozet_bas(oz)
    cik = {}
    print(f"{'golge':28s} {'kur[s]':>8s} {'coz[s]':>8s} {'top[s]':>8s} {'pcg':>8s} {'n_kur':>6s} {'hata':>9s}")
    for k, c in coz.items():
        print(f"{k:28s} {goz.t_kur[k]:8.2f} {goz.t_coz[k]:8.2f} {goz.t_kur[k] + goz.t_coz[k]:8.2f} {goz.n[k]:8d} "
              f"{getattr(c, 'n_kur', 0):6d} {goz.hata[k]:9.1e}" + (f"  KESILDI (kure {goz.kesildi[k]})" if k in goz.kesildi else ""))
        cik[k] = dict(t_kur=goz.t_kur[k], t_coz=goz.t_coz[k], pcg=goz.n[k], n_kur=getattr(c, 'n_kur', 0), hata=goz.hata[k],
                      kesildi=goz.kesildi.get(k))
    (VERI / f"golge_{args.etiket}.json").write_text(json.dumps(cik, indent=1, default=float))


def k_kehanet(args):
    """B2 koşusu + kehanet kancası (ön kayıt §5 yedek yolu: temsilci kademeli iterasyonlar)."""
    m = mesh_yukle(args.mesh, k_res=args.k_res)
    uc = u_cozucu(m, args)
    adim_sec = set(int(v) for v in args.keh_adim.split(',') if v)
    adim_it = set(int(v) for v in args.keh_adim_it.split(',') if v)

    def sec(ctx):
        it = ctx['it']
        return (ctx['adim'] in adim_sec and it in adim_it) or (it >= args.keh_it0 and (it - args.keh_it0) % args.keh_adimla == 0)

    goz = kh.KehanetGozlemci(sec, tekrar=args.tekrar)
    r = fa.kos_tam(m, program(args), uc, d_cozucu(args), maks_sure=args.maks_sure, gozlemci=goz)
    oz = sonuc_yaz(args.etiket, r, dict(args=vars(args), n_kur=uc.n_kur, dof=m.ndof, gozlemci_sure=r.sure['gozlemci'],
                                        n_anlik=len(goz.anlik)))
    ozet_bas(oz)
    import csv
    for ad, sat in (('olcum', goz.satirlar), ('anlik', goz.anlik)):
        with open(VERI / f"kehanet_{args.etiket}_{ad}.csv", 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(sat[0].keys()))
            w.writeheader()
            w.writerows(sat)
    np.savez_compressed(VERI / f"kehanet_{args.etiket}_spektrum.npz",
                        **{f"{k}_{i}": np.asarray(v) for i, sp_ in enumerate(goz.spektrum) for k, v in sp_.items()
                           if v is not None}, n=len(goz.spektrum))
    print(f"   kehanet: {len(goz.anlik)} anlik durum, gozlemci suresi {r.sure['gozlemci']:.1f} s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('komut')
    ap.add_argument('--mesh', default='ana')
    ap.add_argument('--etiket', default='deneme')
    ap.add_argument('--h_uzak', type=float, default=0.03)
    ap.add_argument('--bant', type=float, default=0.05)
    ap.add_argument('--bant_x0', type=float, default=0.42)
    ap.add_argument('--gecis', type=float, default=0.25)
    ap.add_argument('--k_res', type=float, default=S.K_RES_ANA)
    # yük programı
    ap.add_argument('--u_kaba', type=float, default=4.0e-3)
    ap.add_argument('--du_kaba', type=float, default=5.0e-4)
    ap.add_argument('--u_ince', type=float, default=6.5e-3)
    ap.add_argument('--du_ince', type=float, default=5.0e-5)
    ap.add_argument('--n_son', type=int, default=5)
    ap.add_argument('--du_son', type=float, default=2.5e-4)
    ap.add_argument('--maks_sure', type=float, default=840.0)
    # çözücüler
    ap.add_argument('--yontem', default='b1')
    ap.add_argument('--dcoz', default='lu')
    ap.add_argument('--permc', default='MMD_AT_PLUS_A')
    ap.add_argument('--b1_sirasiz', action='store_true')
    ap.add_argument('--lu_it', type=int, default=12)
    ap.add_argument('--strength', default='sym0')
    ap.add_argument('--duzgun', default='gs')
    ap.add_argument('--yumusat', default='jacobi')
    ap.add_argument('--iyilestir', type=int, default=0)
    ap.add_argument('--rbm_yok', action='store_true')
    ap.add_argument('--tau', type=float, default=0.2)
    ap.add_argument('--it_carpan', type=float, default=0.0)
    ap.add_argument('--soguk', action='store_true')
    ap.add_argument('--m', type=int, default=4)
    ap.add_argument('--adimlar', action='store_true')
    ap.add_argument('--anlik', action='store_true')
    ap.add_argument('--anlik_etiket', default='')
    ap.add_argument('--strengthler', default='sym0,sym02,sym08,sym25,evo2,evo4,yok')
    ap.add_argument('--ekler', default='')
    ap.add_argument('--golge_sinir', type=float, default=60.0)
    ap.add_argument('--keh_adim', default='')
    ap.add_argument('--keh_adim_it', default='0,1')
    ap.add_argument('--keh_it0', type=int, default=10)
    ap.add_argument('--keh_adimla', type=int, default=12)
    ap.add_argument('--tekrar', type=int, default=3)
    args = ap.parse_args()
    np.random.seed(S.KEHANET_TOHUM % 2**32)   # pyamg spektral yarıçap kestirimi global RNG kullanır
    t0 = time.time()
    komutlar = {k[2:]: v for k, v in globals().items() if k.startswith('k_')}
    komutlar[args.komut](args)
    sure = time.time() - t0
    with open(VERI / "butce.csv", "a") as f:
        f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S')},{args.komut},{args.etiket},{args.mesh},{sure:.1f}\n")
    print(f"[butce] {args.komut} {args.etiket}: {sure:.1f} s duvar saati")


if __name__ == '__main__':
    main()
