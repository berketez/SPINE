"""T0 tavan testi — ham çıktılardan kapı sayıları (G1, G2, G3). Yalnız okur; ölçüm yapmaz.

Kullanım: ~/SPINE-calisma/env/bin/python analiz.py --baz ana_b3m4_1,ana_b3m4_2 --b2 ana_b2_1,ana_b2_2 \
              --b1 ana_b1_1 --keh ana_keh [--ek ...]

Uçtan uca kehanet süresi [hesap] (ön kayıt §5 yedek yolu):
    T_v = T_B* − T_B*,u + Σ_katman T_B*,u,katman · R_katman(v),   R = Σ t_v(anlık) / Σ t_B*(anlık)
Katmanlar: A0 (kırılma adımından önce, adımın ilk iterasyonu), A1 (önce, sonraki iterasyonlar),
B (kırılma adımı), C (sonrası). t_v ve t_B* aynı anlık durumda, art arda, aynı M/x0/eşik ile ölçülür.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

import sabitler as S

VERI = Path.home() / "SPINE-calisma" / "veri" / "t0"


def kosu(etiket):
    j = json.loads((VERI / f"kosu_{etiket}.json").read_text())
    z = np.load(VERI / f"kosu_{etiket}.npz")
    return j, z


def katman_etiket(adim, it, kirilma):
    return np.where(adim == kirilma, 'B', np.where(adim > kirilma, 'C', np.where(it == 0, 'A0', 'A1')))


def oku_csv(yol):
    with open(yol) as f:
        return list(csv.DictReader(f))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--baz', required=True)
    ap.add_argument('--b2', default='')
    ap.add_argument('--b1', default='')
    ap.add_argument('--diger', default='')
    ap.add_argument('--keh', required=True)
    ap.add_argument('--cikti', default='analiz')
    a = ap.parse_args()
    cik = {}

    # ---------------- koşu tablosu
    print("## Koşular (ham süre; 'norm' = toplam ÷ montaj_u, yük gürültüsü için [hesap])")
    print(f"{'etiket':16s} {'toplam':>8s} {'montaj_u':>8s} {'kur_u':>7s} {'coz_u':>7s} {'psi':>6s} {'mon_d':>6s} {'coz_d':>6s} "
          f"{'diger':>6s} {'f_u':>6s} {'f_u+k':>6s} {'norm':>7s} {'pcg':>6s} {'dis':>5s} {'tepe[N]':>10s} {'u_tepe':>8s}")
    hepsi = {}
    for grup in ('b1', 'b2', 'baz', 'diger'):
        for e in [x for x in getattr(a, grup).split(',') if x]:
            j, z = kosu(e)
            s = j['sure']
            hepsi[e] = (j, z)
            print(f"{e:16s} {j['toplam']:8.2f} {s['montaj_u']:8.2f} {s['kurulum_u']:7.2f} {s['cozum_u']:7.2f} {s['psi']:6.2f} "
                  f"{s['montaj_d']:6.2f} {s['cozum_d']:6.2f} {s['diger']:6.2f} {s['cozum_u'] / j['toplam']:6.3f} "
                  f"{(s['cozum_u'] + s['kurulum_u']) / j['toplam']:6.3f} {j['toplam'] / s['montaj_u']:7.2f} {j['pcg_toplam']:6d} "
                  f"{j['dis_iter_toplam']:5d} {j['tepe_yuk']:10.4f} {j['tepe_u']:8.5f}")
    tepeler = np.array([hepsi[e][0]['tepe_yuk'] for e in hepsi])
    print(f"tepe yükü: en büyük göreli fark {np.ptp(tepeler) / tepeler.mean():.2e} (eşik {S.TOL_TEPE_YUK})")
    ref = hepsi[a.baz.split(',')[0]][1]
    for e, (j, z) in hepsi.items():
        fark = np.max(np.abs(z['kuvvet'] - ref['kuvvet'])) / ref['kuvvet'].max()
        print(f"   {e:16s} eğri farkı (maks |ΔF| / F_tepe) = {fark:.2e}; dış iterasyon farkı {int(np.sum(np.abs(z['dis_iter'] - ref['dis_iter'])))}")
    cik['tepe_fark'] = float(np.ptp(tepeler) / tepeler.mean())

    # ---------------- G1
    bazlar = [hepsi[e] for e in a.baz.split(',')]
    T = np.mean([j['toplam'] for j, _ in bazlar])
    ort = {k: float(np.mean([j['sure'][k] for j, _ in bazlar])) for k in bazlar[0][0]['sure']}
    fu = [j['sure']['cozum_u'] / j['toplam'] for j, _ in bazlar]
    fuk = [(j['sure']['cozum_u'] + j['sure']['kurulum_u']) / j['toplam'] for j, _ in bazlar]
    print(f"\n## G1 (B* = {a.baz}): T = {T:.2f} s; f_u = {np.mean(fu):.3f} (koşular: {', '.join(f'{v:.3f}' for v in fu)}); "
          f"kurulum dahil {np.mean(fuk):.3f}; eşik {S.G1_ESIK_FU} → {'GEÇTİ' if np.mean(fu) >= S.G1_ESIK_FU else 'KALDI'}")
    for k, v in ort.items():
        print(f"   {k:10s} {v:7.2f} s  {100 * v / T:5.1f} %")
    cik['G1'] = dict(T=T, f_u=float(np.mean(fu)), f_u_kurulum=float(np.mean(fuk)), sure=ort)

    # ---------------- katmanlar
    j0, z0 = bazlar[0]
    kirilma = int(np.argmax(z0['dis_iter']))
    Tk = {}
    for j, z in bazlar:
        et = katman_etiket(z['g_adim'], z['g_it'], kirilma)
        for k in ('A0', 'A1', 'B', 'C'):
            Tk.setdefault(k, []).append(float(z['g_t_coz'][et == k].sum()))
    Tk = {k: float(np.mean(v)) for k, v in Tk.items()}
    Tu = sum(Tk.values())
    print(f"\n## Katmanlar (kırılma adımı {kirilma}): B* u-çözüm süresi " + ", ".join(f"{k} {v:.2f} s" for k, v in Tk.items()))

    an = oku_csv(VERI / f"kehanet_{a.keh}_anlik.csv")
    ol = oku_csv(VERI / f"kehanet_{a.keh}_olcum.csv")
    kure = np.array([int(r['kure']) for r in an])
    ak = katman_etiket(np.array([int(r['adim']) for r in an]), np.array([int(r['it']) for r in an]), kirilma)
    kat = dict(zip(kure, ak))
    t_baz = {int(r['kure']): float(r['t_baz']) for r in an}
    t_b2 = {int(r['kure']): float(r['t_b2']) for r in an}
    print("   anlık durum sayısı: " + ", ".join(f"{k} {int(np.sum(ak == k))}" for k in ('A0', 'A1', 'B', 'C')))
    print("   PCG iterasyonu (anlık durum ortalaması): " + ", ".join(
        f"{k}: düz {np.mean([int(r['n_b2']) for r, kk in zip(an, ak) if kk == k]):.1f} / B* {np.mean([int(r['n_baz']) for r, kk in zip(an, ak) if kk == k]):.1f}"
        for k in ('A0', 'A1', 'B', 'C')))
    print(f"   kehanet üretim süresi (hiçbir sayıya girmez): ön koşullu ort {np.mean([float(r['t_uret_onk']) for r in an]):.2f} s, "
          f"ham ort {np.mean([float(r['t_uret_ham']) for r in an]):.2f} s; ARPACK yakınsamayan: "
          f"{sum(r['onk_yakinsadi'] != 'True' for r in an)}")

    def tahmin(t_v, kureler=None):
        """t_v: kure -> süre. Dönüş: uçtan uca tahmini süre."""
        top = T - ort['cozum_u']
        for k in ('A0', 'A1', 'B', 'C'):
            ks = [q for q in (kureler if kureler is not None else t_v) if kat[q] == k]
            R = sum(t_v[q] for q in ks) / sum(t_baz[q] for q in ks)
            top += Tk[k] * R
        return top + (ort['cozum_u'] - Tu)      # günlük toplamı ile sayaç toplamı arasındaki fark (≈ 0)

    T_b2_tah = tahmin(t_b2)
    print(f"   kestirici sınaması: düz PCG (B2 eşdeğeri) tahmini T = {T_b2_tah:.2f} s → B2/B* = {T_b2_tah / T:.3f}")
    if a.b2:
        b2ler = [hepsi[e][0] for e in a.b2.split(',')]
        print(f"      ölçülen B2/B*: ham {np.mean([j['toplam'] for j in b2ler]) / T:.3f}; montaj_u ile normalize "
              f"{np.mean([j['toplam'] / j['sure']['montaj_u'] for j in b2ler]) / np.mean([j['toplam'] / j['sure']['montaj_u'] for j, _ in bazlar]):.3f}")

    # ---------------- G2
    tablo = {}
    for r in ol:
        anahtar = (r['kaynak'], int(r['k']), float(r['aci']))
        tablo.setdefault(anahtar, {'g': {}, 'i': {}, 'n': {}, 'hata': []})
        q = int(r['kure'])
        tablo[anahtar]['g'][q] = float(r['t_gercekci'])
        tablo[anahtar]['i'][q] = float(r['t_ideal']) if r['t_ideal'] not in ('', 'nan') else np.nan
        tablo[anahtar]['n'][q] = int(r['n'])
        tablo[anahtar]['hata'].append(float(r['hata']))
    rng = np.random.default_rng(S.KEHANET_TOHUM)

    def guven(t_v, n_boot=2000):
        ks = {k: [q for q in t_v if kat[q] == k] for k in ('A0', 'A1', 'B', 'C')}
        deger = []
        for _ in range(n_boot):
            sec = np.concatenate([rng.choice(v, size=len(v), replace=True) for v in ks.values()])
            top = T - ort['cozum_u'] + (ort['cozum_u'] - Tu)
            for k in ks:
                qq = [q for q in sec if kat[q] == k]
                top += Tk[k] * sum(t_v[q] for q in qq) / sum(t_baz[q] for q in qq)
            deger.append(T / top)
        return np.percentile(deger, [2.5, 97.5])

    cik['G2'] = {}
    for kaynak in ('onk', 'ham', 'onk+gd'):
        if not any(kk[0] == kaynak for kk in tablo):
            continue
        print(f"\n## G2 tablosu — kaynak '{kaynak}': B* ÷ kehanet (uçtan uca, [hesap]); parantez içinde ortalama PCG iterasyonu")
        print(f"{'k':>4s} | " + " | ".join(f"açı {int(100 * ac):2d}%: ideal  gerçekçi  (n)" for ac in S.KEHANET_ACI))
        for k in S.KEHANET_K:
            hucre = []
            for ac in S.KEHANET_ACI:
                t = tablo[(kaynak, k, ac)]
                gi, gg = T / tahmin(t['i']), T / tahmin(t['g'])
                hucre.append(f"        {gi:6.3f}   {gg:6.3f}  ({np.mean(list(t['n'].values())):4.1f})")
                cik['G2'][f"{kaynak}|{k}|{ac}"] = dict(ideal=gi, gercekci=gg, n_ort=float(np.mean(list(t['n'].values()))),
                                                         hata_maks=float(np.max(t['hata'])))
            print(f"{k:4d} | " + " | ".join(hucre))
    # ön kayıtlı G2: %30, en iyi k, gerçekçi, kaynak = en iyisi (onk / ham)
    en = max(((kk, T / tahmin(tablo[kk]['g'])) for kk in tablo if kk[0] in ('onk', 'ham') and kk[2] == 0.30),
             key=lambda v: v[1])
    ga = guven(tablo[en[0]]['g'])
    print(f"\n## G2 (ön kayıtlı): %30 açı, gerçekçi maliyet, en iyi k → kaynak {en[0][0]}, k = {en[0][1]}: "
          f"{en[1]:.3f}×  (%95 özyükleme aralığı {ga[0]:.3f}–{ga[1]:.3f}); eşik {S.G2_ESIK} → "
          f"{'GEÇTİ' if en[1] >= S.G2_ESIK else 'KALDI'}")
    cik['G2_onkayit'] = dict(kaynak=en[0][0], k=en[0][1], deger=en[1], guven=list(map(float, ga)))
    for ad, filtre in (("%10 açı, gerçekçi", lambda kk: kk[0] in ('onk', 'ham') and kk[2] == 0.10),
                       ("ideal açı, gerçekçi", lambda kk: kk[0] in ('onk', 'ham') and kk[2] == 0.0),
                       ("ek: kehanet + geri dönüşüm, %30, gerçekçi", lambda kk: kk[0] == 'onk+gd' and kk[2] == 0.30),
                       ("ek: kehanet + geri dönüşüm, ideal açı, gerçekçi", lambda kk: kk[0] == 'onk+gd' and kk[2] == 0.0)):
        ad_ = [(kk, T / tahmin(tablo[kk]['g'])) for kk in tablo if filtre(kk)]
        if ad_:
            e2 = max(ad_, key=lambda v: v[1])
            print(f"   bilgi — {ad}: en iyi {e2[0][0]}, k = {e2[0][1]}: {e2[1]:.3f}×")
            cik[f"bilgi_{ad}"] = dict(kaynak=e2[0][0], k=e2[0][1], deger=e2[1])
    for ad, alan in (("ideal maliyet, ideal açı", 'i'), ):
        ad_ = [(kk, T / tahmin(tablo[kk][alan])) for kk in tablo if kk[0] in ('onk', 'ham', 'onk+gd') and kk[2] == 0.0]
        e2 = max(ad_, key=lambda v: v[1])
        print(f"   bilgi — {ad}: en iyi {e2[0][0]}, k = {e2[0][1]}: {e2[1]:.3f}×")
    T_v = tahmin(tablo[en[0]]['g'])
    print(f"   bilgi — kehanet ÷ B2 (yalnız AMG'ye karşı; aynı kestiriciyle): %30/gerçekçi {T_b2_tah / T_v:.3f}×; "
          f"ideal açı/ideal maliyet en iyi {max(T_b2_tah / tahmin(tablo[kk]['i']) for kk in tablo if kk[0] in ('onk', 'ham') and kk[2] == 0.0):.3f}×")
    print(f"   Amdahl sınırı (u-çözümü bedava olsa): {T / (T - ort['cozum_u']):.2f}×")
    for kk in tablo:
        if kk[0] in ('rbm', 'ham+jacobi'):
            t = tablo[kk]
            qs = list(t['g'])
            R = sum(t['g'][q] for q in qs) / sum(t_baz[q] for q in qs)
            print(f"   bilgi — {kk[0]} (k = {kk[1]}): {len(qs)} anlık durumda süre oranı (yöntem ÷ B*) = {R:.2f}, "
                  f"ort. iterasyon {np.mean(list(t['n'].values())):.1f}")
    cik['T_b2_tahmin'] = T_b2_tah
    cik['amdahl'] = T / (T - ort['cozum_u'])

    # ---------------- G3
    kazanc = T - T_v
    print(f"\n## G3: sorgu başına kazanç = T_B* − T_kehanet(%30, gerçekçi) = {kazanc:.2f} s")
    cik['G3'] = {}
    for gs in S.G3_GPU_SAAT:
        N = (gs * 3600.0) / kazanc if kazanc > 0 else float('inf')
        print(f"   eğitim {gs:4.0f} GPU-saat (veri süresi 0 sayılırsa, alt sınır): N* = {N:.3g}")
        cik['G3'][str(gs)] = N
    N10 = cik['G3']['10.0']
    print(f"   eşik: 10 GPU-saatte N* > {S.G3_ESIK_N:.0f} → ölür → {'KALDI' if N10 > S.G3_ESIK_N else 'GEÇTİ'}")

    # ---------------- spektrum
    z = np.load(VERI / f"kehanet_{a.keh}_spektrum.npz", allow_pickle=True)
    print("\n## Spektrum (anlık durum başına): M⁻¹K en küçük 3 ve 32., ham K en küçük 3, bileşen sayısı, "
          "küçük özvektörlerin alt cisim RBM uzayına sin(açı)'sı (ilk 3)")
    for i in range(int(z['n'])):
        lo, lh = z[f'lam_onk_{i}'], z[f'lam_ham_{i}'] if f'lam_ham_{i}' in z else None
        so = z[f'rbm_sin_onk_{i}'][:3] if f'rbm_sin_onk_{i}' in z else []
        sh = z[f'rbm_sin_ham_{i}'][:3] if f'rbm_sin_ham_{i}' in z else []
        print(f"   adım {int(z[f'adim_{i}']):2d} it {int(z[f'it_{i}']):3d} [{kat[int(z[f'kure_{i}'])]:2s}] "
              f"M⁻¹K: {np.array2string(lo[:3], precision=3)} … {lo[-1]:.3f} | K: {np.array2string(lh[:3], precision=3)} | "
              f"bileşen {int(z[f'bilesen_{i}'])} | sin(onk) {np.array2string(np.asarray(so), precision=2)} "
              f"sin(ham) {np.array2string(np.asarray(sh), precision=2)}")
    (VERI / f"{a.cikti}.json").write_text(json.dumps(cik, indent=1, default=float))


if __name__ == '__main__':
    main()
