"""
T1 sonuç tabloları: sonuc_A_*.json (doğruluk, sınır, geri dönüş) ve sonuc_B_*.json (süre)
dosyalarından O1–O5 sayıları. Çıktı: ekrana Markdown + VERI_DIZINI/ozet.json
"""
import json
import os

import numpy as np

import ortak as O

TOLS = (0.10, 0.03, 0.02, 0.01, 0.001)


def q(x, f=np.median):
    x = np.asarray([v for v in x if v is not None], dtype=float)
    return float(f(x)) if len(x) else float("nan")


def pick_k(val):
    """Kural (koşudan önce sabit): doğrulamada min etkinlik ≥ 1 olan en küçük k; yoksa K_MAX."""
    kmax = len(val[0]["est"])
    for k in range(1, kmax + 1):
        eff = [r["est"][k - 1]["eff"] for r in val]
        if min(eff) >= 1.0:
            return k, float(min(eff))
    return kmax, float(min(r["est"][kmax - 1]["eff"] for r in val))


def table_a(recs, k):
    E = np.array([r["E_rel"] for r in recs])
    L = np.array([r["L2_rel"] for r in recs])
    E32 = np.array([r["E_rel_f32"] for r in recs])
    eff = np.array([r["est"][k - 1]["eff"] for r in recs])
    eta_rel = np.array([r["est"][k - 1]["eta_rel"] for r in recs])
    out = {
        "n": len(recs),
        "E_med": float(np.median(E)), "E_p90": float(np.quantile(E, 0.9)), "E_max": float(E.max()),
        "L2_med": float(np.median(L)), "L2_p90": float(np.quantile(L, 0.9)), "L2_max": float(L.max()),
        "E32_med": float(np.median(E32)), "E32_vs64_maxdiff": float(np.max(np.abs(E32 - E) / E)),
        "accept_true": {str(t): float(np.mean(E <= t)) for t in TOLS},
        "accept_est": {str(t): float(np.mean(eta_rel <= t)) for t in TOLS},
        "false_accept": {str(t): int(np.sum((eta_rel <= t) & (E > t))) for t in TOLS},
        "eff_med": float(np.median(eff)), "eff_min": float(eff.min()), "eff_max": float(eff.max()),
        "eff_frac_ge1": float(np.mean(eff >= 1.0)),
        "eff_by_k_med": [float(np.median([r["est"][j]["eff"] for r in recs])) for j in range(len(recs[0]["est"]))],
        "eff_by_k_min": [float(np.min([r["est"][j]["eff"] for r in recs])) for j in range(len(recs[0]["est"]))],
        "res_rel_med": q([r["res_rel"] for r in recs]),
    }
    it0 = np.array([r["it_zero"] for r in recs], float)
    itn = np.array([r["it_net"] for r in recs], float)
    itb = np.array([r["it_nn"] for r in recs], float)
    out.update({
        "it_zero_med": float(np.median(it0)), "it_net_med": float(np.median(itn)),
        "it_nn_med": float(np.median(itb)),
        "ratio_zero_net_med": float(np.median(it0 / itn)), "ratio_zero_nn_med": float(np.median(it0 / itb)),
        "net_better_than_nn_frac": float(np.mean(itn < itb)),
        "E_nn_med": q([r["E_rel_nn"] for r in recs]),
        "it_equal_acc_med": q([r["it_equal_acc"] for r in recs]),
    })
    for z in ("zone_hole", "zone_corner", "zone_leftstrip"):
        out[z + "_med"] = q([r[z] for r in recs])
    rej = E > 0.02
    out["n_rejected_2pct"] = int(rej.sum())
    if rej.any():
        out["rej_ratio_zero_net_med"] = float(np.median(it0[rej] / itn[rej]))
        out["rej_it_net_med"] = float(np.median(itn[rej]))
        out["rej_it_nn_med"] = float(np.median(itb[rej]))
        out["rej_it_zero_med"] = float(np.median(it0[rej]))
    return out


def table_b(recs):
    keys = [k for k in recs[0] if k.startswith("t_")]
    out = {k + "_med": q([r[k] for r in recs]) for k in keys}
    nets = [k for k in recs[0] if k.startswith("t_net_")]
    for k in nets:
        out["speedup_asm_" + k] = q([r["t_best_asm"] / r[k] for r in recs])
        out["speedup_noasm_" + k] = q([r["t_best"] / r[k] for r in recs])
        out["speedup_asm_prep_" + k] = q([r["t_best_asm"] / (r[k] + r["t_prep"]) for r in recs])
    out["bound_cost_ratio_med"] = q([r["t_bound_total"] / r["t_best_asm"] for r in recs])
    out["bound_cost_ratio_noasm_med"] = q([(r["t_bound_total"] - r["t_asm"]) / r["t_best_asm"] for r in recs])
    out["pcg_time_ratio_zero_net"] = q([r["t_pcg_zero"] / r["t_pcg_net"] for r in recs])
    out["pcg_time_ratio_zero_nn"] = q([r["t_pcg_zero"] / r["t_pcg_nn"] for r in recs])
    out["lu_wins"] = int(sum(r["t_lu"] < r["t_amg"] for r in recs))
    out["n"] = len(recs)
    return out


def main():
    D = O.VERI_DIZINI
    val = json.load(open(f"{D}/sonuc_A_dogrulama.json"))
    k, kmin = pick_k(val)
    summ = {"k_est": k, "k_val_min_eff": kmin, "val": table_a(val, k)}
    for s in ("test_id", "test_ood"):
        p = f"{D}/sonuc_A_{s}.json"
        if os.path.exists(p):
            summ[s] = table_a(json.load(open(p)), k)
        p = f"{D}/sonuc_B_{s}.json"
        if os.path.exists(p):
            summ["B_" + s] = table_b(json.load(open(p))["records"])
    json.dump(summ, open(f"{D}/ozet.json", "w"), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()


def nstar():
    """Başa baş: N* = (veri üretimi + eğitim) ÷ (sorgu başına kazanç). Kazanç örnek başına
    hesaplanır, ortanca kullanılır. Üç tanım: (a) ağ çıkarımı vs en iyi klasik (montaj dahil),
    (b) ağ + grafik hazırlığı, (c) ağ + hazırlık + güven kestirimi (montaj + rezidü + AMG kurulumu + k adım).
    Ayrıca eşit doğruluk: klasik taraf ağın hatasına inen PCG (montaj + kurulum + it_equal_acc adım)."""
    D = O.VERI_DIZINI
    gen = json.load(open(f"{D}/uretim_gunlugu.json"))["wall_s"]
    train_ok = [json.loads(l) for l in open(f"{D}/egitim_gunlugu.jsonl")][-1]["elapsed_s"]
    failed = 6.1 * 60      # çöken iki koşu, üst sınır (RAPOR §3)
    cost = gen + train_ok + failed
    out = {"cost_s": cost, "gen_s": gen, "train_s": train_ok, "failed_s": failed}
    for s in ("test_id", "test_ood"):
        B = json.load(open(f"{D}/sonuc_B_{s}.json"))["records"]
        A = {r["i"]: r for r in json.load(open(f"{D}/sonuc_A_{s}.json"))}
        for key in ("t_net_cpu32_thr10", "t_net_cpu64_thr10", "t_net_cpu32_thr1", "t_net_mps32_thr10"):
            g_a = np.median([r["t_best_asm"] - r[key] for r in B])
            g_b = np.median([r["t_best_asm"] - r[key] - r["t_prep"] for r in B])
            g_c = np.median([r["t_best_asm"] - r[key] - r["t_prep"] - r["t_bound_total"] for r in B])
            eq = [r["t_asm"] + r["t_amg_setup"] + A[r["i"]]["it_equal_acc"] * r["t_pcg_zero"] / r["it_zero"]
                  for r in B]
            g_eq = np.median([e - r[key] - r["t_prep"] for e, r in zip(eq, B)])
            out[f"{s}_{key}"] = {
                "gain_a": float(g_a), "N_a": float(cost / g_a) if g_a > 0 else float("inf"),
                "gain_b": float(g_b), "N_b": float(cost / g_b) if g_b > 0 else float("inf"),
                "gain_c": float(g_c), "N_c": float(cost / g_c) if g_c > 0 else float("inf"),
                "t_classical_equal_acc_med": float(np.median(eq)),
                "gain_eq": float(g_eq), "N_eq": float(cost / g_eq) if g_eq > 0 else float("inf")}
    return out


if __name__ == "__main__" and os.path.exists(f"{O.VERI_DIZINI}/sonuc_B_test_ood.json"):
    print(json.dumps(nstar(), indent=1))
