"""
T1 değerlendirmesi (CPU float64). İki evre:

A) Doğruluk + sınır + geri dönüş (paralel işçiler; süre ölçmez, yalnız sayar):
   python degerlendir.py A <küme> [işçi]      küme ∈ dogrulama, test_id, test_ood
   Her örnek: mesh yeniden üretilir (mesh_id veri kümesindekiyle aynı olmalı), K ve f
   kurulur, ağ CPU float64'te çalışır, gerçek hata (referans = hakem çözümü) ölçülür;
   referanssız sınır η_k (k = 1..K_MAX PCG adımı) hesaplanır; PCG(AMG) üç başlangıçtan
   1e-8'e koşturulur (sıfır / ağ / en yakın eğitim örneği); ayrıca sıfırdan başlayan
   PCG'nin ağın hatasına kaç adımda indiği (eşit doğruluk kıyası).

B) Süre (tek süreç, sıralı; seçilmiş alt küme):
   python degerlendir.py B <küme> <n> <k_sınır>
   Klasik: montaj, SuperLU (COLAMD), SA-AMG+PCG (kurulum dahil). Ağ: CPU float32 /
   float64 (çok ve tek iş parçacığı), MPS float32; ilk çağrı ısınması hariç, 3 tekrarın
   ortancası. Mesh→grafik hazırlığı ayrı. Sınırın maliyeti: K·û + AMG kurulumu + k adım.

Sınırın tanımı (referans KULLANMAZ):
   r = f − K û (serbest dereceler). K δ = r için AMG ön koşullu CG, δ₀ = 0, k adım.
   CG'nin Hestenes–Stiefel kimliği: ‖e‖²_K = Σ_{j<k} α_j ρ_j + ‖e − δ_k‖²_K (ρ_j = r_jᵀz_j).
   Kalan terim: ‖e − δ_k‖²_K = r_kᵀK⁻¹r_k ≤ ρ_k / λ_min(M⁻¹K). λ_min yerine CG'nin
   Lanczos üçgen matrisi T_k'nın en küçük Ritz değeri θ_min (≥ λ_min) konur:
       η_k² = Σ_{j<k} α_j ρ_j + ρ_k / θ_min(T_k).
   θ_min ≥ λ_min olduğundan η_k KANITLI üst sınır DEĞİLDİR (kestirimdir); ölçülen
   etkinlik indeksi η_k / ‖e‖_K bunun pratikte tutup tutmadığını gösterir.
   Göreli: η_rel = η / (‖û‖_K − η)  (η sınırsa ‖u_h‖_K ≥ ‖û‖_K − η).
   k seçimi (koşudan önce sabit kural): DOĞRULAMA kümesinde en küçük etkinliği ≥ 1 olan
   en küçük k; yoksa K_MAX. Test kümesi bu seçimde kullanılmaz.
"""
from __future__ import annotations

import glob
import json
import os
import sys
import time
from types import SimpleNamespace

import numpy as np

import ortak as O

K_MAX = 10
TOLS = (0.10, 0.03, 0.02, 0.01, 0.001)


def _threads(n):
    import torch
    torch.set_num_threads(n)


def load_net(dtype="float64", device="cpu"):
    import torch
    import model as M
    net = M.T1Net()
    ck = torch.load(f"{O.VERI_DIZINI}/ckpt_en_iyi.pt", map_location="cpu", weights_only=False)
    net.load_state_dict(ck["model"])
    net = net.to(device=device, dtype=getattr(torch, dtype)).eval()
    return net


def graph_sample(model, mapped, theta):
    """MeshModel → ağ girdisi (load_sample ile aynı sözlük). mapped = to_skfem_mesh çıktısı."""
    import torch
    import model as M
    mesh, vn, en = mapped
    light = SimpleNamespace(mesh=mesh, nv=len(vn), node_of_sdof=np.concatenate([vn, en]))
    g = O.build_graph(model, light)
    s = {"feat": torch.from_numpy(g["feat"]).float(), "edges": torch.from_numpy(g["edges"]),
         "fixed_mask": torch.from_numpy(g["fixed_mask"]), "theta": float(theta),
         "nv": g["nv"], "nf": g["nf"], "target": torch.zeros(g["nv"] + g["nf"], 2)}
    for k, lev in enumerate(g["levels"]):
        s[f"l{k}_cluster"] = torch.from_numpy(lev["cluster"])
        s[f"l{k}_edges"] = torch.from_numpy(lev["edges"])
        s[f"l{k}_pos"] = torch.from_numpy(lev["pos"]).float()
        s[f"l{k}_n"] = int(lev["n"])
        if k < M.N_LEVELS - 1:
            s[f"l{k}_parent"] = torch.from_numpy(lev["parent"])
    return s


def net_answer(net, s, dtype="float64", device="cpu"):
    """Ağın cevabı: (N,) derece vektörü [m] (iç içe x,y, scikit-fem sırası)."""
    import torch
    import model as M
    with torch.no_grad():
        b = M.collate([s], device, dtype=getattr(torch, dtype), energy=False)
        u = net(b)
        if device == "mps":
            torch.mps.synchronize()
    return u.detach().cpu().double().numpy().reshape(-1) * O.U_SCALE


def lanczos_min(alphas, betas):
    """CG katsayılarından Lanczos T_k ve en küçük Ritz değeri."""
    k = len(alphas)
    T = np.zeros((k, k))
    for j in range(k):
        T[j, j] = 1.0 / alphas[j] + (betas[j - 1] / alphas[j - 1] if j > 0 else 0.0)
        if j > 0:
            T[j, j - 1] = T[j - 1, j] = np.sqrt(betas[j - 1]) / alphas[j - 1]
    return float(np.linalg.eigvalsh(T)[0])


def estimator(Kff, rF, Mprec, kmax=K_MAX):
    """η_k (k = 1..kmax) ve alt sınır sqrt(Σ α ρ). Referans kullanmaz."""
    d = np.zeros_like(rF)
    r = rF.copy()
    z = Mprec(r)
    p = z.copy()
    rho = r @ z
    acc = 0.0
    alphas, betas, out = [], [], []
    for k in range(1, kmax + 1):
        Ap = Kff @ p
        a = rho / (p @ Ap)
        d += a * p
        r -= a * Ap
        acc += a * rho
        z = Mprec(r)
        rho_new = r @ z
        bta = rho_new / rho
        alphas.append(a)
        betas.append(bta)
        th = lanczos_min(alphas, betas)
        out.append({"k": k, "eta": float(np.sqrt(acc + rho_new / th)), "low": float(np.sqrt(acc)),
                    "theta_min": th})
        p = z + bta * p
        rho = rho_new
    return out


# ---------------------------------------------------------------------------
# En yakın eğitim örneği (öğrenmesiz taban)
# ---------------------------------------------------------------------------
_TRAIN_P = None


def nearest_train_guess(p, fem):
    """Parametre uzayında en yakın eğitim örneğinin çözümünü yeni mesh'e aktarır
    (P2 düğümlerinde doğrusal interpolasyon; dışarıda en yakın komşu)."""
    from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
    global _TRAIN_P
    if _TRAIN_P is None:
        _TRAIN_P = np.load(f"{O.VERI_DIZINI}/egitim_params.npy")
    lo = np.array([O.ASPECT_RANGE[0], O.R_ID_RANGE[0], O.CX_RANGE[0], O.CY_RANGE[0], O.THETA_DEG_RANGE[0]])
    hi = np.array([O.ASPECT_RANGE[1], O.R_ID_RANGE[1], O.CX_RANGE[1], O.CY_RANGE[1], O.THETA_DEG_RANGE[1]])
    dist = np.linalg.norm((_TRAIN_P - p) / (hi - lo), axis=1)
    j = int(np.argmin(dist))
    d = np.load(f"{O.VERI_DIZINI}/egitim/{j:04d}.npz")
    nv = int(d["nv"])
    pv = d["feat"][:, :2].astype(np.float64)
    ed = d["edges"]
    pm = 0.5 * (pv[ed[0]] + pv[ed[1]])
    P = np.vstack([pv, pm])
    V = d["target"] * O.U_SCALE
    q = fem.doflocs[:, 0::2].T / O.W
    lin = LinearNDInterpolator(P, V)(q)
    bad = np.isnan(lin[:, 0])
    if bad.any():
        lin[bad] = NearestNDInterpolator(P, V)(q[bad])
    x0 = lin.reshape(-1)
    x0[fem.fixed] = 0.0
    return x0, j, float(dist[j])


def error_zones(d, e_dimless, fem, p):
    """Hata enerjisinin bölgelere payı: delik çevresi (merkezden ≤ 2r), sol kenarın iki köşesi
    (≤ 0,1 W), sol kenar şeridi (x ≤ 0,05 W). Yalnız tanı; kapılarda kullanılmaz."""
    G = d["G"].astype(np.float64)
    dx = d["dx"].astype(np.float64)
    ed = d["edofs"].astype(np.int64)
    ul = e_dimless.reshape(-1, 2)[ed]
    g = np.einsum("nai,nqaj->nqij", ul, G)
    eps = np.stack([g[..., 0, 0], g[..., 1, 1], g[..., 0, 1] + g[..., 1, 0]], -1)
    c = 1.0 / (1 - O.NU ** 2)
    Dh = np.array([[c, c * O.NU, 0], [c * O.NU, c, 0], [0, 0, c * (1 - O.NU) / 2]])
    w = np.einsum("nq,nqi,ij,nqj->n", dx, eps, Dh, eps)
    xy = fem.doflocs[:, 0::2].T / O.W
    cen = xy[ed[:, :3]].mean(axis=1)
    aspect, r, cx, cy = p[0], p[1], p[2], p[3] * p[0]
    hole = np.hypot(cen[:, 0] - cx, cen[:, 1] - cy) <= 2 * r
    corner = (np.hypot(cen[:, 0], cen[:, 1]) <= 0.1) | (np.hypot(cen[:, 0], cen[:, 1] - aspect) <= 0.1)
    strip = cen[:, 0] <= 0.05
    tot = w.sum()
    return {"zone_hole": float(w[hole].sum() / tot), "zone_corner": float(w[corner].sum() / tot),
            "zone_leftstrip": float(w[strip].sum() / tot)}


# ---------------------------------------------------------------------------
# Evre A
# ---------------------------------------------------------------------------
_NET = None
_NET32 = None


def phase_a_one(args):
    split, i = args
    global _NET, _NET32
    _threads(1)
    if _NET is None:
        _NET = load_net("float64", "cpu")
        _NET32 = load_net("float32", "cpu")
    d = np.load(f"{O.VERI_DIZINI}/{split}/{i:04d}.npz")
    p = d["params"]
    model = O.make_model(p)
    assert model.mesh_id == str(d["mesh_id"]), "mesh yeniden üretilemedi"
    card = O.make_card(p[4])
    mapped = O.ref.to_skfem_mesh(model)
    fem = O.assemble(model, card, mapped=mapped)
    s = graph_sample(model, mapped, np.deg2rad(p[4]))
    uh = net_answer(_NET, s, "float64", "cpu")
    xref = d["target"].reshape(-1) * O.U_SCALE
    K = fem.K
    e = uh - xref
    nE = float(np.sqrt(xref @ (K @ xref)))
    errK = float(np.sqrt(e @ (K @ e)))
    rec = {"split": split, "i": i, "params": p.tolist(), "n_dof": int(K.shape[0]),
           "E_rel": errK / nE, "L2_rel": float(np.linalg.norm(e) / np.linalg.norm(xref)),
           "errK": errK, "normK_ref": nE, "normK_hat": float(np.sqrt(uh @ (K @ uh)))}
    # ağ float32 ile aynı mı (süre ölçümünde float32 de raporlanır)
    u32 = net_answer(_NET32, s, "float32", "cpu")
    e32 = u32 - xref
    rec["E_rel_f32"] = float(np.sqrt(e32 @ (K @ e32)) / nE)
    # tanı: hata enerjisinin nerede toplandığı (3 noktalı kuadratür, eleman başına)
    rec.update(error_zones(d, e / O.U_SCALE, fem, p))
    # sınır
    free = fem.free
    Kff = K[free][:, free].tocsr()
    fF = fem.f[free]
    B = O.rigid_modes(fem.doflocs[:, free])
    ml = O.amg_setup(Kff, B)
    Mp = ml.aspreconditioner(cycle="V")
    rF = fF - Kff @ uh[free]
    est = estimator(Kff, rF, Mp)
    for row in est:
        row["eff"] = row["eta"] / errK
        row["eta_rel"] = row["eta"] / max(rec["normK_hat"] - row["eta"], 1e-300) \
            if rec["normK_hat"] > row["eta"] else float("inf")
    rec["est"] = est
    rec["res_rel"] = float(np.linalg.norm(rF) / np.linalg.norm(fF))
    # geri dönüş: PCG 1e-8, üç başlangıç
    _, it0, _ = O.pcg(Kff, fF, M=Mp)
    _, itn, rrn = O.pcg(Kff, fF, M=Mp, x0=uh[free])
    x0nn, jnn, dnn = nearest_train_guess(p, fem)
    _, itb, _ = O.pcg(Kff, fF, M=Mp, x0=x0nn[free])
    eb = x0nn - xref
    rec.update({"it_zero": it0, "it_net": itn, "it_nn": itb, "nn_idx": jnn, "nn_dist": dnn,
                "E_rel_nn": float(np.sqrt(eb @ (K @ eb)) / nE)})
    # eşit doğruluk: sıfırdan PCG ağın hatasına kaç adımda iner
    target = rec["E_rel"]
    xF = xref[free]
    hit = {"k": None}

    def cb(x, k):
        if hit["k"] is None:
            ee = x - xF
            if np.sqrt(ee @ (Kff @ ee)) / nE <= target:
                hit["k"] = k

    O.pcg(Kff, fF, M=Mp, callback=cb, maxiter=it0)
    rec["it_equal_acc"] = hit["k"]
    return rec


def run_a(split, nproc):
    from multiprocessing import get_context
    n = len(glob.glob(f"{O.VERI_DIZINI}/{split}/*.npz"))
    t0 = time.time()
    with get_context("spawn").Pool(nproc) as pool:
        recs = list(pool.imap(phase_a_one, [(split, i) for i in range(n)]))
    out = f"{O.VERI_DIZINI}/sonuc_A_{split}.json"
    with open(out, "w") as fh:
        json.dump(recs, fh)
    E = np.array([r["E_rel"] for r in recs])
    print(split, "n", n, "süre", round(time.time() - t0, 1), "s; E_rel ortanca", np.median(E),
          "p90", np.quantile(E, 0.9), "max", E.max())


# ---------------------------------------------------------------------------
# Evre B (süre)
# ---------------------------------------------------------------------------

def _med(f, rep=3):
    ts = []
    out = None
    for _ in range(rep):
        t = time.perf_counter()
        out = f()
        ts.append(time.perf_counter() - t)
    return float(np.median(ts)), out


def run_b(split, n, k_est, suffix=""):
    import torch
    import model as M
    nets = {"cpu32": load_net("float32", "cpu"), "cpu64": load_net("float64", "cpu"),
            "mps32": load_net("float32", "mps")}
    n_thr = torch.get_num_threads()
    recs = []
    for i in range(n):
        d = np.load(f"{O.VERI_DIZINI}/{split}/{i:04d}.npz")
        p = d["params"]
        t = time.perf_counter(); model = O.make_model(p); t_mesh = time.perf_counter() - t
        card = O.make_card(p[4])
        rec = {"split": split, "i": i, "t_mesh": t_mesh}
        # --- klasik ---
        t_map, mapped = _med(lambda: O.ref.to_skfem_mesh(model))
        t_asm, fem = _med(lambda: O.assemble(model, card, mapped=mapped))
        free = fem.free
        t_cond, Kff = _med(lambda: fem.K[free][:, free].tocsr())
        fF = fem.f[free]
        B = O.rigid_modes(fem.doflocs[:, free])
        t_lu, xlu = _med(lambda: O.solve_lu(Kff, fF, "COLAMD"))
        t_amg, (xa, it, _) = _med(lambda: O.solve_amg(Kff, fF, B))
        t_setup, ml = _med(lambda: O.amg_setup(Kff, B))
        rec.update({"n_dof": int(fem.K.shape[0]), "t_map": t_map, "t_asm": t_asm + t_cond,
                    "t_lu": t_lu, "t_amg": t_amg, "t_amg_setup": t_setup, "it_amg": it})
        rec["t_best"] = min(t_lu, t_amg)
        rec["t_best_asm"] = rec["t_best"] + rec["t_asm"]
        # --- ağ: hazırlık + çıkarım ---
        t_graph, s = _med(lambda: graph_sample(model, mapped, np.deg2rad(p[4])))
        rec["t_prep"] = t_map + t_graph
        for key, (dt, dev) in {"cpu32": ("float32", "cpu"), "cpu64": ("float64", "cpu"),
                               "mps32": ("float32", "mps")}.items():
            for thr in ((n_thr, 1) if dev == "cpu" else (n_thr,)):
                torch.set_num_threads(thr)
                net_answer(nets[key], s, dt, dev)                       # ısınma
                tt, uh = _med(lambda: net_answer(nets[key], s, dt, dev))
                rec[f"t_net_{key}_thr{thr}"] = tt
                # collate dahil süre; collate ayrıca ölçülür
                tc, _ = _med(lambda: M.collate([s], dev, getattr(torch, dt), energy=False))
                rec[f"t_collate_{key}_thr{thr}"] = tc
            torch.set_num_threads(n_thr)
        uh = net_answer(nets["cpu64"], s, "float64", "cpu")
        # --- sınırın maliyeti (montaj + rezidü + AMG kurulumu + k adım) ---
        Mp = ml.aspreconditioner(cycle="V")
        t_res, rF = _med(lambda: fF - Kff @ uh[free])
        t_est, _ = _med(lambda: estimator(Kff, rF, Mp, kmax=k_est))
        rec.update({"t_res": t_res, "t_est_iters": t_est,
                    "t_bound_total": rec["t_asm"] + t_res + t_setup + t_est})
        # --- geri dönüş süreleri (AMG kurulumu hariç, yalnız PCG) ---
        t_p0, (_, it0, _) = _med(lambda: O.pcg(Kff, fF, M=Mp))
        t_pn, (_, itn, _) = _med(lambda: O.pcg(Kff, fF, M=Mp, x0=uh[free]))
        x0nn, _, _ = nearest_train_guess(p, fem)
        t_pb, (_, itb, _) = _med(lambda: O.pcg(Kff, fF, M=Mp, x0=x0nn[free]))
        rec.update({"t_pcg_zero": t_p0, "t_pcg_net": t_pn, "t_pcg_nn": t_pb,
                    "it_zero": it0, "it_net": itn, "it_nn": itb})
        recs.append(rec)
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()}), flush=True)
    rec0 = {"n_threads_default": n_thr}
    with open(f"{O.VERI_DIZINI}/sonuc_B_{split}{suffix}.json", "w") as fh:
        json.dump({"meta": rec0, "records": recs}, fh)


if __name__ == "__main__":
    if sys.argv[1] == "A":
        run_a(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 4)
    else:
        run_b(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5] if len(sys.argv) > 5 else "")
