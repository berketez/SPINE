"""
Mesh boyutu kalibrasyonu (ön kayıt §2: "tek çözümün en iyi klasik yöntemle ≥ 0,5 s
sürdüğü mesh büyüklüğü"). Tipik geometri: aspect 1, r/W 0,10, delik ortada, θ 15°.

Her boyut için: DOF, montaj süresi, SuperLU (iki sıralama), SA-AMG+PCG (kurulum dahil).
Süreler 3 tekrarın ortancası. Çıktı: VERI_DIZINI/kalibrasyon.json
"""
import json
import time

import numpy as np

import ortak as O


def olc(size_rel, rep=3):
    p = np.array([1.0, 0.10, 0.5, 0.5, 15.0])
    t = time.perf_counter()
    model = O.make_model(p, size_rel)
    t_mesh = time.perf_counter() - t
    card = O.make_card(p[4])
    rows = []
    for _ in range(rep):
        fem = O.assemble(model, card)
        Kff = fem.K[fem.free][:, fem.free].tocsr()
        fF = fem.f[fem.free]
        B = O.rigid_modes(fem.doflocs[:, fem.free])
        t = time.perf_counter(); Kff2 = fem.K[fem.free][:, fem.free].tocsr(); t_cond = time.perf_counter() - t
        res = {"t_map": fem.t_map, "t_asm": fem.t_asm + t_cond}
        for permc in ("MMD_AT_PLUS_A", "COLAMD"):
            t = time.perf_counter(); x = O.solve_lu(Kff, fF, permc); res[f"lu_{permc}"] = time.perf_counter() - t
        t = time.perf_counter(); xa, it, rr = O.solve_amg(Kff, fF, B); res["amg"] = time.perf_counter() - t
        res["amg_it"] = it
        res["amg_vs_lu"] = float(np.linalg.norm(xa - x) / np.linalg.norm(x))
        rows.append(res)
    med = {k: float(np.median([r[k] for r in rows])) for k in rows[0]}
    med.update({"size_rel": size_rel, "n_dof": int(fem.K.shape[0]), "n_free": int(len(fem.free)),
                "n_nodes": int(len(model.points)), "n_vert": int(fem.nv), "t_mesh": t_mesh})
    best = min(med["lu_MMD_AT_PLUS_A"], med["lu_COLAMD"], med["amg"])
    med["best_solve"] = best
    med["best_with_asm"] = best + med["t_asm"]
    return med


if __name__ == "__main__":
    import sys
    sizes = [float(s) for s in sys.argv[1:]] or [0.02, 0.014, 0.01]
    out = []
    for s in sizes:
        m = olc(s)
        out.append(m)
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items()}), flush=True)
    with open(f"{O.VERI_DIZINI}/kalibrasyon.json", "a") as fh:
        for m in out:
            fh.write(json.dumps(m) + "\n")
