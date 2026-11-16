"""
T1 veri üretimi: her örnek için mesh (spine_mesh), kart denetimi, hakem çözümü
(spine_mesh.referees.skfem, float64), ağ girdisi (grafik) ve enerji kaybı dizileri.

Kullanım:  python veri_uret.py [işçi_sayısı]
Çıktı:     VERI_DIZINI/<küme>/<i>.npz , VERI_DIZINI/uretim_gunlugu.json

Her örnekte ayrıca kendi montajımızın (ortak.assemble) hakemin u'suyla tutarlılığı
ölçülür: ‖f − K u_hakem‖ / ‖f‖ (serbest derecelerde). Makine hassasiyeti beklenir.
"""
import json
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import numpy as np

import ortak as O


def energy_arrays(fem):
    """Enerji kaybı için skaler P2 taban gradyanları (3 noktalı kuadratür).
    Döndürür: G (nel, 3, 6, 2) float32, dx (nel, 3) float32 [W² ile ölçekli],
    edofs (nel, 6) int32 (skaler derece = köşe | nv + kenar)."""
    import skfem
    sb = skfem.Basis(fem.mesh, skfem.ElementTriP2(), intorder=2)
    G = np.stack([sb.basis[i][0].grad for i in range(6)], axis=0)  # (6, 2, nel, nq)
    G = np.transpose(G, (2, 3, 0, 1)) * O.W                          # boyutsuz koordinat
    dx = sb.dx / (O.W ** 2)
    return G.astype(np.float32), dx.astype(np.float32), sb.element_dofs.T.astype(np.int32)


def one(args):
    split, i, p = args
    out = f"{O.VERI_DIZINI}/{split}/{i:04d}.npz"
    if os.path.exists(out):
        return {"split": split, "i": i, "skip": True}
    t0 = time.perf_counter()
    model = O.make_model(p)
    t_mesh = time.perf_counter() - t0
    card = O.make_card(p[4])
    O.check_card(model, card)
    res = O.ref.solve(model, card)                    # hakem etiketi (float64)
    t_ref = time.perf_counter() - t0 - t_mesh
    fem = O.assemble(model, card)
    x = O.u_nodes_to_dofs(res.u, fem)
    r = fem.f - fem.K @ x
    consist = float(np.linalg.norm(r[fem.free]) / np.linalg.norm(fem.f))
    g = O.build_graph(model, fem)
    G, dx, edofs = energy_arrays(fem)
    t_all = time.perf_counter() - t0
    target = (x.reshape(-1, 2) / O.U_SCALE)           # (nv+nf, 2) boyutsuz, skaler derece sırası
    lev = g["levels"]
    np.savez(out,
             params=p, theta=np.deg2rad(p[4]), feat=g["feat"].astype(np.float32),
             edges=g["edges"].astype(np.int32), fixed_mask=g["fixed_mask"],
             target=target.astype(np.float64), nv=g["nv"], nf=g["nf"],
             G=G, dx=dx, edofs=edofs,
             **{f"l{k}_cluster": lev[k]["cluster"].astype(np.int32) for k in range(len(lev))},
             **{f"l{k}_edges": lev[k]["edges"].astype(np.int32) for k in range(len(lev))},
             **{f"l{k}_pos": lev[k]["pos"].astype(np.float32) for k in range(len(lev))},
             **{f"l{k}_parent": lev[k]["parent"].astype(np.int32) for k in range(len(lev) - 1)},
             mesh_id=model.mesh_id, n_dof=fem.K.shape[0],
             energy=res.energy)
    return {"split": split, "i": i, "n_dof": int(fem.K.shape[0]), "nv": g["nv"],
            "t_mesh": t_mesh, "t_ref": t_ref, "t_all": t_all, "consist": consist,
            "eq_res": float(res.meta["equilibrium_residual"]),
            "levels": [int(l["n"]) for l in lev]}


if __name__ == "__main__":
    from multiprocessing import get_context
    nproc = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    jobs = []
    for split in O.SPLITS:
        os.makedirs(f"{O.VERI_DIZINI}/{split}", exist_ok=True)
        P = O.split_params(split)
        np.save(f"{O.VERI_DIZINI}/{split}_params.npy", P)
        jobs += [(split, i, P[i]) for i in range(len(P))]
    t0 = time.time()
    logs = []
    with get_context("spawn").Pool(nproc) as pool:
        for k, rec in enumerate(pool.imap_unordered(one, jobs, chunksize=2)):
            logs.append(rec)
            if k % 25 == 0:
                print(f"{k + 1}/{len(jobs)}  {time.time() - t0:.0f}s  {rec}", flush=True)
    wall = time.time() - t0
    with open(f"{O.VERI_DIZINI}/uretim_gunlugu.json", "w") as fh:
        json.dump({"wall_s": wall, "nproc": nproc, "records": logs}, fh)
    done = [r for r in logs if not r.get("skip")]
    print("bitti", round(wall, 1), "s;", len(done), "örnek; en kötü tutarlılık",
          max(r["consist"] for r in done) if done else None)
