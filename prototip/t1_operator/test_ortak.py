"""
T1 küçük birim testleri: montaj ↔ hakem tutarlılığı, boyutsuzlaştırma, enerji
dizileri, grafik kurulumu (iç içe seviyeler, sol kenar maskesi), ölçekleme doğrusallığı.
Çalıştırma:  ~/SPINE-calisma/env/bin/python -m pytest -q test_ortak.py
"""
import numpy as np

import ortak as O
from veri_uret import energy_arrays


def _case(theta=20.0, r=0.12):
    p = np.array([0.9, r, 0.45, 0.55, theta])
    model = O.make_model(p, 0.03)            # kaba mesh: hızlı test
    card = O.make_card(theta)
    return p, model, card


def test_montaj_hakemle_tutarli():
    p, model, card = _case()
    res = O.ref.solve(model, card)
    fem = O.assemble(model, card)
    x = O.u_nodes_to_dofs(res.u, fem)
    r = fem.f - fem.K @ x
    assert np.linalg.norm(r[fem.free]) / np.linalg.norm(fem.f) < 1e-10
    assert np.allclose(x[fem.fixed], 0.0)
    # dönüşüm geri dönüşü: dofs → düğüm → dofs
    assert np.allclose(O.dofs_to_u_nodes(x, fem, len(model.points)), res.u)
    # enerji: ½ xᵀKx = hakemin enerjisi
    assert abs(0.5 * x @ (fem.K @ x) - res.energy) / res.energy < 1e-10


def test_enerji_dizileri_boyutsuz():
    p, model, card = _case()
    res = O.ref.solve(model, card)
    fem = O.assemble(model, card)
    x = O.u_nodes_to_dofs(res.u, fem) / O.U_SCALE
    G, dx, edofs = energy_arrays(fem)
    u = x.reshape(-1, 2)[edofs]                               # (nel, 6, 2)
    g = np.einsum("nai,nqaj->nqij", u, G.astype(np.float64))  # ∇u
    eps = np.stack([g[..., 0, 0], g[..., 1, 1], g[..., 0, 1] + g[..., 1, 0]], -1)
    Dh = O.ref.elasticity_matrix(card) / O.E_MOD
    e_hat = np.einsum("nq,nqi,ij,nqj->", dx.astype(np.float64), eps, Dh, eps)
    energy = 0.5 * O.THICKNESS * O.E_MOD * O.U_SCALE ** 2 * e_hat
    # 3 noktalı kuadratür düz kenarlı P2'de tam; eğri delik kenarında küçük fark
    assert abs(energy - res.energy) / res.energy < 1e-3


def test_dogrusal_olcekleme():
    """u·E/(σ0 W) yük büyüklüğü ve E'den bağımsız (doğrusallık)."""
    p, model, card = _case()
    u1 = O.ref.solve(model, card).u
    card2 = O.make_card(p[4])
    card2["material"]["E"] = 2 * O.E_MOD
    card2["boundary"]["sag_kenar"]["t"] = [3 * c for c in card2["boundary"]["sag_kenar"]["t"]]
    u2 = O.ref.solve(model, card2).u
    assert np.allclose(u2, 1.5 * u1, rtol=1e-9, atol=1e-18)


def test_ust_uste_binme_theta():
    """u(θ) = cosθ·u(0°) + sinθ·u(90°) — ağ çıktısındaki iki alanlı tasarımın dayanağı."""
    p, model, _ = _case()
    th = 20.0
    u = O.ref.solve(model, O.make_card(th)).u
    un = O.ref.solve(model, O.make_card(0.0)).u
    ut = O.ref.solve(model, O.make_card(90.0)).u
    c, s = np.cos(np.deg2rad(th)), np.sin(np.deg2rad(th))
    assert np.allclose(u, c * un + s * ut, rtol=1e-9, atol=1e-16)


def test_grafik():
    p, model, card = _case()
    fem = O.assemble(model, card)
    g = O.build_graph(model, fem)
    nv, nf = g["nv"], g["nf"]
    assert g["edges"].shape == (2, nf) and g["edges"].max() < nv
    assert len(g["fixed_mask"]) == nv + nf
    # sol kenar maskesi: x = 0 düğümleri, hem köşe hem orta düğüm
    xs = fem.doflocs[0, 0::2]
    assert np.all(np.isclose(xs[g["fixed_mask"]], 0.0))
    on_left = np.isclose(xs, 0.0)
    assert np.array_equal(on_left, g["fixed_mask"])
    # kısıtlı vektör dereceleri = maskenin x,y bileşenleri
    vec_fixed = np.flatnonzero(np.repeat(g["fixed_mask"], 2))
    assert np.array_equal(vec_fixed, fem.fixed)
    # seviyeler iç içe ve kaba kenarlar geçerli
    L = g["levels"]
    for k in range(len(L) - 1):
        assert np.all(L[k]["parent"][L[k]["cluster"]] == L[k + 1]["cluster"])
    for lev in L:
        assert lev["edges"].max() < lev["n"]
    # orta düğüm konumu ≈ kenar ortası (iç kenarlarda tam)
    mid = fem.doflocs[:, 0::2][:, nv:]
    ends = 0.5 * (fem.mesh.p[:, g["edges"][0]] + fem.mesh.p[:, g["edges"][1]])
    assert np.median(np.linalg.norm(mid - ends, axis=0)) < 1e-12


def test_doldurma_sonucu_degistirmez():
    """Sahte düğümlerle doldurulmuş örnekte ağın gerçek düğüm çıktısı ve enerji/L2 aynı."""
    import glob
    import torch
    import model as M
    f = sorted(glob.glob(f"{O.VERI_DIZINI}/dogrulama/*.npz"))[0]
    s = M.load_sample(f)
    torch.manual_seed(0)
    net = M.T1Net().double().eval()
    for dec in (net.dec_v, net.dec_m):
        torch.nn.init.normal_(dec.net[-1].weight, std=0.1)
    dims = M.sample_dims(s)
    cap = {k: v + 37 for k, v in dims.items()}
    sp_ = M.pad_sample(s, cap)
    Dh = M.d_hat(dtype=torch.float64)
    with torch.no_grad():
        b1 = M.collate([s, s], "cpu", torch.float64)
        b2 = M.collate([sp_, s], "cpu", torch.float64)
        u1, u2 = net(b1), net(b2)
        nv, nf, NV, NF = s["nv"], s["nf"], cap["nv"], cap["nf"]
        assert torch.allclose(u1[:nv], u2[:nv], atol=1e-12)
        assert torch.allclose(u1[nv:nv + nf], u2[NV:NV + nf], atol=1e-12)
        assert torch.all(u2[nv:NV] == 0) and torch.all(u2[NV + nf:NV + NF] == 0)
        e1 = M.energy_per_sample(u1 - b1["target"], b1, Dh)
        e2 = M.energy_per_sample(u2 - b2["target"], b2, Dh)
        assert torch.allclose(e1, e2, rtol=1e-10)
        l1 = M.l2_per_sample(u1 - b1["target"], b1)
        l2 = M.l2_per_sample(u2 - b2["target"], b2)
        assert torch.allclose(l1, l2, rtol=1e-10)
