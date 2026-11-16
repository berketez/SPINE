"""
T1 ağı: mesh üzerinde çok ölçekli grafik ağı (MeshGraphNets tipi kodla–işle–çöz).

Saf PyTorch (torch_geometric yok): toplama index_add_ ile, havuzlama küme ortalaması.

Yapı (Berke için kısa):
    girdi   köşe düğümleri: konum x/W, y/W + sınır türü (iç, sol, sağ, alt/üst, delik)
            kenarlar: göreli konum (Δx, Δy, |Δ|) — MGN'deki göreli kenar kodlaması
    işle    V-döngüsü: ince grafikte 2 mesaj adımı → W/48 ızgara kümelerine havuzla
            (2 adım) → W/16 (2 adım) → W/4 (3 adım, panelin bütünü birkaç sıçramada)
            → geri aç (her seviyede atlama bağlantısı + 2 adım) → ince grafikte 2 adım.
            Uzun menzil mekanizması = kaba seviyeler (ön kayıt §3).
    çöz     köşede 4 kanal: birim normal yük alanı a(x,y) ve birim teğetsel yük alanı
            b(x,y); kenar ortası düğümü = iki köşenin ortalaması + kenardan öğrenilen
            düzeltme. Yük yönü doğrusallıkla girer: u = cosθ·a + sinθ·b (tam).
            Sol kenar (tutulu) düğümlerinde çıktı tam sıfıra maskelenir.
"""
from __future__ import annotations

import math
from typing import Dict, List

import torch
import torch.nn as nn

N_LEVELS = 3


class MLP(nn.Module):
    """in → hid → hid → out, ReLU (MGN gibi; CPU’da SiLU’dan belirgin ucuz, ölçüldü); isteğe bağlı çıkış LayerNorm (MGN gibi)."""

    def __init__(self, d_in, d_out, hid=64, ln=True):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, hid), nn.ReLU(), nn.Linear(hid, hid), nn.ReLU(),
                                 nn.Linear(hid, d_out))
        self.ln = nn.LayerNorm(d_out) if ln else None

    def forward(self, x):
        y = self.net(x)
        return self.ln(y) if self.ln is not None else y


class Block(nn.Module):
    """Bir mesaj geçirme adımı (artık bağlantılı kenar ve düğüm güncellemesi).
    Kenar MLP'sinin ilk katmanı [e, h_src, h_dst] için parçalı yazılır:
    W·[e,hs,hd] = We·e + (Ws·h)[src] + (Wd·h)[dst] — düğüm başına bir çarpım,
    kenar başına üç değil (aynı matematik, daha ucuz)."""

    def __init__(self, d):
        super().__init__()
        self.we = nn.Linear(d, d)
        self.ws = nn.Linear(d, d, bias=False)
        self.wd = nn.Linear(d, d, bias=False)
        self.edge_rest = nn.Sequential(nn.ReLU(), nn.Linear(d, d), nn.ReLU(), nn.Linear(d, d))
        self.edge_ln = nn.LayerNorm(d)
        self.node = MLP(2 * d, d, d)

    def forward(self, h, e, src, dst):
        pre = self.we(e) + self.ws(h)[src] + self.wd(h)[dst]
        e = e + self.edge_ln(self.edge_rest(pre))
        agg = torch.zeros_like(h).index_add_(0, dst, e)
        h = h + self.node(torch.cat([h, agg], dim=1))
        return h, e


def _directed(edges: torch.Tensor):
    """Yönsüz (2, m) → çift yönlü (src, dst)."""
    src = torch.cat([edges[0], edges[1]])
    dst = torch.cat([edges[1], edges[0]])
    return src, dst


def _edge_feat(pos, src, dst, scale):
    d = (pos[dst] - pos[src]) / scale
    return torch.cat([d, d.norm(dim=1, keepdim=True)], dim=1)


def _pool(h, cluster, n):
    """Küme ortalaması."""
    s = torch.zeros(n, h.shape[1], dtype=h.dtype, device=h.device).index_add_(0, cluster, h)
    c = torch.zeros(n, dtype=h.dtype, device=h.device).index_add_(
        0, cluster, torch.ones_like(cluster, dtype=h.dtype))
    return s / c.clamp_min(1.0)[:, None]


class T1Net(nn.Module):
    def __init__(self, d=64, n_fine=2, n_lvl=(2, 2, 3), node_in=7):
        super().__init__()
        self.d = d
        self.node_enc = MLP(node_in, d, d)
        self.edge_enc = MLP(3, d, d)
        self.lvl_edge_enc = nn.ModuleList([MLP(3, d, d) for _ in range(N_LEVELS)])
        self.lvl_in = nn.ModuleList([MLP(d, d, d) for _ in range(N_LEVELS)])
        self.fine_down = nn.ModuleList([Block(d) for _ in range(n_fine)])
        self.fine_up = nn.ModuleList([Block(d) for _ in range(n_fine)])
        self.lvl_down = nn.ModuleList([nn.ModuleList([Block(d) for _ in range(n_lvl[k])])
                                       for k in range(N_LEVELS)])
        self.lvl_up = nn.ModuleList([nn.ModuleList([Block(d) for _ in range(n_lvl[k])])
                                     for k in range(N_LEVELS - 1)])
        self.combine = nn.ModuleList([MLP(2 * d, d, d) for _ in range(N_LEVELS)])
        self.dec_v = MLP(d, 4, d, ln=False)
        self.dec_m = MLP(d + 3, 4, d, ln=False)
        # çözücülerin son katmanı sıfırla başlar: ilk tahmin û = 0 (göreli hata 1);
        # rastgele başlangıcın yüksek frekanslı gürültüsü enerji kaybını ~10³ katına çıkarıyordu (ölçüldü)
        for dec in (self.dec_v, self.dec_m):
            nn.init.zeros_(dec.net[-1].weight)
            nn.init.zeros_(dec.net[-1].bias)
        # normalizasyon tamponları (eğitim kümesinden; test kümesi KULLANILMAZ)
        self.register_buffer("feat_mean", torch.zeros(node_in))
        self.register_buffer("feat_std", torch.ones(node_in))
        self.register_buffer("edge_scale", torch.ones(N_LEVELS + 1))
        self.register_buffer("out_scale", torch.ones(2))

    def forward(self, b: Dict[str, torch.Tensor]) -> torch.Tensor:
        """b: toplu grafik (collate). Döndürür: (n_p2, 2) boyutsuz u (skaler derece sırası)."""
        feat = (b["feat"] - self.feat_mean) / self.feat_std
        pos = b["feat"][:, :2]
        src, dst = _directed(b["edges"])
        h = self.node_enc(feat)
        e = self.edge_enc(_edge_feat(pos, src, dst, self.edge_scale[0]))
        for blk in self.fine_down:
            h, e = blk(h, e, src, dst)
        skips = [(h, e, src, dst)]
        # aşağı: ince → W/48 → W/16 → W/4
        cur = h
        lv_graphs = []
        for k in range(N_LEVELS):
            cl = b[f"l{k}_cluster"] if k == 0 else b[f"l{k - 1}_parent"]
            n = b[f"l{k}_n"]
            hk = self.lvl_in[k](_pool(cur, cl, n))
            s, t = _directed(b[f"l{k}_edges"])
            ek = self.lvl_edge_enc[k](_edge_feat(b[f"l{k}_pos"], s, t, self.edge_scale[k + 1]))
            for blk in self.lvl_down[k]:
                hk, ek = blk(hk, ek, s, t)
            lv_graphs.append((hk, ek, s, t, cl))
            cur = hk
        # yukarı: W/4 → W/16 → W/48 → ince
        up = lv_graphs[-1][0]
        for k in range(N_LEVELS - 2, -1, -1):
            hk, ek, s, t, _ = lv_graphs[k]
            cl_child = lv_graphs[k + 1][4]          # k → k+1 eşlemesi
            hk = hk + self.combine[k + 1](torch.cat([hk, up[cl_child]], dim=1))
            for blk in self.lvl_up[k]:
                hk, ek = blk(hk, ek, s, t)
            up = hk
        h = h + self.combine[0](torch.cat([h, up[b["l0_cluster"]]], dim=1))
        for blk in self.fine_up:
            h, e = blk(h, e, src, dst)
        # çöz: köşe 4 kanal, kenar ortası = ortalama + düzeltme
        ea, eb = b["edges"][0], b["edges"][1]
        v = self.dec_v(h)
        dvec = (pos[eb] - pos[ea]) / self.edge_scale[0]
        q = torch.stack([dvec[:, 0] ** 2, dvec[:, 1] ** 2, dvec[:, 0] * dvec[:, 1]], dim=1)
        m = 0.5 * (v[ea] + v[eb]) + self.dec_m(torch.cat([h[ea] + h[eb], q], dim=1))
        # köşe ve orta düğümleri skaler derece sırasına diz: örnek başına [köşe | kenar]
        allv = torch.empty(b["n_p2"], 4, dtype=v.dtype, device=v.device)
        allv[b["vert_idx"]] = v
        allv[b["mid_idx"]] = m
        c = torch.cos(b["theta_p2"])[:, None]
        s_ = torch.sin(b["theta_p2"])[:, None]
        u = (c * allv[:, 0:2] + s_ * allv[:, 2:4]) * self.out_scale
        return u * (~b["fixed_mask"])[:, None].to(u.dtype)


def n_params(model):
    return sum(p.numel() for p in model.parameters())


# ---------------------------------------------------------------------------
# Veri: npz → tensör, toplu grafik (ayrık birleşim)
# ---------------------------------------------------------------------------

KEYS_GRAPH = ["feat", "edges", "fixed_mask"]


def load_sample(path, with_energy=True) -> Dict[str, torch.Tensor]:
    import numpy as np
    d = np.load(path)
    s = {
        "feat": torch.from_numpy(d["feat"]).float(),
        "edges": torch.from_numpy(d["edges"].astype("int64")),
        "fixed_mask": torch.from_numpy(d["fixed_mask"]),
        "target": torch.from_numpy(d["target"]).float(),
        "theta": float(d["theta"]),
        "nv": int(d["nv"]), "nf": int(d["nf"]),
        "params": torch.from_numpy(d["params"]),
    }
    for k in range(N_LEVELS):
        s[f"l{k}_cluster"] = torch.from_numpy(d[f"l{k}_cluster"].astype("int64"))
        s[f"l{k}_edges"] = torch.from_numpy(d[f"l{k}_edges"].astype("int64"))
        s[f"l{k}_pos"] = torch.from_numpy(d[f"l{k}_pos"]).float()
        s[f"l{k}_n"] = int(d[f"l{k}_pos"].shape[0])
        if k < N_LEVELS - 1:
            s[f"l{k}_parent"] = torch.from_numpy(d[f"l{k}_parent"].astype("int64"))
    if with_energy and "G" in d.files:
        s["G"] = torch.from_numpy(d["G"])
        s["dx"] = torch.from_numpy(d["dx"])
        s["edofs"] = torch.from_numpy(d["edofs"].astype("int64"))
    return s


def collate(samples: List[Dict[str, torch.Tensor]], device, dtype=torch.float32, energy=True):
    """Birden çok grafiği tek ayrık grafikte birleştirir (indisler kaydırılır)."""
    out: Dict[str, object] = {}
    feats, edges, fm, tgt, th, vidx, midx = [], [], [], [], [], [], []
    lv = {k: {"cl": [], "ed": [], "pos": [], "par": []} for k in range(N_LEVELS)}
    G, dx, edofs, sample_of_p2 = [], [], [], []
    ov = 0
    op = 0
    oc = [0] * N_LEVELS
    for i, s in enumerate(samples):
        nv, nf = s["nv"], s["nf"]
        feats.append(s["feat"])
        edges.append(s["edges"] + ov)
        fm.append(s["fixed_mask"])
        tgt.append(s["target"])
        th.append(torch.full((nv + nf,), s["theta"]))
        vidx.append(torch.arange(nv) + op)
        midx.append(torch.arange(nv, nv + nf) + op)
        sample_of_p2.append(torch.full((nv + nf,), i, dtype=torch.int64))
        for k in range(N_LEVELS):
            lv[k]["cl"].append(s[f"l{k}_cluster"] + oc[k])
            lv[k]["ed"].append(s[f"l{k}_edges"] + oc[k])
            lv[k]["pos"].append(s[f"l{k}_pos"])
            if k < N_LEVELS - 1:
                lv[k]["par"].append(s[f"l{k}_parent"] + oc[k + 1])
        if energy and "G" in s:
            G.append(s["G"])
            dx.append(s["dx"])
            edofs.append(s["edofs"] + op)
        ov += nv
        op += nv + nf
        for k in range(N_LEVELS):
            oc[k] += s[f"l{k}_n"]
    out["feat"] = torch.cat(feats).to(device, dtype)
    out["edges"] = torch.cat(edges, dim=1).to(device)
    out["fixed_mask"] = torch.cat(fm).to(device)
    out["target"] = torch.cat(tgt).to(device, dtype)
    out["theta_p2"] = torch.cat(th).to(device, dtype)
    out["vert_idx"] = torch.cat(vidx).to(device)
    out["mid_idx"] = torch.cat(midx).to(device)
    out["sample_of_p2"] = torch.cat(sample_of_p2).to(device)
    out["n_p2"] = op
    out["n_samples"] = len(samples)
    for k in range(N_LEVELS):
        out[f"l{k}_cluster"] = torch.cat(lv[k]["cl"]).to(device)
        out[f"l{k}_edges"] = torch.cat(lv[k]["ed"], dim=1).to(device)
        out[f"l{k}_pos"] = torch.cat(lv[k]["pos"]).to(device, dtype)
        out[f"l{k}_n"] = oc[k]
        if k < N_LEVELS - 1:
            out[f"l{k}_parent"] = torch.cat(lv[k]["par"]).to(device)
    if G:
        out["G"] = torch.cat(G).to(device, dtype)
        out["dx"] = torch.cat(dx).to(device, dtype)
        out["edofs"] = torch.cat(edofs).to(device)
        out["elem_sample"] = torch.cat([torch.full((len(g),), i, dtype=torch.int64)
                                        for i, g in enumerate(G)]).to(device)
    return out


#: Boyutsuz düzlem gerilme D/E (ν = 0,3), Voigt [εxx, εyy, γxy]
def d_hat(nu=0.3, device="cpu", dtype=torch.float32):
    c = 1.0 / (1.0 - nu * nu)
    return torch.tensor([[c, c * nu, 0.0], [c * nu, c, 0.0], [0.0, 0.0, c * (1 - nu) / 2]],
                        device=device, dtype=dtype)


def energy_per_sample(u, b, Dh):
    """Σ_q dx·εᵀ D̂ ε, örnek başına (3 noktalı kuadratür, skaler P2 gradyanları)."""
    ul = u[b["edofs"]]                                    # (nel, 6, 2)
    g = torch.einsum("nai,nqaj->nqij", ul, b["G"])        # (nel, 3, 2, 2)
    eps = torch.stack([g[..., 0, 0], g[..., 1, 1], g[..., 0, 1] + g[..., 1, 0]], dim=-1)
    dens = torch.einsum("nqi,ij,nqj->nq", eps, Dh, eps)
    per_el = (dens * b["dx"]).sum(1)
    out = torch.zeros(b["n_samples"], dtype=u.dtype, device=u.device)
    return out.index_add_(0, b["elem_sample"], per_el)


def l2_per_sample(u, b):
    sq = (u ** 2).sum(1)
    out = torch.zeros(b["n_samples"], dtype=u.dtype, device=u.device)
    return out.index_add_(0, b["sample_of_p2"], sq)


# ---------------------------------------------------------------------------
# Sabit boyuta doldurma (MPS için). MPS her yeni tensör biçimi için işlem grafiği
# derleyip önbellekte tutuyor: değişken boyutlu grafiklerle bellek adım başına
# ~0,19 GB büyüdü ve eğitim 100–200 adımda "out of memory" ile düştü (ölçüldü,
# iki koşu). Biçim sabitken bellek 0,44 GB'da sabit kaldı. Çözüm: örnekleri birkaç
# boyut kovasının üst sınırına sahte (dummy) düğümlerle doldurmak. Sahte düğümler
# yalnız kendi aralarında bağlı (öz döngü), sol kenar maskesiyle çıktıları sıfır,
# hedefleri sıfır, enerji ağırlıkları sıfır: gerçek düğümlerin hesabına GİRMEZLER.
# ---------------------------------------------------------------------------

def sample_dims(s) -> Dict[str, int]:
    d = {"nv": s["nv"], "nf": s["nf"], "nel": int(s["G"].shape[0]) if "G" in s else 0}
    for k in range(N_LEVELS):
        d[f"n{k}"] = s[f"l{k}_n"]
        d[f"e{k}"] = int(s[f"l{k}_edges"].shape[1])
    return d


def pad_sample(s, cap: Dict[str, int]):
    nv, nf, NV, NF = s["nv"], s["nf"], cap["nv"], cap["nf"]
    assert all(sample_dims(s)[k] < cap[k] for k in cap), "örnek kovaya sığmıyor"
    o = {"theta": s["theta"], "nv": NV, "nf": NF}
    feat = torch.zeros(NV, s["feat"].shape[1]); feat[:nv] = s["feat"]; o["feat"] = feat
    ed = torch.full((2, NF), NV - 1, dtype=torch.int64); ed[:, :nf] = s["edges"]; o["edges"] = ed

    def p2(x, fill):
        shape = (NV + NF,) + tuple(x.shape[1:])
        y = torch.full(shape, fill, dtype=x.dtype)
        y[:nv] = x[:nv]
        y[NV:NV + nf] = x[nv:]
        return y
    o["fixed_mask"] = p2(s["fixed_mask"], True)
    o["target"] = p2(s["target"], 0.0)
    if "G" in s:
        nel, NEL = s["G"].shape[0], cap["nel"]
        G = torch.zeros((NEL,) + tuple(s["G"].shape[1:]), dtype=s["G"].dtype); G[:nel] = s["G"]
        dx = torch.zeros((NEL,) + tuple(s["dx"].shape[1:]), dtype=s["dx"].dtype); dx[:nel] = s["dx"]
        e = s["edofs"]
        e = torch.where(e < nv, e, e - nv + NV)
        edofs = torch.full((NEL, e.shape[1]), NV + NF - 1, dtype=torch.int64); edofs[:nel] = e
        o["G"], o["dx"], o["edofs"] = G, dx, edofs
    for k in range(N_LEVELS):
        nk, Nk = s[f"l{k}_n"], cap[f"n{k}"]
        ek, Ek = s[f"l{k}_edges"].shape[1], cap[f"e{k}"]
        pos = torch.zeros(Nk, 2); pos[:nk] = s[f"l{k}_pos"]; o[f"l{k}_pos"] = pos
        le = torch.full((2, Ek), Nk - 1, dtype=torch.int64); le[:, :ek] = s[f"l{k}_edges"]
        o[f"l{k}_edges"] = le
        cl = torch.full((NV,), Nk - 1, dtype=torch.int64); cl[:nv] = s[f"l{k}_cluster"]
        o[f"l{k}_cluster"] = cl
        o[f"l{k}_n"] = Nk
        if k < N_LEVELS - 1:
            Np = cap[f"n{k + 1}"]
            par = torch.full((Nk,), Np - 1, dtype=torch.int64); par[:nk] = s[f"l{k}_parent"]
            o[f"l{k}_parent"] = par
    return o
