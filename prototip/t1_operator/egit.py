"""
T1 eğitimi (MPS float32). Yalnız 'egitim' (400) ve 'dogrulama' (50) kümeleri okunur;
test kümeleri bu betikte HİÇ açılmaz (normalizasyon istatistikleri dahil).

Kayıp (örnek başına, sonra ortalama):
    ‖e‖²_K̃ / ‖u‖²_K̃  +  ‖e‖²₂ / ‖u‖²₂ ,   e = û − u_hakem
    K̃: 3 noktalı kuadratürle şekil değiştirme enerjisi (birim testte hakem enerjisiyle
    1e-3 içinde). Birinci terim O1'in ölçtüğü göreli enerji normu hatasının karesidir.

Kullanım:  python egit.py <bütçe_dk> [toplu_iş]
Kontrol noktaları: VERI_DIZINI/ckpt_son.pt (her 5 dönemde), ckpt_en_iyi.pt (doğrulamada en iyi)
Günlük: VERI_DIZINI/egitim_gunlugu.jsonl
"""
import glob
import json
import math
import os
import sys
import time

import numpy as np
import torch

import model as M
import ortak as O

SEED = 0
LR_MAX = 1e-3
LR_MIN = 1e-5
WARMUP = 100
VAL_EVERY = 2
CKPT_EVERY = 5


def files(split):
    return sorted(glob.glob(f"{O.VERI_DIZINI}/{split}/*.npz"))


def norm_stats(train):
    """Eğitim kümesinden: konum ort/std, seviye başına ortalama kenar boyu, çıktı std."""
    pos = torch.cat([s["feat"][:, :2] for s in train])
    fm = torch.zeros(train[0]["feat"].shape[1])
    fs = torch.ones(train[0]["feat"].shape[1])
    fm[:2] = pos.mean(0)
    fs[:2] = pos.std(0)
    scales = []
    e = [s["feat"][s["edges"][1], :2] - s["feat"][s["edges"][0], :2] for s in train]
    scales.append(torch.cat(e).norm(dim=1).mean())
    for k in range(M.N_LEVELS):
        e = [s[f"l{k}_pos"][s[f"l{k}_edges"][1]] - s[f"l{k}_pos"][s[f"l{k}_edges"][0]] for s in train]
        scales.append(torch.cat(e).norm(dim=1).mean())
    tgt = torch.cat([s["target"] for s in train])
    return fm, fs, torch.stack(scales), tgt.std(0)


def loss_fn(net, b, Dh):
    u = net(b)
    e = u - b["target"]
    rel_e = M.energy_per_sample(e, b, Dh) / M.energy_per_sample(b["target"], b, Dh)
    rel_l = M.l2_per_sample(e, b) / M.l2_per_sample(b["target"], b)
    return (rel_e + rel_l).mean(), rel_e.detach(), rel_l.detach()


N_BUCKETS = 4


def make_buckets(train):
    """Eğitim örneklerini köşe sayısına göre 4 eşit kovaya böler; kova üst sınırı =
    kovadaki en büyük boyut + 1 (en az bir sahte yuva). Döndürür: (kova listesi, sınırlar)."""
    order = np.argsort([s["nv"] for s in train])
    groups = np.array_split(order, N_BUCKETS)
    caps = []
    for g in groups:
        dims = [M.sample_dims(train[i]) for i in g]
        caps.append({k: max(d[k] for d in dims) + 1 for k in dims[0]})
    return [list(map(int, g)) for g in groups], caps


def pad_to_bucket(s, caps, overflow=None):
    d = M.sample_dims(s)
    for c in caps:
        if all(d[k] < c[k] for k in c):
            return M.pad_sample(s, c)
    return M.pad_sample(s, overflow)


@torch.no_grad()
def evaluate(net, data, dev, Dh, bs=1):
    net.eval()
    re, rl = [], []
    for i in range(0, len(data), bs):
        b = M.collate(data[i:i + bs], dev)
        _, a, c = loss_fn(net, b, Dh)
        re.append(a.sqrt().cpu())
        rl.append(c.sqrt().cpu())
    net.train()
    re = torch.cat(re).numpy()
    rl = torch.cat(rl).numpy()
    return {"E_med": float(np.median(re)), "E_p90": float(np.quantile(re, 0.9)),
            "E_max": float(re.max()), "L2_med": float(np.median(rl))}


def main(budget_min: float, bs: int = 4):
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    t_load = time.time()
    train = [M.load_sample(f) for f in files("egitim")]
    val = [M.load_sample(f) for f in files("dogrulama")]
    assert len(train) == 400 and len(val) == 50, (len(train), len(val))
    print(f"yüklendi: {len(train)} eğitim, {len(val)} doğrulama, {time.time() - t_load:.1f}s", flush=True)

    net = M.T1Net()
    fm, fs, es, os_ = norm_stats(train)          # dolgu ÖNCESİ, yalnız eğitim kümesi
    groups, caps = make_buckets(train)
    vdims = [M.sample_dims(v) for v in val]
    overflow = {k: max(d[k] for d in vdims) + 1 for k in vdims[0]}
    padded = [None] * len(train)
    for g, c in zip(groups, caps):          # her örnek KENDİ kovasının sınırına (biçim sabit)
        for i in g:
            padded[i] = M.pad_sample(train[i], c)
    train = padded
    val = [pad_to_bucket(v, caps, overflow) for v in val]
    print("kovalar (nv sınırı):", [c["nv"] for c in caps], "taşma", overflow["nv"], flush=True)
    net.feat_mean.copy_(fm); net.feat_std.copy_(fs)
    net.edge_scale.copy_(es); net.out_scale.copy_(os_)
    net = net.to(dev)
    Dh = M.d_hat(device=dev)
    opt = torch.optim.AdamW(net.parameters(), lr=LR_MAX, weight_decay=0.0)
    print("parametre:", M.n_params(net), "edge_scale", es.tolist(), "out_scale", os_.tolist(), flush=True)

    ck_last = f"{O.VERI_DIZINI}/ckpt_son.pt"
    ck_best = f"{O.VERI_DIZINI}/ckpt_en_iyi.pt"
    log_path = f"{O.VERI_DIZINI}/egitim_gunlugu.jsonl"
    state = {"epoch": 0, "step": 0, "elapsed": 0.0, "best": math.inf, "total_steps": None}
    if os.path.exists(ck_last):
        ck = torch.load(ck_last, map_location=dev, weights_only=False)
        net.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); state = ck["state"]
        print("kaldığı yerden:", state, flush=True)

    budget = budget_min * 60.0
    steps_per_epoch = sum(len(g) // bs for g in groups)
    rng = np.random.default_rng(SEED + state["epoch"])
    t_start = time.time() - state["elapsed"]
    while True:
        t_ep = time.time()
        # her kovada karıştır, 4'lü topla; toplar arası sırayı karıştır (biçim sayısı = kova sayısı)
        batches = []
        for g in groups:
            gp = rng.permutation(g)
            batches += [gp[j:j + bs] for j in range(0, len(gp) - bs + 1, bs)]
        batches = [batches[i] for i in rng.permutation(len(batches))]
        tot = 0.0
        for idx in batches:
            if state["total_steps"] is None:
                lr = LR_MAX * min(1.0, (state["step"] + 1) / WARMUP)
            else:
                frac = min(1.0, state["step"] / state["total_steps"])
                lr = LR_MIN + 0.5 * (LR_MAX - LR_MIN) * (1 + math.cos(math.pi * frac))
                lr *= min(1.0, (state["step"] + 1) / WARMUP)
            for g in opt.param_groups:
                g["lr"] = lr
            b = M.collate([train[i] for i in idx], dev)
            loss, _, _ = loss_fn(net, b, Dh)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            tot += float(loss.detach())
            state["step"] += 1
            if dev.type == "mps" and state["step"] % 50 == 0:
                torch.mps.empty_cache()
        state["epoch"] += 1
        ep_time = time.time() - t_ep
        state["elapsed"] = time.time() - t_start
        if state["total_steps"] is None:
            # ilk dönemin süresinden toplam adım sayısı (kosinüs takvimi bütçeye oturur)
            n_ep = max(2, int(budget / (ep_time * 1.08)))
            state["total_steps"] = n_ep * steps_per_epoch
        rec = {"epoch": state["epoch"], "step": state["step"], "loss": tot / steps_per_epoch,
               "lr": lr, "ep_s": ep_time, "elapsed_s": state["elapsed"]}
        if dev.type == "mps":
            rec["mps_gb"] = torch.mps.driver_allocated_memory() / 2 ** 30
        done = state["step"] >= state["total_steps"] or state["elapsed"] > budget
        if state["epoch"] % VAL_EVERY == 0 or done:
            v = evaluate(net, val, dev, Dh)
            rec.update({"val_" + k: x for k, x in v.items()})
            if v["E_med"] < state["best"]:
                state["best"] = v["E_med"]
                torch.save({"model": net.state_dict(), "state": state, "val": v}, ck_best)
        with open(log_path, "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        print(json.dumps({k: (round(x, 5) if isinstance(x, float) else x) for k, x in rec.items()}), flush=True)
        if state["epoch"] % CKPT_EVERY == 0 or done:
            torch.save({"model": net.state_dict(), "opt": opt.state_dict(), "state": state}, ck_last)
        if done:
            break
    print("eğitim bitti:", round(state["elapsed"] / 60, 2), "dk; en iyi doğrulama E_med", state["best"])


if __name__ == "__main__":
    main(float(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 4)
