"""
T1 operatör testi — ortak tanımlar (atılacak prototip).

Bu dosyada:
    - problem ailesinin SABİT parametreleri (aralıklar, malzeme, yük, mesh boyutu),
    - geometri + analiz kartı kurucu (spine_mesh hattını YALNIZ KULLANIR),
    - FEM montajı (scikit-fem; hakemle aynı form, sonuç hakemle karşılaştırılır),
    - klasik çözücüler (SuperLU, SA-AMG + PCG) ve sayaçlı PCG,
    - mesh → grafik dönüşümü (ağın girdisi).

Ön kayıt: onkayit/T1_operator_testi.md (3f84cfd). Sayılar koşudan önce burada
sabitlenir; test kümeleri eğitimde hiç kullanılmaz.
"""

from __future__ import annotations

import os
import sys
import time
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
import scipy.sparse as sp

SPINE_ROOT = "/Users/apple/Desktop/dosyalar/SPINE"
if SPINE_ROOT not in sys.path:
    sys.path.insert(0, SPINE_ROOT)

from spine_mesh.geometry import plate_with_hole          # noqa: E402
from spine_mesh.mesh import build_mesh                   # noqa: E402
from spine_mesh.card import check_card                   # noqa: E402
from spine_mesh.referees import skfem as ref             # noqa: E402

# ---------------------------------------------------------------------------
# Yollar
# ---------------------------------------------------------------------------
VERI_DIZINI = os.path.expanduser("~/SPINE-calisma/veri/t1")

# ---------------------------------------------------------------------------
# Fiziksel sabitler (SI). Ağ boyutsuz u·E/(σ0·W) öğrenir; bunlar yalnız ölçek.
# ---------------------------------------------------------------------------
W = 0.1            # panel genişliği (x yönü) [m]
THICKNESS = 0.002  # kalınlık [m]
E_MOD = 70e9       # Young modülü [Pa]
NU = 0.3           # Poisson oranı (ön kayıt: sabit 0,3)
SIGMA0 = 100e6     # çekme büyüklüğü [Pa]
U_SCALE = SIGMA0 * W / E_MOD   # boyutsuzlaştırma ölçeği [m]

# ---------------------------------------------------------------------------
# Parametre aralıkları — KOŞUDAN ÖNCE sabit (ön kayıt §2)
# ---------------------------------------------------------------------------
ASPECT_RANGE = (0.8, 1.2)        # H / W
R_ID_RANGE = (0.05, 0.15)        # r / W, görülmüş dağılım (eğitim, doğrulama, ID test)
R_OOD_RANGE = (0.17, 0.22)       # r / W, OOD test (eğitim aralığının DIŞINDA, üstünde)
CX_RANGE = (0.35, 0.65)          # cx / W
CY_RANGE = (0.40, 0.60)          # cy / H
THETA_DEG_RANGE = (0.0, 30.0)    # yük yönü θ

#: Küme boyutları ve tohumlar (ön kayıt: 400 / 50 / 100 / 50)
SPLITS = {"egitim": (400, 1), "dogrulama": (50, 2), "test_id": (100, 3), "test_ood": (50, 4)}

#: Mesh küresel eleman boyutu (W'ye oranla). Kalibrasyonla seçildi
#: (kalibrasyon.py, en iyi klasik çözüm ≥ 0,5 s ölçütü) — RAPOR §2.
MESH_SIZE_REL = 0.012

#: PCG durdurma: ‖r‖ ≤ PCG_RTOL·‖f‖ (ön kayıt: 1e-8 göreli rezidü).
PCG_RTOL = 1e-8
PCG_MAXITER = 2000


def sample_params(n: int, seed: int, r_range: Tuple[float, float]) -> np.ndarray:
    """n örnek parametre: sütunlar [aspect, r/W, cx/W, cy/H, θ_deg]."""
    rng = np.random.default_rng(seed)
    a = rng.uniform(*ASPECT_RANGE, n)
    r = rng.uniform(*r_range, n)
    cx = rng.uniform(*CX_RANGE, n)
    cy = rng.uniform(*CY_RANGE, n)
    th = rng.uniform(*THETA_DEG_RANGE, n)
    return np.stack([a, r, cx, cy, th], axis=1)


def split_params(name: str) -> np.ndarray:
    n, seed = SPLITS[name]
    rr = R_OOD_RANGE if name == "test_ood" else R_ID_RANGE
    return sample_params(n, seed, rr)


def make_card(theta_deg: float) -> dict:
    """Analiz kartı: sol kenar tutulu, sağ kenarda θ yönünde düzgün çekme."""
    th = np.deg2rad(theta_deg)
    return {
        "units": "SI", "analysis": "linear_static", "model": "plane_stress",
        "thickness": THICKNESS, "material": {"E": E_MOD, "nu": NU},
        "boundary": {
            "sol_kenar": {"type": "fixed"},
            "sag_kenar": {"type": "traction",
                          "t": [float(SIGMA0 * np.cos(th)), float(SIGMA0 * np.sin(th)), 0.0]},
            "alt_kenar": {"type": "free"},
            "ust_kenar": {"type": "free"},
            "delik": {"type": "free"},
        },
    }


def make_model(p: np.ndarray, size_rel: float = MESH_SIZE_REL):
    """Parametrelerden MeshModel (spine_mesh hattı, P2 eğri kenarlı)."""
    aspect, r, cx, cy, _ = map(float, p)
    H = aspect * W
    spec = plate_with_hole(W, H, r * W, (cx * W, cy * H))
    return build_mesh(spec, size=size_rel * W, order=2)


# ---------------------------------------------------------------------------
# FEM montajı (scikit-fem). Hakemle aynı zayıf form; birim testte hakemin
# u'suyla makine hassasiyetinde karşılaştırılır (test_ortak.py).
# ---------------------------------------------------------------------------

@dataclass
class FEM:
    K: sp.csr_matrix          # tam rijitlik (N×N), kısıtsız
    f: np.ndarray             # yük vektörü (N,)
    fixed: np.ndarray         # kısıtlı dereceler (sıfır değerli)
    free: np.ndarray          # serbest dereceler
    node_of_sdof: np.ndarray  # skaler P2 derecesi → MeshModel düğümü
    nv: int                   # köşe sayısı (skaler derece 0..nv-1)
    mesh: object              # scikit-fem MeshTri2
    doflocs: np.ndarray       # (2, N) derece konumları
    t_map: float              # MeshModel → scikit-fem çevirisi [s]
    t_asm: float              # montaj (K, f, kısıt) [s]


def assemble(model, card: dict, mapped=None) -> FEM:
    """K, f ve kısıt kümesi. `mapped` = önceden yapılmış to_skfem_mesh sonucu."""
    import skfem
    from skfem import Basis, BilinearForm, ElementVector, FacetBasis, LinearForm, asm
    from skfem.helpers import sym_grad

    t0 = time.perf_counter()
    if mapped is None:
        mapped = ref.to_skfem_mesh(model)
    mesh, vn, en = mapped
    t1 = time.perf_counter()

    dim = 2
    D = ref.elasticity_matrix(card)
    elem = ElementVector(skfem.ElementTriP2())
    basis = Basis(mesh, elem)

    @BilinearForm
    def stiffness(u, v, w):
        eu = ref._voigt(sym_grad(u), dim)
        ev = ref._voigt(sym_grad(v), dim)
        out = 0.0
        for i in range(3):
            for j in range(3):
                if D[i, j] != 0.0:
                    out = out + D[i, j] * eu[j] * ev[i]
        return out

    thick = float(card["thickness"])
    K = (asm(stiffness, basis) * thick).tocsr()
    f = np.zeros(basis.N)
    # facet numaraları: hakemin kendi çevirisi (_facet_index) kullanılır
    for name, bc in card["boundary"].items():
        if bc["type"] != "traction":
            continue
        tv = [float(c) for c in bc["t"][:dim]]
        fac = ref._facet_index(mesh, vn, model.boundary_sets[name], dim)
        fb = FacetBasis(mesh, elem, facets=fac)

        @LinearForm
        def surf(v, w, tv=tv):
            return sum(tv[i] * v[i] for i in range(dim))

        f += asm(surf, fb) * thick
    fixed_list = []
    for name, bc in card["boundary"].items():
        if bc["type"] == "fixed":
            fac = ref._facet_index(mesh, vn, model.boundary_sets[name], dim)
            fixed_list.append(np.asarray(basis.get_dofs(facets=fac).all(), dtype=np.int64))
    fixed = np.unique(np.concatenate(fixed_list))
    free = np.setdiff1d(np.arange(basis.N), fixed)
    t2 = time.perf_counter()
    node_of_sdof = np.concatenate([vn, en]).astype(np.int64)
    return FEM(K=K, f=f, fixed=fixed, free=free, node_of_sdof=node_of_sdof,
               nv=len(vn), mesh=mesh, doflocs=basis.doflocs, t_map=t1 - t0, t_asm=t2 - t1)


def u_nodes_to_dofs(u_nodes: np.ndarray, fem: FEM) -> np.ndarray:
    """(n_düğüm, 2) MeshModel sırası → (N,) scikit-fem derece vektörü (iç içe x,y)."""
    return u_nodes[fem.node_of_sdof].reshape(-1)


def dofs_to_u_nodes(x: np.ndarray, fem: FEM, n_nodes: int) -> np.ndarray:
    u = np.zeros((n_nodes, 2))
    u[fem.node_of_sdof] = x.reshape(-1, 2)
    return u


# ---------------------------------------------------------------------------
# Klasik çözücüler
# ---------------------------------------------------------------------------

def rigid_modes(doflocs_free: np.ndarray) -> np.ndarray:
    """2B rijit cisim yakın-sıfır uzayı (x, y ötelemesi + dönme), serbest derecelerde.
    doflocs_free: (2, n) derece konumları; çift indis x, tek indis y bileşeni."""
    n = doflocs_free.shape[1]
    B = np.zeros((n, 3))
    B[0::2, 0] = 1.0
    B[1::2, 1] = 1.0
    x = doflocs_free[0]
    y = doflocs_free[1]
    B[0::2, 2] = -y[0::2]
    B[1::2, 2] = x[1::2]
    return B


def amg_setup(Kff: sp.csr_matrix, B: np.ndarray):
    """SA-AMG kurulumu (pyamg), 2×2 blok, rijit cisim yakın-sıfır uzayı.
    Ayar kalibrasyonda 5 seçenek arasından en hızlısı (kurulum + çözüm): Jacobi
    prolongasyon yumuşatıcısı, simetrik blok Gauss–Seidel, güç eşiği θ = 0,02."""
    import pyamg
    A = sp.bsr_matrix(Kff, blocksize=(2, 2))
    ml = pyamg.smoothed_aggregation_solver(
        A, B=B, symmetry="hermitian", strength=("symmetric", {"theta": 0.02}),
        smooth="jacobi",
        presmoother=("block_gauss_seidel", {"sweep": "symmetric"}),
        postsmoother=("block_gauss_seidel", {"sweep": "symmetric"}),
        max_coarse=500)
    return ml


def pcg(A, b, M=None, x0=None, rtol=PCG_RTOL, maxiter=PCG_MAXITER, bnorm=None, callback=None):
    """Sayaçlı PCG. Durma: ‖b − A x‖₂ ≤ rtol·‖b‖₂ (b = sağ taraf, başlangıç rezidüsü DEĞİL).
    Döndürür: (x, iterasyon sayısı, son göreli rezidü)."""
    x = np.zeros_like(b) if x0 is None else x0.copy()
    r = b - A @ x
    bn = np.linalg.norm(b) if bnorm is None else bnorm
    rn = np.linalg.norm(r)
    if rn <= rtol * bn:
        return x, 0, rn / bn
    z = M(r) if M is not None else r
    p = z.copy()
    rz = r @ z
    for k in range(1, maxiter + 1):
        Ap = A @ p
        alpha = rz / (p @ Ap)
        x += alpha * p
        r -= alpha * Ap
        if callback is not None:
            callback(x, k)
        rn = np.linalg.norm(r)
        if rn <= rtol * bn:
            return x, k, rn / bn
        z = M(r) if M is not None else r
        rz_new = r @ z
        p = z + (rz_new / rz) * p
        rz = rz_new
    return x, maxiter, rn / bn


def solve_lu(Kff, fF, permc="MMD_AT_PLUS_A"):
    import scipy.sparse.linalg as sla
    lu = sla.splu(Kff.tocsc(), permc_spec=permc)
    return lu.solve(fF)


def solve_amg(Kff, fF, B, x0=None):
    ml = amg_setup(Kff, B)
    M = ml.aspreconditioner(cycle="V")
    x, it, rr = pcg(Kff, fF, M=M, x0=x0)
    return x, it, rr


# ---------------------------------------------------------------------------
# Mesh → grafik
# ---------------------------------------------------------------------------

#: Kaba seviyeler: ızgara hücre boyutu (W'ye oranla). Çok ölçekli uzun menzil.
#: En ince seviye hücresi W/48; üst seviyeler tamsayı bölmeyle (×3, ×4) → W/16, W/4.
#: Tamsayı bölme iç içeliği kayan nokta yuvarlamasından bağımsız garanti eder.
LEVEL_BASE = 48
LEVEL_DIVS = (1, 3, 12)

#: Sınır türleri (düğüm özniteliği, çok-sıcak): iç, sol (tutulu), sağ (yüklü),
#: alt/üst (serbest dış), delik (serbest iç)
BTYPES = ("sol_kenar", "sag_kenar", "alt_ust", "delik")


def build_graph(model, fem: FEM) -> Dict[str, np.ndarray]:
    """Ağın grafiği. Düğümler = P2 mesh'in köşeleri (scikit-fem köşe sırası),
    kenarlar = scikit-fem facet'leri (her kenarın orta düğümü = skaler derece nv+f).

    Döndürür (hepsi numpy):
        pos (nv,2)/W; feat (nv, 2+1+4); edges (2, nf) yönsüz; levels: her seviye
        için küme indisi (nv,) ve kaba kenarlar; fixed_node_mask (nv+nf,) P2 düğümleri.
    """
    mesh = fem.mesh
    nv = fem.nv
    p = np.asarray(mesh.p[:, :nv] if mesh.p.shape[1] >= nv else mesh.p, dtype=np.float64)
    pos = p.T / W
    edges = np.asarray(mesh.facets, dtype=np.int64)  # (2, nf) köşe numaraları
    nf = edges.shape[1]
    # sınır türü: MeshModel düğümünden köşe numarasına
    inv = np.full(len(model.points), -1, dtype=np.int64)
    inv[fem.node_of_sdof] = np.arange(len(fem.node_of_sdof))
    onehot = np.zeros((nv + nf, len(BTYPES) + 1))
    onehot[:, 0] = 1.0
    for k, name in enumerate(BTYPES):
        names = ("alt_kenar", "ust_kenar") if name == "alt_ust" else (name,)
        for nm in names:
            s = inv[model.set_nodes(nm)]
            onehot[s, k + 1] = 1.0
            onehot[s, 0] = 0.0
    fixed_mask = onehot[:, 1] > 0           # sol_kenar düğümleri (köşe + orta)
    feat = np.concatenate([pos, onehot[:nv]], axis=1)
    levels = []
    prev_cl = None
    ij0 = np.floor(pos * LEVEL_BASE).astype(np.int64)
    for div in LEVEL_DIVS:
        ij = ij0 // div
        key = ij[:, 0] * 100000 + ij[:, 1]
        _, cl = np.unique(key, return_inverse=True)
        ncl = int(cl.max()) + 1
        a, b = cl[edges[0]], cl[edges[1]]
        m = a != b
        pairs = np.unique(np.stack([np.minimum(a[m], b[m]), np.maximum(a[m], b[m])]), axis=1)
        cpos = np.zeros((ncl, 2))
        np.add.at(cpos, cl, pos)
        cpos /= np.bincount(cl, minlength=ncl)[:, None]
        lev = {"cluster": cl, "n": ncl, "edges": pairs, "pos": cpos}
        if prev_cl is not None:
            # bir önceki seviyenin kümesi → bu seviyenin kümesi (ızgaralar iç içe)
            parent = np.full(int(prev_cl.max()) + 1, -1, dtype=np.int64)
            parent[prev_cl] = cl
            # iç içelik denetimi: aynı alt kümenin bütün düğümleri aynı üst kümede
            assert np.all(parent[prev_cl] == cl), "seviyeler iç içe değil"
            levels[-1]["parent"] = parent
        levels.append(lev)
        prev_cl = cl
    return {"pos": pos, "feat": feat, "edges": edges, "levels": levels,
            "fixed_mask": fixed_mask, "nv": nv, "nf": nf}
