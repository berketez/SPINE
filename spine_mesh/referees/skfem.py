"""
scikit-fem hakem köprüsü — doğrusal statik elastisite, bellek içinde.

    solve(model: MeshModel, card: dict) -> SolveResult

Ne yapar (Berke için kısa):
    Aynı mesh'i scikit-fem'in kendi veri yapısına çevirir, rijitlik
    matrisini (K), yük vektörünü (f) ve sınır koşullarını scikit-fem'in
    kendi araçlarıyla kurar, K u = f'yi çözer ve sonucu MeshModel düğüm
    sırasına geri yazar. CalculiX köprüsüyle HİÇBİR yük/sınır koşulu kodu
    paylaşmaz; iki hakemin birbirini tutması ancak böyle bir anlam taşır.

Eleman eşlemesi:
    triangle  → ElementTriP1 (vektör)     tetra   → ElementTetP1
    triangle6 → ElementTriP2 (vektör)     tetra10 → ElementTetP2
    İkinci derece mesh'te geometri de ikinci derecedir (MeshTri2/MeshTet2,
    izoparametrik): eğri kenarlı elemanda orta düğüm eğrinin üstündedir,
    CalculiX'in C3D10/CPE6 elemanı da aynı izoparametrik eşlemeyi kullanır.

Düğüm sırası çevirisi (bu köprünün kendi çevirisi):
    scikit-fem serbestlik derecelerini önce KÖŞELERE, sonra KENARLARA
    numaralar (2B'de kenar = sınır elemanı "facet", 3B'de "edge"). Bizim
    düğümlerimiz VTK sırasındadır. Çeviri:
      - köşe düğümleri → scikit-fem köşe numarası (sıralı tekil liste),
      - orta düğüm → bağladığı iki köşenin (küçük, büyük) çifti üzerinden
        scikit-fem kenar numarası (MIDSIDE_EDGES tablosundan).
    Eşleşmeyen ya da iki kez eşleşen orta düğüm hata verir.

Malzeme (D matrisi, Voigt gösterimi, mühendislik kayma şekil değiştirmesi):
    düzlem gerilme:  D = E/(1−ν²) · [[1, ν, 0], [ν, 1, 0], [0, 0, (1−ν)/2]]
                     ε = [εxx, εyy, γxy];  rijitlik, yük ve tepki × kalınlık
    3B:              D = λ·(1·1ᵀ) + μ·diag(2,2,2,1,1,1) üst blokta;
                     λ = Eν/((1+ν)(1−2ν)), μ = E/(2(1+ν));
                     ε = [εxx, εyy, εzz, γyz, γxz, γxy]

Sınır koşulları:
    fixed / symmetry / displacement → kümenin sınır elemanlarına ait
        bütün serbestlik dereceleri `basis.get_dofs(facets)` ile alınır
        (köşe + kenar dereceleri), istenen bileşen sabitlenir. Sıfırdan
        farklı verilmiş yer değiştirme `condense(K, f, x=x, D=D)` ile girer.
    traction → FacetBasis üzerinde ∫ t·v dA (2B'de × kalınlık): tutarlı
        (consistent) düğüm yükü, scikit-fem'in kendi yüzey integrali.
    body_force → ∫ b·v dV (2B'de × kalınlık).

Çıktılar:
    u        (n_düğüm, dim); elemana bağlı olmayan düğümde 0.
    reaction küme → Σ (K u − f) kümenin KISITLADIĞI dereceler üzerinden.
             Bu "mesnet tepkisi"dir: mesnedin cisme uyguladığı kuvvet.
             İki kısıt kümesinin ortak düğümündeki ortak bileşen her iki
             kümede de sayılır (meta['shared_constrained_dofs'] > 0 ise);
             tekil toplam meta['reaction_total']'dadır.
    energy   ½ uᵀ K u (sıfırdan farklı verilmiş yer değiştirme varsa da
             doğru: u bütün derecelerin yer değiştirmesidir, K tam matristir).
    wall_time_s  montaj + sınır koşulu + çözüm (mesh çevirisi dahil).
    meta     sürüm, eleman, reaction_total, applied_load_total,
             equilibrium_residual (|Σtepki + Σyük| / |Σyük|), uyarılar.
"""

from __future__ import annotations

import time
from dataclasses import replace
from typing import Dict, Tuple

import numpy as np

from spine_mesh.model import MIDSIDE_EDGES, MeshModel, SolveResult
from spine_mesh.referees._common import CONSTRAINT_TYPES, used_nodes, validate

#: Köşe düğümü sayısı (eleman türüne göre).
_N_CORNERS = {"triangle": 3, "triangle6": 3, "tetra": 4, "tetra10": 4}


# ---------------------------------------------------------------------------
# Malzeme
# ---------------------------------------------------------------------------

def elasticity_matrix(card: dict) -> np.ndarray:
    """Voigt D matrisi (yukarıdaki docstring). Düzlem gerilmede 3×3, 3B'de 6×6."""
    E = float(card["material"]["E"])
    nu = float(card["material"]["nu"])
    if card["model"] == "plane_stress":
        c = E / (1.0 - nu * nu)
        return c * np.array([[1.0, nu, 0.0],
                             [nu, 1.0, 0.0],
                             [0.0, 0.0, (1.0 - nu) / 2.0]])
    lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    mu = E / (2.0 * (1.0 + nu))
    D = np.zeros((6, 6))
    D[:3, :3] = lam
    D[:3, :3] += 2.0 * mu * np.eye(3)
    D[3:, 3:] = mu * np.eye(3)
    return D


def _voigt(eps, dim: int):
    """Şekil değiştirme tensöründen Voigt vektörü (mühendislik kayması)."""
    if dim == 2:
        return [eps[0, 0], eps[1, 1], 2.0 * eps[0, 1]]
    return [eps[0, 0], eps[1, 1], eps[2, 2],
            2.0 * eps[1, 2], 2.0 * eps[0, 2], 2.0 * eps[0, 1]]


# ---------------------------------------------------------------------------
# Mesh çevirisi (MeshModel → scikit-fem)
# ---------------------------------------------------------------------------

def to_skfem_mesh(model: MeshModel):
    """MeshModel'i scikit-fem mesh'ine çevirir.

    Döndürür: (mesh, vertex_nodes, edge_nodes)
        vertex_nodes[k] = scikit-fem köşesi k'nin MeshModel düğümü
        edge_nodes[k]   = scikit-fem kenarı k'nin orta düğümü (P2), P1'de None
    """
    import skfem

    ct = model.cell_type
    dim = model.dim
    cells = np.asarray(model.cells, dtype=np.int64)
    pts = np.asarray(model.points, dtype=np.float64)
    nc = _N_CORNERS[ct]

    vertex_nodes = np.unique(cells[:, :nc])
    inv = np.full(len(pts), -1, dtype=np.int64)
    inv[vertex_nodes] = np.arange(len(vertex_nodes))
    p = np.ascontiguousarray(pts[vertex_nodes, :dim].T)
    t = np.ascontiguousarray(inv[cells[:, :nc]].T)

    linear_cls = skfem.MeshTri1 if dim == 2 else skfem.MeshTet1
    m1 = linear_cls(p, t)
    if ct in ("triangle", "tetra"):
        return m1, vertex_nodes, None

    # İkinci derece: önce düz kenarlı kuadratik mesh (kenar ortası), sonra
    # kenar düğümlerinin yerine MeshModel'deki gerçek orta düğümler yazılır.
    quad_cls = skfem.MeshTri2 if dim == 2 else skfem.MeshTet2
    m2 = quad_cls.from_mesh(m1)
    pair_to_mid: Dict[Tuple[int, int], int] = {}
    for loc, (a, b) in MIDSIDE_EDGES[ct].items():
        va, vb, mid = cells[:, a], cells[:, b], cells[:, loc]
        for x, y, m in zip(np.minimum(va, vb), np.maximum(va, vb), mid):
            key = (int(x), int(y))
            if pair_to_mid.setdefault(key, int(m)) != int(m):
                raise ValueError(f"Kenar {key} iki farklı orta düğüme bağlı.")

    edges = m2.facets if dim == 2 else m2.edges        # (2, n_kenar), köşe no
    # Skaler P2'nin kenar derecesi: köşe derecelerinden sonra kenar sırasıyla.
    sbasis = skfem.Basis(m2, skfem.ElementTriP2() if dim == 2 else skfem.ElementTetP2())
    edge_dof = (sbasis.facet_dofs if dim == 2 else sbasis.edge_dofs)[0]
    n_edges = edges.shape[1]
    edge_nodes = np.empty(n_edges, dtype=np.int64)
    for k in range(n_edges):
        a, b = vertex_nodes[edges[0, k]], vertex_nodes[edges[1, k]]
        key = (int(min(a, b)), int(max(a, b)))
        if key not in pair_to_mid:
            raise ValueError(f"scikit-fem kenarı {key} için orta düğüm yok.")
        edge_nodes[k] = pair_to_mid[key]
    if len(set(edge_nodes.tolist())) != len(pair_to_mid):
        raise ValueError("Orta düğüm sayısı scikit-fem kenar sayısıyla uyuşmuyor.")

    doflocs = m2.doflocs.copy()
    doflocs[:, edge_dof] = pts[edge_nodes, :dim].T
    return replace(m2, doflocs=doflocs), vertex_nodes, edge_nodes


def _facet_index(mesh, vertex_nodes: np.ndarray, conn: np.ndarray, dim: int) -> np.ndarray:
    """Sınır kümesinin satırlarını scikit-fem sınır elemanı numarasına çevirir
    (köşe düğümlerinin sıralı demeti üzerinden)."""
    n_vert_facet = dim  # 2B: kenarın 2 köşesi, 3B: yüzün 3 köşesi
    inv = {int(n): k for k, n in enumerate(vertex_nodes)}
    lookup = {tuple(col): k for k, col in enumerate(np.sort(mesh.facets, axis=0).T.tolist())}
    out = np.empty(len(conn), dtype=np.int64)
    for r, row in enumerate(np.asarray(conn)[:, :n_vert_facet]):
        try:
            key = tuple(sorted(inv[int(n)] for n in row))
        except KeyError as exc:
            raise ValueError(f"Sınır elemanı {row.tolist()} elemana bağlı olmayan düğüm içeriyor.") from exc
        if key not in lookup:
            raise ValueError(f"Sınır elemanı {row.tolist()} mesh'te bir yüz/kenar değil.")
        out[r] = lookup[key]
    return np.unique(out)


# ---------------------------------------------------------------------------
# Çözüm
# ---------------------------------------------------------------------------

def solve(model: MeshModel, card: dict) -> SolveResult:
    """Kartı scikit-fem ile çözer (bkz. modül açıklaması)."""
    validate(model, card)
    import skfem
    from skfem import Basis, BilinearForm, ElementVector, FacetBasis, LinearForm, asm
    from skfem.helpers import sym_grad

    dim = model.dim
    ct = model.cell_type
    thick = float(card["thickness"]) if dim == 2 else 1.0
    D = elasticity_matrix(card)
    warnings = []

    t_start = time.perf_counter()
    mesh, vertex_nodes, edge_nodes = to_skfem_mesh(model)
    base = {"triangle": skfem.ElementTriP1, "triangle6": skfem.ElementTriP2,
            "tetra": skfem.ElementTetP1, "tetra10": skfem.ElementTetP2}[ct]()
    elem = ElementVector(base)
    basis = Basis(mesh, elem)

    @BilinearForm
    def stiffness(u, v, w):
        eu = _voigt(sym_grad(u), dim)
        ev = _voigt(sym_grad(v), dim)
        out = 0.0
        for i in range(len(eu)):
            for j in range(len(eu)):
                if D[i, j] != 0.0:
                    out = out + D[i, j] * eu[j] * ev[i]
        return out

    K = asm(stiffness, basis) * thick
    f = np.zeros(basis.N)

    bf = card.get("body_force")
    if bf is not None and any(float(c) != 0.0 for c in bf[:dim]):
        b = [float(c) for c in bf[:dim]]

        @LinearForm
        def body(v, w):
            return sum(b[i] * v[i] for i in range(dim))

        f += asm(body, basis) * thick

    facets = {name: _facet_index(mesh, vertex_nodes, conn, dim)
              for name, conn in model.boundary_sets.items()}

    for name, bc in card["boundary"].items():
        if bc["type"] != "traction":
            continue
        tv = [float(c) for c in bc["t"][:dim]]
        if not any(tv):
            continue
        fb = FacetBasis(mesh, elem, facets=facets[name])

        @LinearForm
        def surf(v, w, tv=tv):
            return sum(tv[i] * v[i] for i in range(dim))

        f += asm(surf, fb) * thick

    # Kısıtlar: küme → {bileşen: dereceler}; değer x'e yazılır.
    x = np.zeros(basis.N)
    fixed_mask = np.zeros(basis.N, dtype=bool)
    set_dofs: Dict[str, Dict[int, np.ndarray]] = {}
    for name, bc in card["boundary"].items():
        kind = bc["type"]
        if kind not in CONSTRAINT_TYPES:
            continue
        view = basis.get_dofs(facets=facets[name])
        if kind == "fixed":
            comps = {c: 0.0 for c in range(dim)}
        elif kind == "symmetry":
            comps = {int(np.argmax(np.abs(bc["normal"]))): 0.0}
        else:
            comps = {c: float(v) for c, v in enumerate(bc["u"][:dim]) if v is not None}
        set_dofs[name] = {}
        for c, val in comps.items():
            dofs = np.asarray(view.all(f"u^{c + 1}"), dtype=np.int64)
            x[dofs] = val
            fixed_mask[dofs] = True
            set_dofs[name][c] = dofs
    D_all = np.flatnonzero(fixed_mask)

    x = skfem.solve(*skfem.condense(K, f, x=x, D=D_all))
    wall = time.perf_counter() - t_start

    # Sonuçları MeshModel düğüm sırasına yaz.
    u = np.zeros((len(model.points), dim))
    u[vertex_nodes] = x[basis.nodal_dofs].T
    if edge_nodes is not None:
        edofs = basis.facet_dofs if dim == 2 else basis.edge_dofs
        u[edge_nodes] = x[edofs].T

    Kx = K @ x
    r = Kx - f
    reaction = {}
    count = np.zeros(basis.N, dtype=np.int64)
    for name, by_comp in set_dofs.items():
        R = np.zeros(dim)
        for c, dofs in by_comp.items():
            R[c] = r[dofs].sum()
            count[dofs] += 1
        reaction[name] = R
    shared = int(np.count_nonzero(count > 1))
    if shared:
        warnings.append(f"{shared} kısıtlı derece birden çok kümede; tepkisi her kümede sayıldı.")

    comp = np.empty(basis.N, dtype=np.int64)
    comp[basis.nodal_dofs] = np.arange(dim)[:, None]
    if edge_nodes is not None:
        comp[(basis.facet_dofs if dim == 2 else basis.edge_dofs)] = np.arange(dim)[:, None]
    reaction_total = np.bincount(comp[D_all], weights=r[D_all], minlength=dim)
    applied_total = np.bincount(comp, weights=f, minlength=dim)
    scale = max(np.linalg.norm(applied_total), np.linalg.norm(reaction_total), 1e-300)

    n_orphan = len(model.points) - len(used_nodes(model))
    if n_orphan:
        warnings.append(f"{n_orphan} düğüm hiçbir elemana bağlı değil; u = 0 yazıldı.")

    return SolveResult(
        solver=f"scikit-fem-{skfem.__version__}",
        mesh_id=model.mesh_id,
        u=u,
        reaction=reaction,
        energy=float(0.5 * x @ Kx),
        wall_time_s=wall,
        meta={
            "skfem_version": skfem.__version__,
            "element": f"ElementVector({type(base).__name__})",
            "n_dofs": int(basis.N),
            "n_constrained_dofs": int(len(D_all)),
            "reaction_total": reaction_total,
            "applied_load_total": applied_total,
            "equilibrium_residual": float(np.linalg.norm(reaction_total + applied_total) / scale),
            "shared_constrained_dofs": shared,
            "orphan_nodes": n_orphan,
            "warnings": warnings,
        },
    )


__all__ = ["solve", "elasticity_matrix", "to_skfem_mesh"]
