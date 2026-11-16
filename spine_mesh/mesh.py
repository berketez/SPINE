"""
Mesh üretimi ve denetimi: GeometrySpec → gmsh mesh → MeshModel.

Akış (`build_mesh`):
    1. gmsh oturumu açılır, geometri kurulur, sınır kümeleri tanımlanır.
    2. Eleman boyutu ayarlanır: küresel boyut + eğri sınırlar (delik, çentik
       dibi, köşe yuvarlatması) ve keskin köşeler çevresinde sıklaştırma.
    3. Mesh üretilir (birinci ya da ikinci derece; üçgen / dörtyüzlü).
    4. Düğümler ve elemanlar gmsh'ten alınır, düğüm sırası VTK sırasına
       çevrilir (`model.MIDSIDE_EDGES`).
    5. Sınır elemanları ELEMAN BAĞLANTISINDAN çıkarılır ve gmsh'in fiziksel
       gruplarıyla eşlenir; kümesiz sınır elemanı hatadır.
    6. Denetimler: ters dönmüş eleman (Jacobian ≤ 0) → hata; kalite raporu.
    7. Mesh kimliği hesaplanır; diziler salt okunur yapılır.

Denetimler (`check_mesh`, `quality_report`, `mesh_measure`) gmsh'e değil
yalnız numpy'ye dayanır ve her MeshModel'e uygulanabilir — gmsh'in kendi
hakkında verdiği rapora değil, bağımsız hesaba bakılır.

Kalite eşiği kararı (plan §3.3 adım 6, "eşik altı hata mı uyarı mı"):
İKİ eşik var.
    - Yarıçap oranı < 0,1 → HATA. Bu elemanlar fiilen yozdur; sonucu tek
      başına bozar ve kullanıcı bunu çözümden anlayamaz. Çözücüye gitmemeli.
    - 0,1 ≤ oran < 0,3 → açık UYARI (`MeshQualityWarning`), mesh üretilir.
      Sağlıklı bir dörtyüzlü mesh'te en kötü eleman bu bölgeye düşebilir
      (plan probunda 0,28); bunu hata yapmak geçerli mesh'leri reddederdi.
    - Jacobian ≤ 0 (ters dönmüş eleman) her zaman HATA.
Eşikler `constants.py`'dedir; hata eşiği `min_quality` ile değiştirilebilir.
"""

from __future__ import annotations

import os
import warnings
from typing import Dict, Mapping, Optional, Tuple

import gmsh
import numpy as np

from .boundary import (assign_boundary_sets, boundary_loops, boundary_shells,
                       check_boundary_cover)
from .constants import (DISTANCE_SAMPLING, ELEMENTS_PER_CIRCLE,
                        MIN_JACOBIAN_RATIO, PLANAR_RTOL, QUALITY_ERROR,
                        QUALITY_WARN, REFINE_RATIO)
from .geometry import (GeometrySpec, RealizedGeometry, gmsh_session, realize,
                       session_messages)
from .identity import compute_mesh_id
from .model import CELL_TYPES, FACET_TYPES, MIDSIDE_EDGES, MeshModel


class MeshError(RuntimeError):
    """Mesh üretilemedi ya da denetimden geçmedi."""


class MeshQualityWarning(UserWarning):
    """Mesh üretildi ama en kötü elemanın kalitesi uyarı eşiğinin altında."""


# ===========================================================================
# Düğüm sırası: gmsh → VTK
# ===========================================================================

#: gmsh'in eleman düğüm sırasından VTK (meshio) sırasına sütun dizilimi:
#: vtk_hücre = gmsh_hücre[:, GMSH_TO_VTK[tür]].
#: Üçgenlerde ve birinci derece dörtyüzlüde iki sıra aynıdır. İkinci derece
#: dörtyüzlüde gmsh son iki kenar ortasını (2-3), (1-3) sırasıyla verir;
#: VTK (1-3), (2-3) ister [ölçüm: düz kenarlı mesh'te orta düğüm–köşe çifti
#: eşlemesi]. tests/mesh/test_hat_dugum_sirasi.py bu çeviriyi kanıtlar.
GMSH_TO_VTK = {
    "triangle": (0, 1, 2),
    "triangle6": (0, 1, 2, 3, 4, 5),
    "tetra": (0, 1, 2, 3),
    "tetra10": (0, 1, 2, 3, 4, 5, 6, 7, 9, 8),
}

#: (boyut, derece) → eleman türü.
_CELL_TYPE_OF = {(2, 1): "triangle", (2, 2): "triangle6",
                 (3, 1): "tetra", (3, 2): "tetra10"}


def _flip_permutation(cell_type: str) -> Tuple[int, ...]:
    """Elemanın yönünü ters çeviren düğüm dizilimi (1. ve 2. köşe yer değiştirir).

    Orta düğümlerin yeni yeri `MIDSIDE_EDGES` tablosundan türetilir; elle
    ikinci bir tablo yazılmaz.
    """
    dim, n_nodes = CELL_TYPES[cell_type]
    corners = list(range(dim + 1))
    corners[1], corners[2] = corners[2], corners[1]
    perm = list(corners)
    if cell_type in MIDSIDE_EDGES:
        mid_of = {frozenset(pair): mid for mid, pair in MIDSIDE_EDGES[cell_type].items()}
        for mid in range(dim + 1, n_nodes):
            a, b = MIDSIDE_EDGES[cell_type][mid]
            perm.append(mid_of[frozenset((corners[a], corners[b]))])
    return tuple(perm)


# ===========================================================================
# Eleman matematiği (numpy): şekil işlevleri, Jacobian, ölçü, kalite
# ===========================================================================
#
# Simpleks elemanlarda doğal koordinatlar barisantrik koordinatlardır:
# λ0 + λ1 + … = 1, her λ bir köşede 1, karşı kenar/yüzde 0.
#   Birinci derece:  N_i = λ_i
#   İkinci derece:   köşe i:           N_i   = λ_i (2λ_i − 1)
#                    (a, b) kenar ortası: N_mid = 4 λ_a λ_b
# Jacobian J = ∂x/∂ξ, ξ = (λ1, λ2[, λ3]); det J > 0 elemanın ters dönmediğini
# gösterir, ∫ det J dξ elemanın alanı/hacmidir.

def _shape_gradients(cell_type: str, bary: np.ndarray) -> np.ndarray:
    """Şekil işlevlerinin ξ'ye göre türevleri: (n_nokta, n_düğüm, boyut)."""
    dim, n_nodes = CELL_TYPES[cell_type]
    q = bary.shape[0]
    d_lambda = np.zeros((q, n_nodes, dim + 1))
    if cell_type in MIDSIDE_EDGES:
        for i in range(dim + 1):
            d_lambda[:, i, i] = 4.0 * bary[:, i] - 1.0
        for mid, (a, b) in MIDSIDE_EDGES[cell_type].items():
            d_lambda[:, mid, a] = 4.0 * bary[:, b]
            d_lambda[:, mid, b] = 4.0 * bary[:, a]
    else:
        for i in range(dim + 1):
            d_lambda[:, i, i] = 1.0
    # λ0 = 1 − Σξ  ⇒  ∂N/∂ξ_j = ∂N/∂λ_{j+1} − ∂N/∂λ_0
    return d_lambda[:, :, 1:] - d_lambda[:, :, :1]


def _quadrature(dim: int) -> Tuple[np.ndarray, np.ndarray]:
    """det J'yi TAM integre eden kareleme: (barisantrik noktalar, ağırlıklar).

    İkinci derece üçgende det J ikinci, ikinci derece dörtyüzlüde üçüncü
    derece polinomdur; kurallar bu dereceleri tam integre eder
    (tests/mesh/test_hat_alan.py tek terimlilerle sınar).
    """
    if dim == 2:
        # Kenar ortaları kuralı, 2. derece tam. Ağırlık toplamı 1/2 (birim üçgen alanı).
        pts = np.array([[0.5, 0.5, 0.0], [0.0, 0.5, 0.5], [0.5, 0.0, 0.5]])
        return pts, np.full(3, 1.0 / 6.0)
    # Keast 5 nokta, 3. derece tam. Ağırlık toplamı 1/6 (birim dörtyüzlü hacmi).
    pts = np.full((5, 4), 1.0 / 6.0)
    pts[0] = 0.25
    for i in range(4):
        pts[i + 1, i] = 0.5
    weights = np.array([-2.0 / 15.0] + [3.0 / 40.0] * 4)
    return pts, weights


def _check_points(cell_type: str) -> np.ndarray:
    """Jacobian işaretinin bakıldığı noktalar: köşeler, kenar ortaları, ağırlık merkezi."""
    dim = CELL_TYPES[cell_type][0]
    n = dim + 1
    pts = [np.eye(n)[i] for i in range(n)]
    pts += [0.5 * (np.eye(n)[i] + np.eye(n)[j]) for i in range(n) for j in range(i + 1, n)]
    pts.append(np.full(n, 1.0 / n))
    return np.array(pts)


def jacobian_determinants(points: np.ndarray, cells: np.ndarray, cell_type: str,
                          bary: np.ndarray) -> np.ndarray:
    """Her elemanda, verilen barisantrik noktalarda det J: (n_eleman, n_nokta)."""
    dim = CELL_TYPES[cell_type][0]
    grads = _shape_gradients(cell_type, np.asarray(bary, dtype=float))
    coords = np.asarray(points, dtype=float)[np.asarray(cells)][:, :, :dim]   # (e, k, dim)
    out = np.empty((coords.shape[0], grads.shape[0]))
    for q in range(grads.shape[0]):
        jac = np.einsum("eki,kj->eij", coords, grads[q])
        out[:, q] = np.linalg.det(jac)
    return out


def _corner_determinants(points: np.ndarray, cells: np.ndarray, cell_type: str) -> np.ndarray:
    """Köşelerden kurulan DÜZ elemanın det J'si (sabit): (n_eleman,)."""
    dim = CELL_TYPES[cell_type][0]
    linear = "triangle" if dim == 2 else "tetra"
    centroid = np.full((1, dim + 1), 1.0 / (dim + 1))
    return jacobian_determinants(points, np.asarray(cells)[:, :dim + 1], linear, centroid)[:, 0]


def mesh_measure(model: MeshModel) -> float:
    """Mesh'in alanı [m²] (2B) ya da hacmi [m³] (3B).

    Eleman eleman ∫ det J dξ toplanır. İkinci derece eğri kenarlı elemanlarda
    eğri sınırın katkısı da tam hesaplanır (eleman geometrisi polinomdur).
    """
    bary, weights = _quadrature(model.dim)
    det = jacobian_determinants(model.points, model.cells, model.cell_type, bary)
    return float(np.sum(det @ weights))


def element_quality(points: np.ndarray, cells: np.ndarray, cell_type: str) -> np.ndarray:
    """Eleman kalitesi: köşelerden kurulan düz elemanın yarıçap oranı, (0, 1].

    Üçgen: 2·r_iç / r_çevrel; dörtyüzlü: 3·r_iç / r_çevrel. Eşkenar elemanda
    1'dir; eleman iğne ya da pul gibi yassılaştıkça 0'a iner.
    """
    dim = CELL_TYPES[cell_type][0]
    p = np.asarray(points, dtype=float)[np.asarray(cells)[:, :dim + 1]]
    if dim == 2:
        a = np.linalg.norm(p[:, 1] - p[:, 2], axis=1)
        b = np.linalg.norm(p[:, 2] - p[:, 0], axis=1)
        c = np.linalg.norm(p[:, 0] - p[:, 1], axis=1)
        s = 0.5 * (a + b + c)
        area = 0.5 * np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            q = 8.0 * area ** 2 / (s * a * b * c)       # 2·(A/s) / (abc / 4A)
    else:
        e1, e2, e3 = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0], p[:, 3] - p[:, 0]
        six_v = np.abs(np.einsum("ij,ij->i", np.cross(e1, e2), e3))
        faces = [(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)]
        area_sum = sum(0.5 * np.linalg.norm(
            np.cross(p[:, j] - p[:, i], p[:, k] - p[:, i]), axis=1) for i, j, k in faces)
        # Çevrel yarıçap: R = |‖e1‖²(e2×e3) + ‖e2‖²(e3×e1) + ‖e3‖²(e1×e2)| / (2·6V)
        num = (np.einsum("ij,ij->i", e1, e1)[:, None] * np.cross(e2, e3)
               + np.einsum("ij,ij->i", e2, e2)[:, None] * np.cross(e3, e1)
               + np.einsum("ij,ij->i", e3, e3)[:, None] * np.cross(e1, e2))
        with np.errstate(divide="ignore", invalid="ignore"):
            r_in = 0.5 * six_v / area_sum                 # 3V / ΣA
            r_circ = np.linalg.norm(num, axis=1) / (2.0 * six_v)
            q = 3.0 * r_in / r_circ
    return np.nan_to_num(q, nan=0.0, posinf=0.0, neginf=0.0)


def quality_report(model: MeshModel) -> Dict[str, object]:
    """Mesh kalite raporu (yalnız numpy; gmsh'e sorulmaz).

    Returns:
        {"measure": ölçünün adı,
         "worst": en kötü eleman kalitesi, "median": ortanca,
         "worst_cell": en kötü elemanın indisi,
         "n_below_warn": uyarı eşiğinin altındaki eleman sayısı,
         "min_jacobian_ratio": det J'nin, elemanın düz hâlindeki det J'ye
             oranının en küçüğü (düz kenarlı elemanda 1; ≤ 0 ters dönmüş),
         "n_inverted": ters dönmüş eleman sayısı}
    """
    q = element_quality(model.points, model.cells, model.cell_type)
    ratio = _jacobian_ratio(model.points, model.cells, model.cell_type)
    return {
        "measure": "yarıçap oranı (köşe düğümleri)",
        "worst": float(q.min()), "median": float(np.median(q)),
        "worst_cell": int(q.argmin()),
        "n_below_warn": int(np.sum(q < QUALITY_WARN)),
        "min_jacobian_ratio": float(ratio.min()),
        "n_inverted": int(np.sum(ratio <= MIN_JACOBIAN_RATIO)),
    }


def _jacobian_ratio(points: np.ndarray, cells: np.ndarray, cell_type: str) -> np.ndarray:
    """Eleman başına min(det J) / |det J_düz|: (n_eleman,)."""
    det = jacobian_determinants(points, cells, cell_type, _check_points(cell_type))
    straight = np.abs(_corner_determinants(points, cells, cell_type))
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = det.min(axis=1) / straight
    return np.nan_to_num(ratio, nan=-np.inf)


def check_mesh(model: MeshModel, min_quality: float = QUALITY_ERROR) -> Dict[str, object]:
    """Mesh'in çözülebilir olduğunu denetler; kalite raporunu döndürür.

    Hata (`MeshError`):
        - ters dönmüş eleman (det J ≤ 0 — köşede, kenar ortasında ya da
          ağırlık merkezinde),
        - kalitesi `min_quality`'nin altında eleman.
    Uyarı (`MeshQualityWarning`): en kötü kalite 0,3'ün altında.
    """
    report = quality_report(model)
    if report["n_inverted"] > 0:
        ratio = _jacobian_ratio(model.points, model.cells, model.cell_type)
        worst = int(ratio.argmin())
        center = model.points[model.cells[worst, :model.dim + 1]].mean(axis=0)
        raise MeshError(
            f"{report['n_inverted']} eleman ters dönmüş (Jacobian ≤ 0). En kötüsü "
            f"{worst} numaralı eleman, merkezi ({center[0]:.5g}, {center[1]:.5g}, "
            f"{center[2]:.5g}) m, Jacobian oranı {ratio[worst]:.3g}. Eğri sınırda "
            "eleman boyutu eğrilik yarıçapına göre çok büyükse olur: eleman "
            "boyutunu küçültün ya da curved=False ile düz kenarlı mesh üretin.")
    if report["worst"] < min_quality:
        q = element_quality(model.points, model.cells, model.cell_type)
        raise MeshError(
            f"{int(np.sum(q < min_quality))} elemanın kalitesi hata eşiğinin "
            f"({min_quality:g}) altında; en kötüsü {report['worst']:.3g} "
            f"({report['worst_cell']} numaralı eleman), ortanca {report['median']:.3g}. "
            "Böyle elemanlar sonucu tek başına bozar; eleman boyutunu değiştirin.")
    if report["worst"] < QUALITY_WARN:
        warnings.warn(
            f"Mesh kalitesi düşük: en kötü eleman {report['worst']:.3g} "
            f"(uyarı eşiği {QUALITY_WARN:g}), ortanca {report['median']:.3g}; "
            f"{report['n_below_warn']} eleman eşiğin altında.",
            MeshQualityWarning, stacklevel=2)
    return report


# ===========================================================================
# MeshModel kurma
# ===========================================================================

def make_mesh_model(points, cells, cell_type: str,
                    boundary_sets: Mapping[str, np.ndarray],
                    meta: Optional[Mapping[str, object]] = None,
                    min_quality: float = QUALITY_ERROR) -> MeshModel:
    """Dizilerden denetlenmiş, kimlikli bir MeshModel kurar.

    `build_mesh` bunu çağırır; elle kurulan ya da dışarıdan okunan mesh'ler
    için de tek giriş kapısıdır. Yapılan denetimler:
        - biçim ve indis aralığı; kullanılmayan düğüm yok,
        - 2B'de bütün düğümler z = 0 düzleminde,
        - her sınır elemanı tam olarak bir kümede (`check_boundary_cover`),
        - ters dönmüş eleman yok, kalite eşiği (`check_mesh`).
    Diziler float64 / int64'e çevrilir ve SALT OKUNUR yapılır: mesh
    kimliği hesaplandıktan sonra yerinde değişiklik hata verir.
    """
    if cell_type not in CELL_TYPES:
        raise MeshError(f"Bilinmeyen eleman türü: {cell_type!r}.")
    dim, n_cell_nodes = CELL_TYPES[cell_type]
    pts = np.array(points, dtype=np.float64, order="C") + 0.0
    conn = np.array(cells, order="C")
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise MeshError(f"points biçimi (n, 3) olmalı; gelen {pts.shape}.")
    if not np.all(np.isfinite(pts)):
        raise MeshError("points içinde NaN ya da sonsuz var.")
    if conn.dtype.kind not in "iu" or conn.ndim != 2 or conn.shape[1] != n_cell_nodes:
        raise MeshError(f"cells (n, {n_cell_nodes}) biçimli tamsayı dizi olmalı; "
                        f"gelen {conn.shape}, dtype {conn.dtype}.")
    conn = conn.astype(np.int64)
    if conn.size == 0:
        raise MeshError("Mesh'te hiç eleman yok.")
    if conn.min() < 0 or conn.max() >= len(pts):
        raise MeshError("cells içinde düğüm sayısının dışında indis var.")
    used = np.zeros(len(pts), dtype=bool)
    used[conn.ravel()] = True
    if not used.all():
        raise MeshError(f"{int((~used).sum())} düğüm hiçbir elemanda kullanılmıyor.")
    if dim == 2:
        extent = float(np.linalg.norm(pts.max(axis=0) - pts.min(axis=0)))
        if np.abs(pts[:, 2]).max() > PLANAR_RTOL * extent:
            raise MeshError("2B mesh'te bütün düğümler z = 0 düzleminde olmalı.")
        pts[:, 2] = 0.0

    sets = {}
    for name in sorted(boundary_sets):
        rows = np.array(boundary_sets[name], order="C")
        if rows.dtype.kind not in "iu":
            raise MeshError(f"boundary_sets[{name!r}] tamsayı dizi olmalı.")
        sets[name] = rows.astype(np.int64)

    full_meta = dict(meta or {})
    model = MeshModel(points=pts, cells=conn, cell_type=cell_type,
                      boundary_sets=sets, mesh_id="", meta=full_meta)
    check_boundary_cover(model)
    report = check_mesh(model, min_quality=min_quality)

    if dim == 2:
        n_loops = len(boundary_loops(conn, cell_type))
        topology = {"n_loops": n_loops}
    else:
        shells = boundary_shells(conn, cell_type)
        topology = {"n_loops": len(shells), "euler": [s.euler for s in shells]}
    full_meta.update({
        "units": "SI (m)",
        "n_nodes": int(len(pts)), "n_cells": int(len(conn)),
        "facet_type": FACET_TYPES[cell_type],
        "measure": mesh_measure(model),
        "quality": report,
        "boundary": topology,
    })

    for arr in (pts, conn, *sets.values()):
        arr.setflags(write=False)
    mesh_id = compute_mesh_id(pts, conn, cell_type, sets)
    return MeshModel(points=pts, cells=conn, cell_type=cell_type,
                     boundary_sets=sets, mesh_id=mesh_id, meta=full_meta)


# ===========================================================================
# gmsh ile mesh üretimi
# ===========================================================================

def _apply_sizes(real: RealizedGeometry, size: float, refine_ratio: float,
                 elements_per_circle: int) -> None:
    """Eleman boyutu alanını kurar (açık oturumda).

    Küresel boyut `size`'dır. Her sıklaştırma kaynağının üzerinde boyut
    `size × refine_ratio`'ya iner ve kaynaktan `erim` kadar uzakta doğrusal
    olarak yeniden `size`'a çıkar. Ayrıca eğri sınırlarda bir tam çember en
    az `elements_per_circle` parçaya bölünür.
    """
    gmsh.option.setNumber("Mesh.MeshSizeMax", size)
    # Boyutu yalnız aşağıdaki alan ve eğrilik belirlesin; gmsh'in nokta
    # boyutlarını sınırdan içeri yayma davranışı kapalı.
    gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
    gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
    gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", int(elements_per_circle))
    if refine_ratio >= 1.0 or not real.refinements:
        return
    field = gmsh.model.mesh.field
    thresholds = []
    list_name = {0: "PointsList", 1: "CurvesList", 2: "SurfacesList"}
    for ent_dim, tags, reach in real.refinements:
        dist = field.add("Distance")
        field.setNumbers(dist, list_name[ent_dim], list(tags))
        if ent_dim > 0:
            field.setNumber(dist, "Sampling", DISTANCE_SAMPLING)
        thr = field.add("Threshold")
        field.setNumber(thr, "InField", dist)
        field.setNumber(thr, "SizeMin", size * refine_ratio)
        field.setNumber(thr, "SizeMax", size)
        field.setNumber(thr, "DistMin", 0.0)
        field.setNumber(thr, "DistMax", reach)
        thresholds.append(thr)
    combined = field.add("Min")
    field.setNumbers(combined, "FieldsList", thresholds)
    field.setAsBackgroundMesh(combined)


def _single_block(dim: int, tag: int,
                  expected: Tuple[int, int, int]) -> Tuple[np.ndarray, np.ndarray]:
    """Bir gmsh nesnesinin elemanları: (eleman numaraları, düğüm numaraları tablosu).

    `expected` = (boyut, derece, düğüm sayısı). Nesnede başka türden eleman
    varsa hata verir.
    """
    types, elem_tags, node_tags = gmsh.model.mesh.getElements(dim, tag)
    if len(types) != 1:
        raise MeshError(f"{dim}B nesne {tag}: tek eleman türü bekleniyordu, "
                        f"{len(types)} tür bulundu.")
    name, e_dim, order, n_nodes, *_ = gmsh.model.mesh.getElementProperties(int(types[0]))
    exp_dim, exp_order, exp_nodes = expected
    if (e_dim, order, n_nodes) != (exp_dim, exp_order, exp_nodes):
        raise MeshError(f"{dim}B nesne {tag}: beklenmeyen eleman türü '{name}'.")
    return (np.asarray(elem_tags[0], dtype=np.int64),
            np.asarray(node_tags[0], dtype=np.int64).reshape(-1, n_nodes))


def _extract(real: RealizedGeometry, order: int):
    """Açık oturumdaki mesh'i numpy dizilerine alır (0 tabanlı, VTK sırası)."""
    dim = real.dim
    cell_type = _CELL_TYPE_OF[(dim, order)]
    n_cell_nodes = CELL_TYPES[cell_type][1]
    n_facet_nodes = {1: dim, 2: {2: 3, 3: 6}[dim]}[order]

    elem_tags, cell_nodes = _single_block(dim, real.domain_tag, (dim, order, n_cell_nodes))
    cell_nodes = cell_nodes[np.argsort(elem_tags, kind="stable")]
    cell_nodes = cell_nodes[:, GMSH_TO_VTK[cell_type]]

    node_tags, coords, _ = gmsh.model.mesh.getNodes()
    node_tags = np.asarray(node_tags, dtype=np.int64)
    coords = np.asarray(coords, dtype=np.float64).reshape(-1, 3)
    order_by_tag = np.argsort(node_tags, kind="stable")
    node_tags, coords = node_tags[order_by_tag], coords[order_by_tag]

    # Yalnız elemanlarda kullanılan düğümler alınır; numara sırası korunur.
    used = np.unique(cell_nodes)
    pos = np.searchsorted(node_tags, used)
    if np.any(pos >= len(node_tags)) or np.any(node_tags[pos] != used):
        raise MeshError("Elemanlarda, düğüm listesinde olmayan düğüm numarası var.")
    points = coords[pos]

    def to_index(tags: np.ndarray, what: str) -> np.ndarray:
        idx = np.searchsorted(used, tags)
        if np.any(idx >= len(used)) or np.any(used[np.minimum(idx, len(used) - 1)] != tags):
            raise MeshError(f"{what}: hiçbir elemana ait olmayan düğüm içeriyor.")
        return idx.astype(np.int64)

    cells = to_index(cell_nodes, "eleman bağlantısı")
    named: Dict[str, np.ndarray] = {}
    for name, tags in real.set_tags.items():
        blocks = [_single_block(dim - 1, t, (dim - 1, order, n_facet_nodes))[1] for t in tags]
        named[name] = to_index(np.vstack(blocks), f"'{name}' kümesi")
    return points, cells, cell_type, named


def _orient(points: np.ndarray, cells: np.ndarray, cell_type: str) -> np.ndarray:
    """Köşe yönü negatif olan elemanların düğüm sırasını çevirir (det J > 0)."""
    det = _corner_determinants(points, cells, cell_type)
    negative = det < 0
    if np.any(negative):
        cells = cells.copy()
        cells[negative] = cells[negative][:, _flip_permutation(cell_type)]
    return cells


def build_mesh(spec: GeometrySpec, *, size: float, order: int = 2,
               curved: bool = True, refine_ratio: float = REFINE_RATIO,
               elements_per_circle: int = ELEMENTS_PER_CIRCLE,
               min_quality: float = QUALITY_ERROR,
               msh_path=None) -> MeshModel:
    """Geometri tarifinden çözülmeye hazır MeshModel üretir.

    Args:
        spec: `geometry.py` üreticilerinden ya da `import_step`'ten gelen tarif.
        size: küresel eleman boyutu [m] — zorunlu; varsayılanı yoktur.
        order: 1 → triangle / tetra, 2 → triangle6 / tetra10.
        curved: yalnız order = 2'de anlamlı. True ise sınırdaki kenar ortası
            düğümleri gerçek eğrinin üstüne oturur (eğri kenarlı eleman).
            False ise her kenar ortası iki köşenin tam ortasındadır (düz
            kenarlı eleman; hakemler arası kimlik testinde kullanılır).
        refine_ratio: eğri sınır ve keskin köşe üzerindeki eleman boyutunun
            `size`'a oranı (1 → sıklaştırma yok).
        elements_per_circle: bir tam çemberin bölüneceği en az parça sayısı
            (0 → kapalı).
        min_quality: bunun altında kaliteli eleman varsa hata.
        msh_path: verilirse gmsh'in kendi .msh dosyası da buraya yazılır
            (elle inceleme için; depoya değil, veri dizinine).

    Returns:
        MeshModel — `meta` içinde geometri parametreleri, gmsh sürümü, kalite
        raporu, sınır döngü sayısı ve mesh ölçüsü (alan/hacim) bulunur.

    Hatalar: `GeometryError`, `BoundaryError` (kümesiz sınır dahil),
    `MeshError` (gmsh üretemedi, ters eleman, kalite).
    """
    if not (isinstance(size, (int, float)) and np.isfinite(size) and size > 0):
        raise MeshError(f"size pozitif ve sonlu olmalı [m]; gelen {size!r}.")
    if order not in (1, 2):
        raise MeshError("order 1 ya da 2 olmalı.")
    if not 0 < refine_ratio <= 1:
        raise MeshError("refine_ratio (0, 1] aralığında olmalı.")
    if elements_per_circle < 0:
        raise MeshError("elements_per_circle negatif olamaz.")

    with gmsh_session():
        real = realize(spec)
        _apply_sizes(real, float(size), float(refine_ratio), int(elements_per_circle))
        gmsh.option.setNumber("Mesh.SecondOrderLinear", 0 if curved else 1)
        try:
            gmsh.model.mesh.generate(real.dim)
            if order == 2:
                gmsh.model.mesh.setOrder(2)
        except Exception as exc:
            raise MeshError(
                f"gmsh mesh üretemedi: {exc}. gmsh iletileri: "
                f"{session_messages() or 'yok'}") from exc
        errors = session_messages(("Error",))
        if errors:
            raise MeshError(f"gmsh hata bildirdi: {errors}")
        points, cells, cell_type, named = _extract(real, order)
        gmsh_warnings = session_messages(("Warning",))
        gmsh_version = gmsh.option.getString("General.Version")
        if msh_path is not None:
            gmsh.write(os.fspath(msh_path))

    cells = _orient(points, cells, cell_type)
    boundary_sets = assign_boundary_sets(cells, cell_type, named, points=points)
    meta = {
        "geometry": spec.name,
        "params": dict(spec.params),
        "size": float(size), "order": int(order), "curved": bool(curved),
        "refine_ratio": float(refine_ratio),
        "elements_per_circle": int(elements_per_circle),
        "gmsh_version": gmsh_version,
        "gmsh_warnings": gmsh_warnings,
        "bbox_min": real.bbox_min, "bbox_max": real.bbox_max,
    }
    return make_mesh_model(points, cells, cell_type, boundary_sets, meta=meta,
                           min_quality=min_quality)


__all__ = [
    "MeshError", "MeshQualityWarning", "GMSH_TO_VTK", "build_mesh",
    "make_mesh_model", "check_mesh", "quality_report", "element_quality",
    "jacobian_determinants", "mesh_measure",
]
