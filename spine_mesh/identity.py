"""
Mesh kimliği — points, cells ve boundary_sets'ten belirlenimci SHA-256.

Neden var: her çözüm sonucu hangi mesh'ten çıktığını taşımalı
(MESH_PLANI.md §3.3 adım 7). İki çözücünün sonucu ancak kimlikler aynıysa
düğüm düğüm karşılaştırılır (`model.relative_difference`).

Kimlik neye BAĞLI:
    - eleman türü,
    - düğüm koordinatları ve düğüm NUMARALAMASI,
    - eleman bağlantısı ve eleman SIRASI,
    - sınır kümelerinin adları ve içerdikleri sınır elemanları.
  Düğüm ve eleman sırası bilerek kimliğin parçasıdır: sonuç dizileri
  (`SolveResult.u`) düğüm sırasıyla tutulur; aynı geometri farklı
  numaralanmışsa düğüm düğüm kıyas anlamsız olur, kimlik de farklı çıkmalı.

Kimlik neye BAĞLI DEĞİL:
    - dizilerin dtype'ı (float32/float64, int32/int64) — değerler aynıysa,
    - bellek düzeni (C/Fortran sırası, bayt sırası, dilim/kopya),
    - `boundary_sets` sözlüğünün anahtar sırası,
    - bir küme içindeki sınır elemanlarının satır sırası (küme bir kümedir),
    - −0.0 ile +0.0 farkı,
    - `meta`.
"""

from __future__ import annotations

import hashlib
from typing import Mapping

import numpy as np

from .constants import MESH_ID_SCHEMA
from .model import CELL_TYPES, FACET_TYPES, MeshModel

#: Sınır elemanı türü → düğüm sayısı.
FACET_NODES = {"line": 2, "line3": 3, "triangle": 3, "triangle6": 6}


class MeshIdentityError(ValueError):
    """Kimliği hesaplanamayan (biçimi bozuk) mesh verisi."""


def _as_int_table(a, n_cols: int, what: str) -> np.ndarray:
    """Tamsayı bağlantı tablosunu (n, n_cols) int64 küçük-endian yapar."""
    arr = np.asarray(a)
    if arr.dtype.kind not in "iu":
        raise MeshIdentityError(
            f"{what}: tamsayı dizi bekleniyor, dtype = {arr.dtype}.")
    if arr.ndim != 2 or arr.shape[1] != n_cols:
        raise MeshIdentityError(
            f"{what}: biçim (n, {n_cols}) olmalı, gelen {arr.shape}.")
    return np.ascontiguousarray(arr, dtype="<i8")


def _as_points(points) -> np.ndarray:
    """Koordinatları (n, 3) float64 küçük-endian yapar; −0.0'ı +0.0'a çevirir."""
    arr = np.asarray(points)
    if arr.dtype.kind not in "fiu":
        raise MeshIdentityError(f"points: sayısal dizi bekleniyor, dtype = {arr.dtype}.")
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise MeshIdentityError(f"points: biçim (n, 3) olmalı, gelen {arr.shape}.")
    out = np.ascontiguousarray(arr, dtype="<f8") + 0.0   # −0.0 + 0.0 = +0.0
    if not np.all(np.isfinite(out)):
        raise MeshIdentityError("points: NaN ya da sonsuz koordinat var.")
    return out


def _update(h, label: str, arr: np.ndarray) -> None:
    """Özet nesnesine etiket + biçim + ham baytları ekler.

    Etiket ve biçim de yazılır ki farklı parçalanmış aynı bayt dizisi
    (ör. 6 düğümlü 2 eleman ↔ 3 düğümlü 4 eleman) aynı özeti vermesin.
    """
    head = f"{label}|{arr.dtype.str}|{','.join(map(str, arr.shape))}|"
    h.update(head.encode("utf-8"))
    h.update(arr.tobytes(order="C"))
    h.update(b"\x00")


def compute_mesh_id(points, cells, cell_type: str,
                    boundary_sets: Mapping[str, np.ndarray]) -> str:
    """Mesh'in SHA-256 kimliğini (64 haneli hex) döndürür.

    Args:
        points: (n_düğüm, 3) koordinatlar, metre.
        cells: (n_eleman, k) düğüm indisleri, VTK sırası.
        cell_type: `model.CELL_TYPES` anahtarlarından biri.
        boundary_sets: küme adı → (n, m) sınır elemanı bağlantısı.

    Tanımın neye bağlı olup olmadığı modül belgesindedir.
    """
    if cell_type not in CELL_TYPES:
        raise MeshIdentityError(f"Bilinmeyen eleman türü: {cell_type!r}.")
    n_cell_nodes = CELL_TYPES[cell_type][1]
    n_facet_nodes = FACET_NODES[FACET_TYPES[cell_type]]

    h = hashlib.sha256()
    h.update(f"{MESH_ID_SCHEMA}|{cell_type}|".encode("utf-8"))
    _update(h, "points", _as_points(points))
    _update(h, "cells", _as_int_table(cells, n_cell_nodes, "cells"))

    for name in sorted(boundary_sets):
        rows = _as_int_table(boundary_sets[name], n_facet_nodes,
                             f"boundary_sets[{name!r}]")
        if rows.shape[0] > 1:
            # Satırları sözlük sırasına diz: ilk sütun birincil anahtar.
            order = np.lexsort(rows.T[::-1])
            rows = np.ascontiguousarray(rows[order])
        _update(h, f"set:{name}", rows)
    return h.hexdigest()


def verify_mesh_id(model: MeshModel) -> None:
    """`model.mesh_id` gerçekten bu dizilerin kimliği mi?

    MeshModel dondurulmuş (frozen) olsa da numpy dizileri yerinde
    değiştirilebilir; kimlik hesaplandıktan sonra oynanmış bir mesh'i bu
    denetim yakalar. Uyuşmazsa `MeshIdentityError`.
    """
    actual = compute_mesh_id(model.points, model.cells, model.cell_type,
                             model.boundary_sets)
    if actual != model.mesh_id:
        raise MeshIdentityError(
            "mesh_id dizilerle uyuşmuyor: mesh, kimliği hesaplandıktan sonra "
            f"değişmiş. Kayıtlı {model.mesh_id[:12]}…, hesaplanan {actual[:12]}….")


__all__ = ["compute_mesh_id", "verify_mesh_id", "MeshIdentityError", "FACET_NODES"]
