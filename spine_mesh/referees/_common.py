"""
Hakem köprülerinin ORTAK yardımcıları — yalnız denetim ve raporlama.

Bu modülde bilerek bulunMAYANLAR: yük vektörü kurma, sınır koşulunu
serbestlik derecesine çevirme, düğüm sırası çevirisi. Bunları her köprü
KENDİ mekanizmasıyla yapar (CalculiX: *BOUNDARY / *DLOAD; scikit-fem:
DOF kümeleri ve yüzey integrali). Ortak bir "tutarlı düğüm yükü"
fonksiyonu iki hakemi aynı hataya bağlardı; o zaman ikisinin birbirini
tutması hiçbir şey kanıtlamazdı (MESH_PLANI.md §7.2 "iki hakem kuralı").

Burada olanlar:
    validate(model, card)  — kartın yapısı ve kart–mesh uyumu (CardError).
    used_nodes(model)      — en az bir elemana bağlı düğümler.
    MODEL_DIM              — kart modeli → boyut.
"""

from __future__ import annotations

import math
from typing import Dict, Tuple

import numpy as np

from spine_mesh.model import (
    CELL_TYPES, FACET_TYPES, CardError, MeshModel, check_card_schema,
)

#: Kart modeli → uzay boyutu.
MODEL_DIM = {"plane_stress": 2, "solid3d": 3}

#: Sınır elemanı türü → düğüm sayısı.
FACET_NODE_COUNT = {"line": 2, "line3": 3, "triangle": 3, "triangle6": 6}

#: Yer değiştirme kısıtı koyan koşul türleri (tepkisi raporlanır).
CONSTRAINT_TYPES = ("fixed", "symmetry", "displacement")


def _is_number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def used_nodes(model: MeshModel) -> np.ndarray:
    """En az bir elemana bağlı düğümler (sıralı). Elemana bağlı olmayan
    "yetim" düğümün (ör. gmsh'in yay merkezi noktası) serbestlik derecesi
    yoktur; köprüler onun yer değiştirmesini 0 yazar ve meta'da sayar."""
    return np.unique(np.asarray(model.cells).ravel())


def validate(model: MeshModel, card: dict) -> None:
    """Kartı ve kart–mesh uyumunu denetler; sorun varsa CardError.

    Kartın yapısı `model.check_card_schema` ile; burada ek olarak:
      - kart modeli ile mesh boyutu uyuşuyor mu (plane_stress ↔ 2B),
      - karttaki küme adları ile mesh'teki sınır kümeleri BİREBİR aynı mı
        (kartta olmayan küme de, mesh'te olmayan kart girdisi de hata),
      - 2B'de üçüncü bileşenler boş mu (traction/body_force z = 0,
        displacement u_z None ya da 0, symmetry normali z olamaz),
      - en az bir kısıt kümesi var mı (yoksa rijit cisim hareketi serbest),
      - aynı düğümün aynı bileşenine iki farklı değer verilmiş mi.
    Rijit cisim hareketinin tam denetimi (ör. yalnız bir doğrultuda
    kısıtlı parça) mesh hattının işidir; hakem tekil matristen ayrıca
    hata verir.
    """
    check_card_schema(card)

    if model.cell_type not in CELL_TYPES:
        raise CardError(f"Bilinmeyen eleman türü: {model.cell_type!r}.")
    dim_mesh = CELL_TYPES[model.cell_type][0]
    dim_card = MODEL_DIM[card["model"]]
    if dim_mesh != dim_card:
        raise CardError(
            f"Kart modeli {card['model']!r} {dim_card}B ister, mesh "
            f"{model.cell_type!r} {dim_mesh}B.")

    pts = np.asarray(model.points, dtype=float)
    cells = np.asarray(model.cells)
    if pts.ndim != 2 or pts.shape[1] != 3 or not np.all(np.isfinite(pts)):
        raise CardError("points (n, 3) biçiminde sonlu sayılar olmalı.")
    n_nodes_el = CELL_TYPES[model.cell_type][1]
    if cells.ndim != 2 or cells.shape[1] != n_nodes_el:
        raise CardError(f"cells (n, {n_nodes_el}) biçiminde olmalı.")
    if cells.size and (cells.min() < 0 or cells.max() >= len(pts)):
        raise CardError("cells geçersiz düğüm indisi içeriyor.")
    if dim_mesh == 2 and np.any(pts[:, 2] != 0.0):
        raise CardError("2B mesh'te bütün düğümlerin z koordinatı 0 olmalı.")

    names_card = set(card["boundary"])
    names_mesh = set(model.boundary_sets)
    if names_card - names_mesh:
        raise CardError(f"Kartta olup mesh'te olmayan küme: {sorted(names_card - names_mesh)}.")
    if names_mesh - names_card:
        raise CardError(f"Mesh'te olup kartta koşulu yazılmamış küme: "
                        f"{sorted(names_mesh - names_card)}.")
    n_facet = FACET_NODE_COUNT[FACET_TYPES[model.cell_type]]
    for name, conn in model.boundary_sets.items():
        conn = np.asarray(conn)
        if conn.ndim != 2 or conn.shape[1] != n_facet or len(conn) == 0:
            raise CardError(f"'{name}': sınır bağlantısı (n>0, {n_facet}) olmalı.")
        if conn.min() < 0 or conn.max() >= len(pts):
            raise CardError(f"'{name}': geçersiz düğüm indisi.")

    for name, bc in card["boundary"].items():
        kind = bc["type"]
        if kind == "traction":
            if not all(_is_number(v) for v in bc["t"]):
                raise CardError(f"'{name}': traction bileşenleri sonlu sayı olmalı.")
            if dim_mesh == 2 and bc["t"][2] != 0:
                raise CardError(f"'{name}': 2B'de traction t_z = 0 olmalı.")
        elif kind == "displacement":
            for v in bc["u"]:
                if v is not None and not _is_number(v):
                    raise CardError(f"'{name}': displacement bileşeni sayı ya da None.")
            if dim_mesh == 2 and bc["u"][2] not in (None, 0, 0.0):
                raise CardError(f"'{name}': 2B'de u_z verilemez (None ya da 0).")
            if dim_mesh == 2 and all(v is None for v in bc["u"][:2]):
                raise CardError(f"'{name}': 2B'de u_x ya da u_y'den biri dolu olmalı.")
        elif kind == "symmetry":
            if dim_mesh == 2 and float(bc["normal"][2]) != 0.0:
                raise CardError(f"'{name}': 2B'de simetri normali x ya da y ekseni olmalı.")

    bf = card.get("body_force")
    if bf is not None:
        if not (isinstance(bf, (list, tuple)) and len(bf) == 3
                and all(_is_number(v) for v in bf)):
            raise CardError("body_force 3 bileşenli sonlu sayılar olmalı [N/m³].")
        if dim_mesh == 2 and bf[2] != 0:
            raise CardError("2B'de body_force z bileşeni 0 olmalı.")

    if not any(bc["type"] in CONSTRAINT_TYPES for bc in card["boundary"].values()):
        raise CardError("Hiç kısıt kümesi yok (fixed/symmetry/displacement); "
                        "parça uzayda serbest kalır.")

    _check_conflicts(model, card, dim_mesh)


def _check_conflicts(model: MeshModel, card: dict, dim: int) -> None:
    """Aynı düğümün aynı bileşenine iki FARKLI değer veren kartı reddeder.
    (Aynı değeri iki kez vermek — ör. iki sabit kenarın ortak köşesi —
    sorun değildir.)"""
    seen: Dict[Tuple[int, int], float] = {}
    for name, bc in card["boundary"].items():
        kind = bc["type"]
        if kind == "fixed":
            comps = {c: 0.0 for c in range(dim)}
        elif kind == "symmetry":
            comps = {int(np.argmax(np.abs(bc["normal"]))): 0.0}
        elif kind == "displacement":
            comps = {c: float(v) for c, v in enumerate(bc["u"][:dim]) if v is not None}
        else:
            continue
        for node in np.unique(np.asarray(model.boundary_sets[name]).ravel()):
            for c, val in comps.items():
                key = (int(node), c)
                if key in seen and seen[key] != val:
                    raise CardError(
                        f"'{name}': düğüm {int(node)} bileşen {c} için çelişen "
                        f"kısıt değerleri ({seen[key]} ve {val}).")
                seen[key] = val
