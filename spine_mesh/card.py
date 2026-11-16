"""
Kart–mesh denetimi: analiz kartı bu mesh'le ÇÖZÜLEBİLİR mi?

`model.check_card_schema` kartın yalnız yapısına bakar. Burada kart mesh'in
yanına konur ve çözücüye gitmeden önce şunlar denetlenir (hepsi
`model.CardError`):

    1. Kart yapısı ve birim (`units = "SI"` açıkça yazılmamışsa hata).
    2. Model ↔ mesh boyutu: plane_stress 2B, solid3d 3B mesh ister.
    3. Küme adları: kartta olup mesh'te olmayan küme ya da mesh'te olup
       kartta koşulu yazılmamış küme hatadır. Koşulu yazılmamış küme
       ankastre ya da serbest SAYILMAZ; "free" de açıkça yazılır.
    4. 2B'de düzlem dışı koşul (z yönünde simetri, z yer değiştirmesi,
       z çekmesi) anlamsızdır.
    5. Rijit cisim denetimi: kısıtlar parçanın uzaydaki bütün serbest
       hareketlerini (2B'de 3, 3B'de 6) engellemiyorsa çözmeden durulur.

Rijit cisim denetimi neden gerekli: doğrusal statikte parça yeterince
tutulmamışsa rijitlik matrisi tekildir. Çözücü ya çöker ya da — daha kötüsü
— yuvarlama hatasının belirlediği anlamsız bir yer değiştirme döndürür.

Nasıl yapılır: rijit hareket, şekil değiştirmeyen harekettir — ötelemeler
ve küçük dönmeler. Her birini düğümlerde bir yer değiştirme vektörü olarak
yazıp sütun sütun dizersek R matrisini (2B'de 3, 3B'de 6 sütun) elde
ederiz. Kartın sabitlediği serbestlik derecelerine karşılık gelen satırlar
R_k'yi verir. Bir rijit hareket c (sütunların bileşimi) ancak R_k·c = 0 ise
bütün kısıtları sağlar, yani serbest kalır. Öyleyse:
    rank(R_k) = sütun sayısı  ⇔  hiçbir rijit hareket serbest değil.
Sıfırdan farklı verilmiş yer değiştirme de kısıttır (aynı satırlar).
Rank tekil değer ayrışımıyla bulunur; sıfır tekil değerlere karşılık gelen
sağ tekil vektörler serbest kalan hareketi verir ve iletide yazılır.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

from .boundary import BoundaryError, check_boundary_cover
from .constants import RIGID_RANK_RTOL
from .identity import MeshIdentityError, verify_mesh_id
from .model import CardError, MeshModel, check_card_schema

_AXIS_NAMES = ("x", "y", "z")
_MODEL_DIM = {"plane_stress": 2, "solid3d": 3}


@dataclass(frozen=True)
class CardReport:
    """Başarılı kart denetiminin özeti.

    Attributes:
        n_constrained_dofs: kartın sabitlediği serbestlik derecesi sayısı
            (düğüm × bileşen; tekrarsız).
        n_rigid_modes: bu boyuttaki rijit cisim modu sayısı (2B: 3, 3B: 6).
        rigid_rank: kısıtların engellediği rijit mod sayısı (= n_rigid_modes).
        min_singular_ratio: R_k'nin en küçük / en büyük tekil değeri. 1'e
            yakınsa parça sağlam tutulmuştur; çok küçükse bir hareket ancak
            zayıfça engelleniyordur (ör. çok küçük bir bölgeden tutma).
        loaded_sets: çekme (traction) verilen kümeler.
        free_sets: açıkça serbest bırakılan kümeler.
    """
    n_constrained_dofs: int
    n_rigid_modes: int
    rigid_rank: int
    min_singular_ratio: float
    loaded_sets: Tuple[str, ...]
    free_sets: Tuple[str, ...]


def _axis_of(normal) -> int:
    """Eksen normalinin ([±1,0,0] …) eksen indisi."""
    return int(np.argmax(np.abs(np.asarray(normal, dtype=float))))


def constrained_dofs(model: MeshModel, card: dict) -> np.ndarray:
    """Kartın sabitlediği serbestlik dereceleri: (n, 2) [düğüm, bileşen].

    fixed → kümenin düğümlerinde bütün bileşenler; symmetry → normal
    yönündeki bileşen; displacement → değeri verilen (None olmayan)
    bileşenler. Tekrarsız ve sıralıdır. Kartın yapısı ve küme adları
    önceden denetlenmiş olmalıdır (`check_card`).
    """
    dim = model.dim
    pairs: List[np.ndarray] = []
    for name, bc in card["boundary"].items():
        kind = bc["type"]
        if kind == "fixed":
            comps = list(range(dim))
        elif kind == "symmetry":
            comps = [_axis_of(bc["normal"])]
        elif kind == "displacement":
            comps = [i for i in range(dim) if bc["u"][i] is not None]
        else:
            continue
        nodes = model.set_nodes(name)
        for c in comps:
            pairs.append(np.column_stack([nodes, np.full(len(nodes), c)]))
    if not pairs:
        return np.zeros((0, 2), dtype=np.int64)
    return np.unique(np.vstack(pairs), axis=0).astype(np.int64)


def rigid_body_modes(points: np.ndarray, dim: int) -> Tuple[np.ndarray, List[str]]:
    """Rijit cisim modları: (n_düğüm, dim, n_mod) dizisi ve modların adları.

    2B: x ötelemesi, y ötelemesi, z ekseni çevresinde dönme.
    3B: üç öteleme, üç eksen çevresinde dönme.
    Dönmeler parçanın merkezi çevresindedir ve koordinatlar parça boyutuyla
    ölçeklenir; böylece bütün sütunlar aynı mertebededir (rank hesabı
    birimden ve parçanın uzaydaki yerinden etkilenmez).
    """
    xyz = np.asarray(points, dtype=float)[:, :3]
    center = 0.5 * (xyz.max(axis=0) + xyz.min(axis=0))
    scale = float(np.linalg.norm(xyz.max(axis=0) - xyz.min(axis=0)))
    if not scale > 0:
        raise CardError("Mesh'in boyutu sıfır; rijit cisim denetimi yapılamaz.")
    x, y, z = ((xyz - center) / scale).T
    n = len(xyz)
    zero, one = np.zeros(n), np.ones(n)
    if dim == 2:
        modes = [(one, zero), (zero, one), (-y, x)]
        names = ["x yönünde öteleme", "y yönünde öteleme", "z ekseni çevresinde dönme"]
    else:
        modes = [(one, zero, zero), (zero, one, zero), (zero, zero, one),
                 (zero, -z, y),      # x çevresinde dönme: u = e_x × r
                 (z, zero, -x),      # y çevresinde dönme
                 (-y, x, zero)]      # z çevresinde dönme
        names = ["x yönünde öteleme", "y yönünde öteleme", "z yönünde öteleme",
                 "x ekseni çevresinde dönme", "y ekseni çevresinde dönme",
                 "z ekseni çevresinde dönme"]
    return np.stack([np.stack(m, axis=1) for m in modes], axis=2), names


def _describe_motion(vector: np.ndarray, names: List[str]) -> str:
    """Serbest kalan hareketi, temel modların bileşimi olarak yazar."""
    v = vector / np.abs(vector).max()
    if v[np.abs(v).argmax()] < 0:
        v = -v
    terms = [(c, n) for c, n in zip(v, names) if abs(c) >= 0.05]
    if len(terms) == 1:
        return terms[0][1]
    return " + ".join(f"{c:.2f}".replace(".", ",") + f"·({n})" for c, n in terms)


def check_rigid_body(model: MeshModel, card: dict) -> Tuple[int, float]:
    """Kısıtlar bütün rijit cisim modlarını engelliyor mu?

    Returns:
        (rank, en küçük / en büyük tekil değer oranı).
    Engellemiyorsa `CardError`; ileti serbest kalan hareketleri adıyla yazar.
    """
    dim = model.dim
    modes, names = rigid_body_modes(model.points, dim)
    n_modes = len(names)
    dofs = constrained_dofs(model, card)
    if len(dofs) == 0:
        raise CardError(
            "Parça uzayda tamamen serbest: kartta hiçbir yer değiştirme "
            "kısıtı yok (yalnız 'free' ve 'traction'). Doğrusal statik "
            f"çözüm için {n_modes} rijit cisim hareketinin hepsi "
            "engellenmeli (fixed, symmetry ya da displacement).")
    rows = modes[dofs[:, 0], dofs[:, 1], :]                 # (n_kısıt, n_mod)
    if rows.shape[0] < n_modes:
        rows = np.vstack([rows, np.zeros((n_modes - rows.shape[0], n_modes))])
    _, sing, vt = np.linalg.svd(rows, full_matrices=False)
    threshold = RIGID_RANK_RTOL * sing[0]
    rank = int(np.sum(sing > threshold))
    ratio = float(sing[-1] / sing[0])
    if rank < n_modes:
        free = [_describe_motion(vt[i], names) for i in range(rank, n_modes)]
        listing = "\n".join(f"  - {m}" for m in free)
        if any("·(" in m for m in free):
            listing += ("\n  (Dönmeler parça merkezi çevresinde yazılır; dönme ile "
                        "ötelemenin bileşimi başka bir nokta çevresinde dönmedir.)")
        raise CardError(
            f"Parça uzayda serbest kalıyor: {n_modes} rijit cisim hareketinden "
            f"{n_modes - rank} tanesi hiçbir kısıtla engellenmiyor:\n{listing}\n"
            "Bu hâlde rijitlik matrisi tekildir; çözüm ya bulunamaz ya da "
            "anlamsız çıkar. Eksik yönü tutan bir koşul ekleyin (ör. bir "
            "kümeye 'fixed', 'symmetry' ya da 'displacement').")
    return rank, ratio


def _check_plane_conditions(card: dict) -> None:
    """2B (düzlem gerilme) modelde düzlem dışı koşul yazılmış mı?"""
    for name, bc in card["boundary"].items():
        kind = bc["type"]
        if kind == "symmetry" and _axis_of(bc["normal"]) == 2:
            raise CardError(
                f"'{name}': 2B modelde simetri normali z olamaz; düzlem içi "
                "bir eksen (x ya da y) olmalı.")
        if kind == "displacement":
            u = bc["u"]
            if u[2] is not None and float(u[2]) != 0.0:
                raise CardError(f"'{name}': 2B modelde z yer değiştirmesi verilemez.")
            if u[0] is None and u[1] is None:
                raise CardError(
                    f"'{name}': 2B modelde displacement en az bir düzlem içi "
                    "bileşen (x ya da y) içermeli.")
        if kind == "traction" and float(bc["t"][2]) != 0.0:
            raise CardError(f"'{name}': 2B modelde z yönünde çekme verilemez.")
    body = card.get("body_force")
    if body is not None and float(body[2]) != 0.0:
        raise CardError("2B modelde z yönünde kütle kuvveti verilemez.")


def check_card(model: MeshModel, card: dict) -> CardReport:
    """Analiz kartını mesh'le birlikte denetler; çözülebilirse rapor döndürür.

    Denetimlerin listesi modül belgesindedir. Her hata `model.CardError`
    olarak ve ne yapılacağını söyleyen bir iletiyle gelir.
    """
    if not isinstance(card, dict):
        raise CardError("Kart bir sözlük olmalı.")
    if "units" not in card:
        raise CardError(
            "Kartta birim yazılmamış. units = 'SI' açıkça yazılmalı (m, N, "
            "Pa, kg); birim sessizce varsayılmaz.")
    check_card_schema(card)

    expected_dim = _MODEL_DIM[card["model"]]
    if model.dim != expected_dim:
        raise CardError(
            f"Kart modeli '{card['model']}' {expected_dim}B mesh ister; bu mesh "
            f"{model.dim}B ({model.cell_type}).")

    try:
        verify_mesh_id(model)
        check_boundary_cover(model)
    except (MeshIdentityError, BoundaryError) as exc:
        raise CardError(f"Mesh kart denetimine uygun değil: {exc}") from exc

    in_card, in_mesh = set(card["boundary"]), set(model.boundary_sets)
    missing = sorted(in_mesh - in_card)      # mesh'te var, kartta koşulu yok
    unknown = sorted(in_card - in_mesh)      # kartta var, mesh'te yok
    if missing or unknown:
        parts = []
        if missing:
            parts.append(
                f"koşulu yazılmamış sınır kümeleri: {missing} (her kümenin "
                "koşulu açıkça yazılır; serbestse {'type': 'free'})")
        if unknown:
            parts.append(f"mesh'te olmayan küme adları: {unknown}")
        raise CardError(
            "Kart ile mesh'in sınır kümeleri uyuşmuyor — " + "; ".join(parts)
            + f". Mesh'teki kümeler: {sorted(in_mesh)}.")

    if model.dim == 2:
        _check_plane_conditions(card)

    rank, ratio = check_rigid_body(model, card)
    kinds: Dict[str, str] = {n: bc["type"] for n, bc in card["boundary"].items()}
    return CardReport(
        n_constrained_dofs=int(len(constrained_dofs(model, card))),
        n_rigid_modes=3 if model.dim == 2 else 6,
        rigid_rank=rank, min_singular_ratio=ratio,
        loaded_sets=tuple(sorted(n for n, k in kinds.items() if k == "traction")),
        free_sets=tuple(sorted(n for n, k in kinds.items() if k == "free")))


__all__ = ["CardReport", "check_card", "check_rigid_body", "constrained_dofs",
           "rigid_body_modes"]
