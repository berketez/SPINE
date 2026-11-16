"""
Sınır kümeleri — iki düzeyde:

1. CAD düzeyi (mesh'ten ÖNCE): parçanın sınır yüzleri (3B) ya da sınır
   kenarları (2B) `FaceInfo` kayıtlarıyla tanımlanır; **seçiciler** bu
   kayıtlardan adlandırılmış kümeler kurar ("x'in en küçük olduğu yüz",
   "yarıçapı 6 mm olan silindir" …). Ad sezgisi YOK: bir yüzün hangi kümeye
   girdiğini yalnız geometrik ölçüt belirler.

2. Mesh düzeyi (mesh'ten SONRA): sınır elemanları (2B'de kenar, 3B'de
   üçgen yüz) eleman bağlantısından çıkarılır — bir kenar/yüz yalnız TEK
   elemana aitse sınırdadır. Bu, CAD'den bağımsız bir sayımdır; her sınır
   elemanının TAM OLARAK bir adlandırılmış kümede olduğu bununla denetlenir.

Eski `spine_geometry.py`'nin bu konudaki kusurları (denetim M5, §3.4):
yalnız ilk sınır döngüsünü alıyordu (delik kayboluyordu), delik düğümleri
hiçbir kümede değildi, tanınmayan ad "ankastre" sayılıyordu. Burada üçü de
hata üretir; sessiz varsayım yoktur.

Bu modül gmsh'e bağımlı DEĞİLDİR (yalnız numpy); CAD sorgularını
`geometry.py` yapar ve sonucu `SelectionContext` olarak buraya verir.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .constants import (NORMAL_TOL_DEG, OCC_BBOX_PAD, RADIUS_RTOL,
                        SELECT_RTOL, SET_NAME_PATTERN)
from .model import CELL_TYPES, FACET_TYPES, MIDSIDE_EDGES, MeshModel


class BoundaryError(ValueError):
    """Sınır kümesi hatası: kümesiz sınır elemanı, çakışan küme, boş seçici …"""


# ===========================================================================
# 1. CAD düzeyi: yüz kayıtları ve seçiciler
# ===========================================================================

_AXES = {"x": 0, "y": 1, "z": 2}


@dataclass(frozen=True)
class FaceInfo:
    """Parçanın bir sınır yüzü (3B) ya da sınır kenarı (2B).

    Attributes:
        tag: gmsh'in bu yüze verdiği numara.
        dim: 2 → yüz (3B parçanın sınırı), 1 → kenar (2B parçanın sınırı).
        kind: gmsh'in bildirdiği tür adı ("Plane", "Cylinder", "Line" …).
            Yalnız bilgi içindir; seçiciler türe değil ölçülen eğriliğe bakar
            (ölçeklenmiş STEP'te gmsh her yüzü "BSpline surface" diye
            bildiriyor [ölçüm]).
        measure: alan [m²] (yüz) ya da uzunluk [m] (kenar).
        center: ağırlık merkezi (x, y, z) [m].
        bbox_min, bbox_max: eksenlere paralel kutu [m]; OCC bunu 1e-7 şişirir.
        flat: düz mü (yüz için düzlem, kenar için doğru parçası).
        radius: sabit yarıçaplı eğri sınırın yarıçapı [m] (silindir yüzü ya
            da çember yayı); değilse None.
        normal: düz sınırın parçadan DIŞARI bakan birim normali; düz değilse
            ya da yön saptanamadıysa None.
    """
    tag: int
    dim: int
    kind: str
    measure: float
    center: Tuple[float, float, float]
    bbox_min: Tuple[float, float, float]
    bbox_max: Tuple[float, float, float]
    flat: bool
    radius: Optional[float]
    normal: Optional[Tuple[float, float, float]]

    def describe(self) -> str:
        """Tek satırlık okunur özet (yüz haritası satırı)."""
        what = "yüz" if self.dim == 2 else "kenar"
        unit = "m²" if self.dim == 2 else "m"
        extra = ""
        if self.radius is not None:
            extra = f", yarıçap {self.radius:.6g} m"
        elif self.flat and self.normal is not None:
            n = ", ".join(f"{v:+.3f}" for v in self.normal)
            extra = f", dış normal ({n})"
        c = ", ".join(f"{v:.6g}" for v in self.center)
        return (f"{what} {self.tag}: {self.kind}, {self.measure:.6g} {unit}, "
                f"merkez ({c}){extra}")


@dataclass(frozen=True)
class SelectionContext:
    """Seçicilerin çalıştığı ortam: parçanın bütün sınır yüzleri + kutusu.

    Attributes:
        faces: sınır yüzlerinin tamamı.
        bbox_min, bbox_max: parçanın kutusu [m], OCC'nin 1e-7'lik payı
            düşülmüş (gerçek uç değerler).
        distance: (yüz numarası, nokta) → noktanın o yüze uzaklığı [m].
            CAD çekirdeğine sorar; `geometry.py` sağlar.
    """
    faces: Tuple[FaceInfo, ...]
    bbox_min: Tuple[float, float, float]
    bbox_max: Tuple[float, float, float]
    distance: Callable[[int, Sequence[float]], float]

    @property
    def diagonal(self) -> float:
        """Parça kutusunun köşegeni [m] — bağıl toleransların ölçeği."""
        return float(np.linalg.norm(np.subtract(self.bbox_max, self.bbox_min)))

    @property
    def tol(self) -> float:
        """Konum toleransı [m]: OCC'nin kutu payı + köşegene bağıl pay."""
        return 4.0 * OCC_BBOX_PAD + SELECT_RTOL * self.diagonal


class Selector:
    """Seçici tabanı: `select(ctx)` seçilen yüz numaralarını döndürür."""

    def select(self, ctx: SelectionContext) -> List[int]:
        raise NotImplementedError

    def describe(self) -> str:
        raise NotImplementedError


def _axis_index(axis: str) -> int:
    if axis not in _AXES:
        raise BoundaryError(f"Eksen 'x', 'y' ya da 'z' olmalı; gelen {axis!r}.")
    return _AXES[axis]


@dataclass(frozen=True)
class _PlaneAt(Selector):
    """Bir eksene dik, o eksende verilen konumdaki DÜZ sınırlar."""
    axis: str
    where: object        # "min", "max" ya da sayı [m]

    def select(self, ctx: SelectionContext) -> List[int]:
        i = _axis_index(self.axis)
        if self.where == "min":
            value = ctx.bbox_min[i]
        elif self.where == "max":
            value = ctx.bbox_max[i]
        else:
            value = float(self.where)
        tol = ctx.tol
        out = []
        for f in ctx.faces:
            lo, hi = f.bbox_min[i], f.bbox_max[i]
            # Düz olmalı, eksen boyunca kalınlığı olmamalı ve istenen konumda durmalı.
            if f.flat and (hi - lo) <= tol and abs(0.5 * (lo + hi) - value) <= tol:
                out.append(f.tag)
        return out

    def describe(self) -> str:
        if self.where in ("min", "max"):
            word = "en küçük" if self.where == "min" else "en büyük"
            return f"{self.axis}'in {word} olduğu düz sınır"
        return f"{self.axis} = {float(self.where):.6g} m düzlemindeki düz sınır"


@dataclass(frozen=True)
class _Cylinder(Selector):
    """Sabit yarıçaplı eğri sınırlar: silindir yüzü (3B) ya da çember yayı (2B)."""
    radius: float
    rtol: float

    def select(self, ctx: SelectionContext) -> List[int]:
        return [f.tag for f in ctx.faces
                if f.radius is not None
                and abs(f.radius - self.radius) <= self.rtol * self.radius]

    def describe(self) -> str:
        return f"yarıçapı {self.radius:.6g} m olan silindir/yay"


@dataclass(frozen=True)
class _InBox(Selector):
    """Kutusu verilen kutunun tamamen içinde kalan sınırlar."""
    lo: Tuple[float, ...]
    hi: Tuple[float, ...]

    def select(self, ctx: SelectionContext) -> List[int]:
        tol = ctx.tol
        n = len(self.lo)
        out = []
        for f in ctx.faces:
            inside = all(f.bbox_min[i] >= self.lo[i] - tol
                         and f.bbox_max[i] <= self.hi[i] + tol for i in range(n))
            if inside:
                out.append(f.tag)
        return out

    def describe(self) -> str:
        return f"{self.lo} – {self.hi} kutusunun içindeki sınırlar"


@dataclass(frozen=True)
class _Normal(Selector):
    """Dış normali verilen yöne bakan DÜZ sınırlar."""
    direction: Tuple[float, float, float]
    tol_deg: float

    def select(self, ctx: SelectionContext) -> List[int]:
        d = np.asarray(self.direction, dtype=float)
        d = d / np.linalg.norm(d)
        cos_min = np.cos(np.radians(self.tol_deg))
        return [f.tag for f in ctx.faces
                if f.flat and f.normal is not None
                and float(np.dot(f.normal, d)) >= cos_min]

    def describe(self) -> str:
        return f"dış normali {self.direction} yönüne bakan düz sınırlar"


@dataclass(frozen=True)
class _Nearest(Selector):
    """Verilen noktaya en yakın TEK sınır."""
    point: Tuple[float, float, float]

    def select(self, ctx: SelectionContext) -> List[int]:
        dist = sorted((ctx.distance(f.tag, self.point), f.tag) for f in ctx.faces)
        if len(dist) > 1 and dist[1][0] - dist[0][0] <= ctx.tol:
            raise BoundaryError(
                f"Nokta {self.point} iki sınıra eşit uzaklıkta "
                f"({dist[0][1]} ve {dist[1][1]} numaralı; uzaklık "
                f"{dist[0][0]:.3g} m). Noktayı istenen yüzün ortasına taşıyın.")
        return [dist[0][1]]

    def describe(self) -> str:
        return f"{self.point} noktasına en yakın sınır"


@dataclass(frozen=True)
class _Remaining(Selector):
    """Başka hiçbir seçicinin almadığı sınırlar (açıkça yazılmış 'geri kalan')."""

    def select(self, ctx: SelectionContext) -> List[int]:
        raise BoundaryError("'remaining' seçicisi tek başına çalıştırılamaz; "
                            "resolve_sets onu en sona bırakır.")

    def describe(self) -> str:
        return "geri kalan bütün sınırlar"


# --- Kullanıcının çağırdığı kurucular --------------------------------------

def plane_min(axis: str) -> Selector:
    """Parçanın `axis` ekseninde EN KÜÇÜK konumundaki düz sınır(lar).

    Örnek: `plane_min("x")` → "x'in en küçük olduğu yüz".
    """
    _axis_index(axis)
    return _PlaneAt(axis, "min")


def plane_max(axis: str) -> Selector:
    """Parçanın `axis` ekseninde EN BÜYÜK konumundaki düz sınır(lar)."""
    _axis_index(axis)
    return _PlaneAt(axis, "max")


def plane_at(axis: str, value: float) -> Selector:
    """`axis` = `value` [m] düzleminde yatan düz sınır(lar)."""
    _axis_index(axis)
    return _PlaneAt(axis, float(value))


def cylinder(radius: float, rtol: float = RADIUS_RTOL) -> Selector:
    """Yarıçapı `radius` [m] olan silindir yüzleri (3B) / çember yayları (2B).

    Aynı yarıçaplı bütün delikleri birlikte seçer ("6 mm'lik delikler").
    """
    if not radius > 0:
        raise BoundaryError("Silindir yarıçapı pozitif olmalı.")
    return _Cylinder(float(radius), float(rtol))


def in_box(lo: Sequence[float], hi: Sequence[float]) -> Selector:
    """Tamamı `lo`–`hi` kutusunun [m] içinde kalan sınırlar.

    `lo` ve `hi` 2 bileşenliyse (2B) z'ye bakılmaz.
    """
    lo_t, hi_t = tuple(float(v) for v in lo), tuple(float(v) for v in hi)
    if len(lo_t) != len(hi_t) or len(lo_t) not in (2, 3):
        raise BoundaryError("Kutu köşeleri 2 ya da 3 bileşenli ve eş boyda olmalı.")
    if any(h < l for l, h in zip(lo_t, hi_t)):
        raise BoundaryError("Kutuda hi ≥ lo olmalı.")
    return _InBox(lo_t, hi_t)


def normal(direction: Sequence[float], tol_deg: float = NORMAL_TOL_DEG) -> Selector:
    """Dış normali `direction` yönüne (± `tol_deg` derece) bakan düz sınırlar."""
    d = tuple(float(v) for v in direction)
    if len(d) != 3 or not np.linalg.norm(d) > 0:
        raise BoundaryError("Yön 3 bileşenli ve sıfırdan farklı olmalı.")
    return _Normal(d, float(tol_deg))


def nearest(point: Sequence[float]) -> Selector:
    """`point` [m] noktasına en yakın tek sınır. Eşitlik hâlinde hata verir."""
    p = tuple(float(v) for v in point)
    if len(p) == 2:
        p = p + (0.0,)
    if len(p) != 3:
        raise BoundaryError("Nokta 2 ya da 3 bileşenli olmalı.")
    return _Nearest(p)


def remaining() -> Selector:
    """Öbür seçicilerin almadığı bütün sınırlar.

    Sessiz bir varsayım değildir: kullanıcı "geri kalanlar şu adlı küme"
    diye AÇIKÇA yazar; o kümenin koşulu da kartta açıkça verilir.
    """
    return _Remaining()


def face_table(faces: Sequence[FaceInfo]) -> str:
    """Sınır yüzlerinin okunur listesi (hata iletileri ve yüz haritası için)."""
    return "\n".join("  " + f.describe() for f in faces)


def check_set_name(name: str) -> None:
    """Küme adı ASCII tanımlayıcı mı? Değilse `BoundaryError`."""
    if not isinstance(name, str) or not SET_NAME_PATTERN.match(name):
        raise BoundaryError(
            f"Küme adı {name!r} geçersiz: harf/alt çizgiyle başlayan, yalnız "
            "ASCII harf, rakam ve alt çizgi içeren (en çok 60 karakter) bir ad "
            "olmalı. Aynı ad analiz kartına ve CalculiX girdisine yazılır.")


def resolve_sets(ctx: SelectionContext,
                 sets: Mapping[str, Selector]) -> Dict[str, List[int]]:
    """Seçicileri çalıştırır: küme adı → sınır yüzü numaraları.

    Kurallar (hepsi `BoundaryError`):
        - hiçbir yüz seçmeyen seçici,
        - iki kümenin birden seçtiği yüz,
        - hiçbir kümeye girmeyen yüz (kümesiz sınır; ankastre SAYILMAZ).
    """
    if not sets:
        raise BoundaryError(
            "Hiç sınır kümesi tanımlanmamış. Her sınır yüzü adlandırılmalı "
            "(serbest olanlar da). Parçanın yüzleri:\n" + face_table(ctx.faces))
    by_tag = {f.tag: f for f in ctx.faces}
    owner: Dict[int, str] = {}
    result: Dict[str, List[int]] = {}
    rest_name: Optional[str] = None

    for name in sorted(sets):
        check_set_name(name)
        selector = sets[name]
        if not isinstance(selector, Selector):
            raise BoundaryError(f"'{name}': değer bir seçici olmalı "
                                "(plane_min, cylinder, in_box, normal, nearest, remaining).")
        if isinstance(selector, _Remaining):
            if rest_name is not None:
                raise BoundaryError(
                    f"'remaining' seçicisi yalnız bir kümede kullanılabilir "
                    f"('{rest_name}' ve '{name}').")
            rest_name = name
            continue
        tags = sorted(selector.select(ctx))
        if not tags:
            raise BoundaryError(
                f"'{name}' kümesinin seçicisi ({selector.describe()}) hiçbir "
                "sınırı seçmedi. Parçanın sınırları:\n" + face_table(ctx.faces))
        for t in tags:
            if t in owner:
                raise BoundaryError(
                    f"{by_tag[t].describe()} hem '{owner[t]}' hem '{name}' "
                    "kümesine giriyor. Her sınır tam olarak bir kümede olmalı.")
            owner[t] = name
        result[name] = tags

    left = sorted(t for t in by_tag if t not in owner)
    if rest_name is not None:
        if not left:
            raise BoundaryError(
                f"'{rest_name}' (geri kalanlar) kümesi boş: bütün sınırlar "
                "öbür kümelere girmiş. Bu kümeyi kaldırın.")
        result[rest_name] = left
    elif left:
        raise BoundaryError(
            f"{len(left)} sınır hiçbir kümede değil (kümesiz sınır ankastre ya "
            "da serbest SAYILMAZ; her biri açıkça adlandırılmalı):\n"
            + face_table([by_tag[t] for t in left]))
    return dict(sorted(result.items()))


# ===========================================================================
# 2. Mesh düzeyi: sınır elemanları, döngüler, kapsama denetimi
# ===========================================================================

#: Eleman türü → sınır elemanlarının yerel KÖŞE düğümleri.
#: 2B: kenar a→b eleman dolaşım yönündedir; eleman saat yönünün tersine
#:     dizildiğinden parça kenarın SOLUNDA kalır.
#: 3B: yüzün köşe sırası, normali (sağ el kuralı) elemandan DIŞARI bakacak
#:     biçimdedir (pozitif yönlü dörtyüzlü için).
_CORNER_FACETS = {
    "triangle": ((0, 1), (1, 2), (2, 0)),
    "tetra": ((0, 2, 1), (0, 1, 3), (1, 2, 3), (0, 3, 2)),
}
_LINEAR_OF = {"triangle": "triangle", "triangle6": "triangle",
              "tetra": "tetra", "tetra10": "tetra"}


def facet_local_nodes(cell_type: str) -> Tuple[Tuple[int, ...], ...]:
    """Bir elemanın sınır elemanlarının yerel düğüm numaraları (VTK sırası).

    Birinci derecede yalnız köşeler; ikinci derecede köşelerin ardından orta
    düğümler gelir (kenar: köşe0, köşe1, orta; üçgen yüz: 3 köşe + (0-1),
    (1-2), (2-0) kenar ortaları). Orta düğümler `model.MIDSIDE_EDGES`
    tablosundan bulunur; ikinci bir tablo yazılmaz.
    """
    if cell_type not in CELL_TYPES:
        raise BoundaryError(f"Bilinmeyen eleman türü: {cell_type!r}.")
    corners = _CORNER_FACETS[_LINEAR_OF[cell_type]]
    if cell_type not in MIDSIDE_EDGES:
        return corners
    mid_of = {frozenset(pair): mid for mid, pair in MIDSIDE_EDGES[cell_type].items()}
    out = []
    for facet in corners:
        k = len(facet)
        if k == 2:
            edges = [(facet[0], facet[1])]
        else:
            edges = [(facet[i], facet[(i + 1) % k]) for i in range(k)]
        out.append(tuple(facet) + tuple(mid_of[frozenset(e)] for e in edges))
    return tuple(out)


def _n_corners(cell_type: str) -> int:
    """Sınır elemanının köşe sayısı (2B'de 2, 3B'de 3)."""
    return CELL_TYPES[cell_type][0]


def extract_boundary_facets(cells: np.ndarray, cell_type: str) -> np.ndarray:
    """Eleman bağlantısından BÜTÜN sınır elemanlarını çıkarır.

    Bir kenar (2B) ya da yüz (3B) tam bir elemana aitse sınırdadır, iki
    elemana aitse içeridedir. İkiden çok elemana ait kenar/yüz bozuk mesh
    demektir ve hata verir.

    Returns:
        (n_sınır, m) int64; `FACET_TYPES[cell_type]` türünde, yönlü (2B'de
        parça solda, 3B'de normal dışarı). Satırlar belirlenimci sıradadır.
    """
    cells = np.asarray(cells)
    local = np.array(facet_local_nodes(cell_type), dtype=np.int64)   # (f, m)
    nc = _n_corners(cell_type)
    all_facets = cells[:, local].reshape(-1, local.shape[1])          # (n_el·f, m)
    keys = np.sort(all_facets[:, :nc], axis=1)
    _, first, counts = np.unique(keys, axis=0, return_index=True, return_counts=True)
    if np.any(counts > 2):
        raise BoundaryError(
            f"{int(np.sum(counts > 2))} kenar/yüz ikiden çok elemana ait: mesh "
            "bozuk (çakışan ya da üst üste binen elemanlar).")
    idx = np.sort(first[counts == 1])
    return np.ascontiguousarray(all_facets[idx], dtype=np.int64)


def _facet_keys(facets: np.ndarray, nc: int) -> List[Tuple[int, ...]]:
    """Sınır elemanlarının köşe anahtarları (sıralı köşe düğümleri)."""
    return [tuple(row) for row in np.sort(np.asarray(facets)[:, :nc], axis=1).tolist()]


def boundary_loops(cells: np.ndarray, cell_type: str) -> List[np.ndarray]:
    """2B mesh'in BÜTÜN sınır döngüleri.

    Her döngü kapalı bir kenar zinciridir ve köşe düğümlerinin sırasıyla
    verilir. Delikli plakada iki döngü çıkar: dış sınır ve delik. Parça
    kenarın solunda kaldığı için dış döngü saat yönünün tersine, delik
    döngüsü saat yönünde dolaşır (bkz. `loop_signed_areas`).

    Eski kod yalnız ilk döngüyü alıyordu; delik kayboluyordu (denetim M5).
    """
    if CELL_TYPES[cell_type][0] != 2:
        raise BoundaryError("boundary_loops yalnız 2B mesh içindir; 3B için "
                            "boundary_shells kullanın.")
    facets = extract_boundary_facets(cells, cell_type)
    start, end = facets[:, 0], facets[:, 1]
    if len(np.unique(start)) != len(start) or len(np.unique(end)) != len(end):
        raise BoundaryError(
            "Bir sınır düğümünden birden çok sınır kenarı çıkıyor: sınır "
            "kendine değiyor (tek noktada birleşen iki bölge). Böyle mesh "
            "desteklenmiyor.")
    nxt = dict(zip(start.tolist(), end.tolist()))
    loops: List[np.ndarray] = []
    seen = set()
    for s in sorted(nxt):
        if s in seen:
            continue
        loop = [s]
        seen.add(s)
        cur = nxt[s]
        while cur != s:
            if cur in seen or cur not in nxt:
                raise BoundaryError("Sınır kenarları kapalı döngü oluşturmuyor.")
            loop.append(cur)
            seen.add(cur)
            cur = nxt[cur]
        loops.append(np.array(loop, dtype=np.int64))
    return loops


def loop_signed_areas(points: np.ndarray, loops: Sequence[np.ndarray]) -> List[float]:
    """Döngülerin işaretli çokgen alanları (ayakkabı bağı formülü) [m²].

    Dış sınır pozitif, delikler negatif çıkar; toplamları köşe düğümlerinden
    kurulan çokgen bölgenin alanıdır.
    """
    out = []
    for loop in loops:
        x, y = points[loop, 0], points[loop, 1]
        out.append(float(0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)))
    return out


@dataclass(frozen=True)
class Shell:
    """3B mesh'in kapalı bir sınır kabuğu.

    Attributes:
        n_faces: kabuktaki üçgen yüz sayısı.
        euler: Euler karakteristiği χ = köşe − kenar + yüz. Kapalı yüzeyde
            χ = 2 − 2g; g "kulp" sayısıdır. Deliksiz blokta χ = 2; içinden
            boydan boya bir delik geçen blokta χ = 0.
    """
    n_faces: int
    euler: int

    @property
    def genus(self) -> int:
        """Kulp (boydan boya delik) sayısı g = (2 − χ) / 2."""
        return (2 - self.euler) // 2


def boundary_shells(cells: np.ndarray, cell_type: str) -> List[Shell]:
    """3B mesh'in sınır kabukları (birbirine kenarla bağlı yüz öbekleri).

    Dolu bir parçada tek kabuk vardır; içinde kapalı boşluk olan parçada
    boşluk başına bir kabuk daha çıkar. Boydan boya delik yeni kabuk
    oluşturmaz, kabuğun Euler karakteristiğini 2 azaltır.
    """
    if CELL_TYPES[cell_type][0] != 3:
        raise BoundaryError("boundary_shells yalnız 3B mesh içindir; 2B için "
                            "boundary_loops kullanın.")
    tri = extract_boundary_facets(cells, cell_type)[:, :3]
    n = len(tri)
    edges = np.sort(np.stack([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]],
                             axis=1).reshape(-1, 2), axis=1)
    uniq, inverse, counts = np.unique(edges, axis=0, return_inverse=True,
                                      return_counts=True)
    inverse = inverse.reshape(-1)
    if np.any(counts != 2):
        raise BoundaryError(
            f"{int(np.sum(counts != 2))} sınır kenarı tam iki sınır yüzüne ait "
            "değil: sınır yüzeyi kapalı değil ya da kendine değiyor.")
    # Birleştir-bul: aynı kenarı paylaşan iki yüz aynı kabuktadır.
    parent = np.arange(n)

    def find(i: int) -> int:
        root = i
        while parent[root] != root:
            root = parent[root]
        while parent[i] != root:
            parent[i], i = root, parent[i]
        return root

    face_of_edge = np.repeat(np.arange(n), 3)
    order = np.argsort(inverse, kind="stable")
    pairs = face_of_edge[order].reshape(-1, 2)
    for a, b in pairs.tolist():
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    roots = np.array([find(i) for i in range(n)])
    shells = []
    for r in np.unique(roots):
        mask = roots == r
        f = int(mask.sum())
        v = len(np.unique(tri[mask]))
        e = len(np.unique(inverse.reshape(n, 3)[mask]))
        shells.append(Shell(n_faces=f, euler=v - e + f))
    return shells


def count_boundary_loops(model: MeshModel) -> int:
    """Sınır döngüsü sayısı: 2B'de kapalı kenar zinciri, 3B'de kapalı kabuk."""
    if model.dim == 2:
        return len(boundary_loops(model.cells, model.cell_type))
    return len(boundary_shells(model.cells, model.cell_type))


def assign_boundary_sets(cells: np.ndarray, cell_type: str,
                         named_facets: Mapping[str, np.ndarray],
                         points: Optional[np.ndarray] = None) -> Dict[str, np.ndarray]:
    """Bağlantıdan çıkan sınır elemanlarını adlandırılmış kümelere dağıtır.

    Args:
        cells, cell_type: mesh.
        named_facets: küme adı → o kümeye ait olduğu BİLDİRİLEN sınır
            elemanları (düğüm sırası ve yönü önemsiz; köşe düğümleriyle
            eşlenir). Mesh hattında bu bildirim gmsh'in fiziksel gruplarından
            gelir.
        points: verilirse hata iletisinde kümesiz elemanların yeri yazılır.

    Returns:
        küme adı → (n, m) int64 sınır elemanları; yön ve orta düğümler
        ELEMAN BAĞLANTISINDAN alınır (bildirimden değil), yani küme içeriği
        mesh'in kendisiyle tutarlıdır.

    Hatalar (`BoundaryError`): kümesiz sınır elemanı; iki kümede birden
    bulunan eleman; sınırda olmayan bir elemanı içeren küme; orta düğümleri
    bildirimle uyuşmayan eleman.
    """
    facets = extract_boundary_facets(cells, cell_type)
    nc = _n_corners(cell_type)
    keys = _facet_keys(facets, nc)
    row_of = {k: i for i, k in enumerate(keys)}
    owner: List[Optional[str]] = [None] * len(keys)

    for name in sorted(named_facets):
        check_set_name(name)
        declared = np.asarray(named_facets[name])
        if declared.ndim != 2 or declared.shape[1] != facets.shape[1]:
            raise BoundaryError(
                f"'{name}': sınır elemanı biçimi (n, {facets.shape[1]}) olmalı "
                f"({FACET_TYPES[cell_type]}), gelen {declared.shape}.")
        if declared.shape[0] == 0:
            raise BoundaryError(f"'{name}' kümesi boş.")
        for k, row in zip(_facet_keys(declared, nc), declared.tolist()):
            i = row_of.get(k)
            if i is None:
                raise BoundaryError(
                    f"'{name}' kümesindeki bir eleman (köşe düğümleri {k}) "
                    "mesh'in sınırında değil.")
            if owner[i] is not None:
                raise BoundaryError(
                    f"Köşe düğümleri {k} olan sınır elemanı birden çok kez "
                    f"kümelenmiş ('{owner[i]}' ve '{name}'). Her sınır elemanı "
                    "tam olarak bir kümede olmalı.")
            if sorted(row) != sorted(facets[i].tolist()):
                raise BoundaryError(
                    f"'{name}': köşe düğümleri {k} olan sınır elemanının orta "
                    "düğümleri eleman bağlantısıyla uyuşmuyor.")
            owner[i] = name

    missing = [i for i, o in enumerate(owner) if o is None]
    if missing:
        where = ""
        if points is not None:
            centers = np.asarray(points)[facets[missing][:, :nc]].mean(axis=1)
            sample = "; ".join("(" + ", ".join(f"{v:.5g}" for v in c) + ")"
                               for c in centers[:5])
            where = f" İlk {min(5, len(missing))} tanesinin merkezi [m]: {sample}."
        raise BoundaryError(
            f"{len(missing)} sınır elemanı hiçbir kümede değil (toplam "
            f"{len(keys)}). Kümesiz sınır ankastre ya da serbest SAYILMAZ; her "
            f"sınır elemanı adlandırılmış bir kümede olmalı.{where}")

    owner_arr = np.array(owner)
    return {name: np.ascontiguousarray(facets[owner_arr == name])
            for name in sorted(named_facets)}


def check_boundary_cover(model: MeshModel) -> None:
    """Bir MeshModel'in sınır kümeleri sınırı TAM ve TEK KAT örtüyor mu?

    `assign_boundary_sets`'in bütün denetimlerini, modelin kendi kümelerine
    uygular. Elle kurulmuş ya da dışarıdan okunmuş mesh'ler için.
    """
    if not model.boundary_sets:
        raise BoundaryError("Mesh'te hiç sınır kümesi yok; bütün sınır kümesiz.")
    assign_boundary_sets(model.cells, model.cell_type, model.boundary_sets,
                         points=model.points)


__all__ = [
    "BoundaryError", "FaceInfo", "SelectionContext", "Selector",
    "plane_min", "plane_max", "plane_at", "cylinder", "in_box", "normal",
    "nearest", "remaining", "face_table", "check_set_name", "resolve_sets",
    "facet_local_nodes", "extract_boundary_facets", "boundary_loops",
    "loop_signed_areas", "Shell", "boundary_shells", "count_boundary_loops",
    "assign_boundary_sets", "check_boundary_cover",
]
