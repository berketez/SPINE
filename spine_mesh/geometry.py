"""
Parametrik geometriler ve STEP içe aktarma (gmsh, OpenCASCADE çekirdeği).

Bu modül bir parçayı TARİF eder; mesh'i `mesh.build_mesh` üretir. Tarif bir
`GeometrySpec`'tir: geometriyi kuran işlev + adlandırılmış sınır kümelerinin
seçicileri. gmsh küresel durumlu bir kütüphane olduğu için geometri ancak
`gmsh_session()` içinde kurulur; kullanıcı gmsh'e hiç dokunmaz.

Üreticiler (hepsi METRE alır):
    plate_with_hole   delikli dikdörtgen plaka (2B)
    notched_plate     U çentikli plaka, dibi yarıçaplı (2B)
    l_bracket         iç köşesi yuvarlatılmış L (2B)
    block_with_hole   boydan boya delikli blok (3B)
    import_step       STEP dosyası; birim beyanı ZORUNLU

Her üreticide sınırın TAMAMI adlandırılmış kümelere ayrılır ("sol_kenar",
"delik" …); kümeler gmsh'te fiziksel grup olarak tanımlanır. Kümeler ad
sezgisiyle değil geometrik seçicilerle kurulur (`boundary.py`); bir sınır
hiçbir kümeye ya da iki kümeye girerse hata verilir.

Eski `spine_geometry.py`'den farklar (denetim M5, M15; plan §3.3–3.4):
    - L'nin köşe yuvarlatması GERÇEKTEN uygulanır (eski kod 2B yüzeye
      `occ.fillet` çağırıyor, hata verince `except: pass` ile yutuyordu;
      burada yay doğrudan çizilir ve alanı testle doğrulanır).
    - Delik çevresi bir kümedir; kümesiz sınır hatadır.
    - STEP'te birim sessizce varsayılmaz.
    - Hiçbir hata yutulmaz.
"""

from __future__ import annotations

import logging
import os
import re
import tempfile
import threading
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from typing import Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

import gmsh
import numpy as np

from .boundary import (BoundaryError, FaceInfo, SelectionContext, Selector,
                       cylinder, face_table, in_box, plane_at, plane_max,
                       plane_min, resolve_sets)
from .constants import (CURVATURE_RTOL, HEADER_UNIT_FACTORS, NORMAL_PROBE_RTOL,
                        OCC_BBOX_PAD, OCC_TARGET_UNITS, REFINE_REACH_RADII,
                        UNIT_FACTORS)

logger = logging.getLogger("spine_mesh")

#: Parçanın kendisini (bütün elemanlarını) taşıyan fiziksel grubun adı.
DOMAIN_GROUP = "govde"


class GeometryError(ValueError):
    """Geometri tarifi ya da CAD içe aktarma hatası."""


# ===========================================================================
# gmsh oturumu
# ===========================================================================

_SESSION_LOCK = threading.Lock()


@contextmanager
def gmsh_session(model_name: str = "spine_mesh") -> Iterator[None]:
    """gmsh'i açar, iş bitince (hata olsa da) kapatır.

    gmsh tek bir küresel durum tutar; iki iş aynı anda kullanırsa birbirinin
    modelini bozar. Bu yüzden:
        - aynı süreçte aynı anda yalnız bir oturum açılabilir (kilit),
        - gmsh başka bir kod tarafından zaten açılmışsa onun modelini
          ezmek yerine hata verilir,
        - çıkışta `finalize` her durumda çağrılır; art arda çalışan testler
          birbirinden etkilenmez.

    Kullanıcının ~/.gmshrc ayarları okunmaz (yeniden üretilebilirlik);
    gmsh'in Ctrl-C yakalayıcısı kurulmaz (ana iş parçacığı dışında da çalışsın).
    """
    if not _SESSION_LOCK.acquire(blocking=False):
        raise GeometryError(
            "Aynı anda ikinci bir gmsh oturumu açılamaz (gmsh küresel durum "
            "tutar). Önceki işin bitmesini bekleyin.")
    try:
        if gmsh.isInitialized():
            raise GeometryError(
                "gmsh bu süreçte başka bir kod tarafından açılmış. spine_mesh "
                "kendi oturumunu yönetir; önce gmsh.finalize() çağrılmalı.")
        gmsh.initialize(readConfigFiles=False, interruptible=False)
        try:
            gmsh.option.setNumber("General.Terminal", 0)
            gmsh.option.setNumber("General.NumThreads", 1)
            gmsh.logger.start()
            try:
                gmsh.model.add(model_name)
                yield
            finally:
                # Günlük kapatılmazsa finalize'dan sonra da yaşar ve bir
                # sonraki oturumun iletilerine karışır [ölçüm].
                gmsh.logger.stop()
        finally:
            gmsh.finalize()
    finally:
        _SESSION_LOCK.release()


def session_messages(prefixes: Sequence[str] = ("Warning", "Error")) -> List[str]:
    """Açık oturumda gmsh'in o ana dek yazdığı uyarı ve hata satırları."""
    return [line for line in gmsh.logger.get() if line.startswith(tuple(prefixes))]


# ===========================================================================
# Geometri tarifi
# ===========================================================================

@dataclass(frozen=True)
class GeometrySpec:
    """Bir parçanın tarifi: nasıl kurulur, sınırı hangi kümelere ayrılır.

    Attributes:
        name: üreticinin adı ("plate_with_hole" …) ya da "step".
        dim: 2 (düzlem bölge) ya da 3 (katı).
        params: üreticinin girdileri (metre); mesh'in `meta`'sına yazılır.
        builder: gmsh oturumu içinde çağrılır, OCC geometrisini kurar.
        sets: küme adı → seçici. Sınırın TAMAMINI örtmelidir.
        refine_points: ((x, y, z), erim) çiftleri; keskin köşe gibi yarıçapı
            olmayan yerlerde sıklaştırma merkezi ve sıklaştırmanın küresel
            boyuta döndüğü uzaklık [m]. Eğri sınırlar (delik, yay) ayrıca
            kendiliğinden sıklaştırılır.
        bbox_min, bbox_max: parçanın kutusu [m]; yalnız STEP'te doludur
            (dosya okunurken ölçülür).
        faces: parçanın sınır yüzleri; yalnız STEP'te doludur. Seçici
            yazarken bakılacak "yüz haritası".
        notes: kullanıcıya gösterilecek açıklamalar (birim bilgisi …).
    """
    name: str
    dim: int
    params: Mapping[str, object]
    builder: Callable[[], None] = field(repr=False, compare=False)
    sets: Mapping[str, Selector] = field(default_factory=dict)
    refine_points: Tuple[Tuple[Tuple[float, float, float], float], ...] = ()
    bbox_min: Optional[Tuple[float, float, float]] = None
    bbox_max: Optional[Tuple[float, float, float]] = None
    faces: Tuple[FaceInfo, ...] = ()
    notes: Tuple[str, ...] = ()

    def with_sets(self, sets: Mapping[str, Selector]) -> "GeometrySpec":
        """Aynı parça, verilen sınır kümeleriyle (STEP için)."""
        return replace(self, sets=dict(sets))

    @property
    def size(self) -> Optional[Tuple[float, float, float]]:
        """Kutu boyutu (dx, dy, dz) [m]; ölçülmediyse None."""
        if self.bbox_min is None or self.bbox_max is None:
            return None
        return tuple(float(b - a) for a, b in zip(self.bbox_min, self.bbox_max))

    def summary(self) -> str:
        """Parçanın okunur özeti: kutu boyutu, birim notları, yüz listesi."""
        lines = [f"Parça: {self.name} ({self.dim}B)"]
        if self.size is not None:
            m = " × ".join(f"{v:.6g}" for v in self.size)
            mm = " × ".join(f"{1e3 * v:.6g}" for v in self.size)
            lines.append(f"Kutu boyutu: {mm} mm  ({m} m)")
        lines.extend(self.notes)
        if self.faces:
            lines.append(f"Sınırlar ({len(self.faces)}):")
            lines.append(face_table(self.faces))
        return "\n".join(lines)


@dataclass(frozen=True)
class RealizedGeometry:
    """Oturum içinde kurulmuş geometri (yalnız oturum açıkken geçerli).

    Attributes:
        dim: 2 ya da 3.
        domain_tag: parçanın gmsh numarası (yüzey ya da hacim).
        faces: sınır yüzleri/kenarları.
        set_tags: küme adı → sınır numaraları (seçiciler çözülmüşse).
        bbox_min, bbox_max: parça kutusu [m], OCC payı düşülmüş.
        refinements: (boyut, numaralar, erim) — sıklaştırma kaynakları.
    """
    dim: int
    domain_tag: int
    faces: Tuple[FaceInfo, ...]
    set_tags: Dict[str, List[int]]
    bbox_min: Tuple[float, float, float]
    bbox_max: Tuple[float, float, float]
    refinements: Tuple[Tuple[int, Tuple[int, ...], float], ...]


# ---------------------------------------------------------------------------
# CAD sorguları (oturum içinde)
# ---------------------------------------------------------------------------

_CURVE_FRACTIONS = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
_SURFACE_FRACTIONS = np.array([0.5, 0.25, 0.75, 0.1, 0.9])


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v)


def _outward(n: np.ndarray, x0: np.ndarray, domain: Tuple[int, int],
             step: float) -> Optional[Tuple[float, float, float]]:
    """n'yi parçadan dışarı bakacak biçimde yönlendirir.

    x0 sınır üzerinde bir noktadır. x0 ± step·n noktalarından hangisi
    parçanın içindeyse normal öbür yöne bakar. İkisi de içeride ya da ikisi
    de dışarıdaysa (çok ince cidar, teğet durum) yön saptanamaz → None.
    """
    plus = gmsh.model.isInside(domain[0], domain[1], list(x0 + step * n)) > 0
    minus = gmsh.model.isInside(domain[0], domain[1], list(x0 - step * n)) > 0
    if plus == minus:
        return None
    out = -n if plus else n
    return tuple(float(v) + 0.0 for v in out)


def _curve_info(tag: int, domain: Tuple[int, int], diag: float) -> FaceInfo:
    """2B parçanın bir sınır kenarını ölçer."""
    lo, hi = gmsh.model.getParametrizationBounds(1, tag)
    ts = lo[0] + _CURVE_FRACTIONS * (hi[0] - lo[0])
    k = np.abs(np.asarray(gmsh.model.getCurvature(1, tag, list(ts)), dtype=float))
    flat = bool(np.all(k * diag <= CURVATURE_RTOL))
    radius = None
    if not flat and k.min() > 0 and (k.max() - k.min()) <= CURVATURE_RTOL * k.max():
        radius = float(1.0 / k.mean())
    normal = None
    if flat:
        t_mid = [float(ts[2])]
        tangent = np.asarray(gmsh.model.getDerivative(1, tag, t_mid), dtype=float)
        x0 = np.asarray(gmsh.model.getValue(1, tag, t_mid), dtype=float)
        n = _unit(np.array([tangent[1], -tangent[0], 0.0]))
        normal = _outward(n, x0, domain, NORMAL_PROBE_RTOL * diag)
    return _face_info(1, tag, flat, radius, normal)


def _surface_info(tag: int, domain: Tuple[int, int], diag: float) -> FaceInfo:
    """3B parçanın bir sınır yüzünü ölçer."""
    lo, hi = gmsh.model.getParametrizationBounds(2, tag)
    grid = [(lo[0] + fu * (hi[0] - lo[0]), lo[1] + fv * (hi[1] - lo[1]))
            for fu in _SURFACE_FRACTIONS for fv in _SURFACE_FRACTIONS]
    flat_params = [c for uv in grid for c in uv]
    k1, k2, _, _ = gmsh.model.getPrincipalCurvatures(tag, flat_params)
    a = np.maximum(np.abs(k1), np.abs(k2))      # büyük asal eğrilik
    b = np.minimum(np.abs(k1), np.abs(k2))      # küçük asal eğrilik
    flat = bool(np.all(a * diag <= CURVATURE_RTOL))
    radius = None
    # Silindir: bir asal eğrilik sıfır, öbürü her yerde aynı (1 / yarıçap).
    if (not flat and np.all(b * diag <= CURVATURE_RTOL) and a.min() > 0
            and (a.max() - a.min()) <= CURVATURE_RTOL * a.max()):
        radius = float(1.0 / a.mean())
    normal = None
    if flat:
        # Parametre kutusunun ortası yüzdeki bir deliğe düşebilir; yüzün
        # gerçekten içinde olan ilk örnek noktayı kullan.
        for uv in grid:
            x0 = np.asarray(gmsh.model.getValue(2, tag, list(uv)), dtype=float)
            if gmsh.model.isInside(2, tag, list(x0)) > 0:
                n = _unit(np.asarray(gmsh.model.getNormal(tag, list(uv)), dtype=float))
                normal = _outward(n, x0, domain, NORMAL_PROBE_RTOL * diag)
                break
    return _face_info(2, tag, flat, radius, normal)


def _face_info(dim: int, tag: int, flat: bool, radius: Optional[float],
               normal: Optional[Tuple[float, float, float]]) -> FaceInfo:
    bb = gmsh.model.getBoundingBox(dim, tag)
    return FaceInfo(
        tag=int(tag), dim=dim, kind=gmsh.model.getType(dim, tag),
        measure=float(gmsh.model.occ.getMass(dim, tag)),
        center=tuple(float(v) for v in gmsh.model.occ.getCenterOfMass(dim, tag)),
        bbox_min=tuple(float(v) for v in bb[:3]),
        bbox_max=tuple(float(v) for v in bb[3:]),
        flat=flat, radius=radius, normal=normal)


def _entity_distance(dim: int, tag: int, point: Sequence[float]) -> float:
    """Noktanın bir CAD nesnesine (yüz, kenar, köşe) uzaklığı [m].

    gmsh'in "en yakın nokta" sorgusu yüzün KIRPILMAMIŞ taban yüzeyine
    izdüşüm verir [ölçüm]: sonuç yüzün dışına (ör. deliğin içine) düşebilir.
    O durumda en yakın nokta yüzün kenarlarındadır; kenarlara, oradan
    köşelere inilir.
    """
    p = np.asarray(point, dtype=float)
    if dim == 0:
        return float(np.linalg.norm(p - np.asarray(gmsh.model.getValue(0, tag, []))))
    closest, param = gmsh.model.getClosestPoint(dim, tag, list(p))
    d_here = float(np.linalg.norm(p - np.asarray(closest, dtype=float)))
    if dim == 2:
        on_entity = gmsh.model.isInside(2, tag, list(closest)) > 0
    else:
        lo, hi = gmsh.model.getParametrizationBounds(1, tag)
        on_entity = lo[0] <= param[0] <= hi[0]
    if on_entity:
        return d_here
    children = gmsh.model.getBoundary([(dim, tag)], combined=False, oriented=False)
    if not children:
        return d_here
    return min(_entity_distance(d, t, p) for d, t in children)


def realize(spec: GeometrySpec, resolve: bool = True) -> RealizedGeometry:
    """Tarifi AÇIK gmsh oturumunda kurar; sınırı ölçer; kümeleri tanımlar.

    Args:
        spec: geometri tarifi.
        resolve: True ise seçiciler çalıştırılır ve fiziksel gruplar
            tanımlanır (sınırın tamamı örtülmüyorsa hata). False ise yalnız
            geometri kurulup ölçülür (STEP'e ilk bakış).
    """
    spec.builder()
    gmsh.model.occ.synchronize()
    return _measure(spec.dim, spec.sets, spec.refine_points, resolve)


def _measure(dim: int, sets: Mapping[str, Selector],
             refine_points: Sequence[Tuple[Sequence[float], float]],
             resolve: bool) -> RealizedGeometry:
    """Kurulmuş ve eşitlenmiş (synchronize) geometriyi ölçer; kümeleri tanımlar."""
    higher = [e for d in range(dim + 1, 4) for e in gmsh.model.getEntities(d)]
    domains = gmsh.model.getEntities(dim)
    if higher or len(domains) != 1:
        raise GeometryError(
            f"{dim}B tek parça bekleniyordu; bulunan: "
            f"{len(domains)} adet {dim}B nesne, {len(higher)} adet daha "
            "yüksek boyutlu nesne. Çok parçalı montaj desteklenmiyor.")
    domain = domains[0]

    bb = np.asarray(gmsh.model.getBoundingBox(*domain), dtype=float)
    bbox_min = tuple(float(v) for v in bb[:3] + OCC_BBOX_PAD)
    bbox_max = tuple(float(v) for v in bb[3:] - OCC_BBOX_PAD)
    diag = float(np.linalg.norm(np.subtract(bbox_max, bbox_min)))
    if not diag > 0:
        raise GeometryError("Parçanın kutusu sıfır boyutlu.")
    if dim == 2 and max(abs(bbox_min[2]), abs(bbox_max[2])) > 4 * OCC_BBOX_PAD:
        raise GeometryError(
            "2B parça z = 0 düzleminde olmalı (kutu z aralığı "
            f"{bbox_min[2]:.3g} … {bbox_max[2]:.3g} m). Eğri ya da eğik yüzey "
            "kabuk modelidir; bu aşamada desteklenmiyor.")

    boundary = gmsh.model.getBoundary([domain], combined=True, oriented=False)
    measure = _curve_info if dim == 2 else _surface_info
    faces = tuple(measure(tag, domain, diag) for _, tag in sorted(boundary))
    if not faces:
        raise GeometryError("Parçanın sınırı bulunamadı.")

    set_tags: Dict[str, List[int]] = {}
    if resolve:
        ctx = SelectionContext(
            faces=faces, bbox_min=bbox_min, bbox_max=bbox_max,
            distance=lambda tag, point: _entity_distance(dim - 1, tag, point))
        set_tags = resolve_sets(ctx, sets)
        if DOMAIN_GROUP in set_tags:
            raise BoundaryError(f"'{DOMAIN_GROUP}' adı parçanın kendisine ayrılmıştır.")
        for name, tags in set_tags.items():
            gmsh.model.addPhysicalGroup(dim - 1, tags, name=name)
        gmsh.model.addPhysicalGroup(dim, [domain[1]], name=DOMAIN_GROUP)

    # Sıklaştırma kaynakları: sabit yarıçaplı her eğri sınır (delik, çentik
    # dibi, köşe yuvarlatması) + tarifte verilen keskin köşe noktaları.
    by_radius: Dict[float, List[int]] = {}
    for f in faces:
        if f.radius is not None:
            by_radius.setdefault(float(f"{f.radius:.9e}"), []).append(f.tag)
    refinements = [(dim - 1, tuple(tags), REFINE_REACH_RADII * r)
                   for r, tags in sorted(by_radius.items())]
    for xyz, reach in refine_points:
        refinements.append((0, (_find_point(xyz, diag),), float(reach)))

    return RealizedGeometry(dim=dim, domain_tag=int(domain[1]), faces=faces,
                            set_tags=set_tags, bbox_min=bbox_min, bbox_max=bbox_max,
                            refinements=tuple(refinements))


def _find_point(xyz: Sequence[float], diag: float) -> int:
    """Verilen koordinattaki CAD köşe noktasının numarası."""
    target = np.asarray(xyz, dtype=float)
    best = None
    for _, tag in gmsh.model.getEntities(0):
        d = float(np.linalg.norm(np.asarray(gmsh.model.getValue(0, tag, [])) - target))
        if best is None or d < best[0]:
            best = (d, tag)
    if best is None or best[0] > 1e-9 * diag + OCC_BBOX_PAD:
        raise GeometryError(
            f"Sıklaştırma noktası {tuple(xyz)} parçanın bir köşesinde değil.")
    return int(best[1])


def inspect_geometry(spec: GeometrySpec) -> GeometrySpec:
    """Parçayı kurup ölçer: kutu boyutu ve sınır listesi doldurulmuş tarif.

    Mesh üretmez. `print(inspect_geometry(spec).summary())` parçanın "yüz
    haritası"nı yazdırır; seçici yazmadan önce bakmak içindir.
    """
    with gmsh_session():
        real = realize(spec, resolve=False)
    return replace(spec, bbox_min=real.bbox_min, bbox_max=real.bbox_max,
                   faces=real.faces)


# ===========================================================================
# Parametrik üreticiler
# ===========================================================================

def _positive(**values: float) -> None:
    for name, v in values.items():
        if not (isinstance(v, (int, float)) and np.isfinite(v) and v > 0):
            raise GeometryError(f"{name} pozitif ve sonlu bir sayı olmalı [m]; gelen {v!r}.")


def plate_with_hole(width: float, height: float, hole_radius: float,
                    hole_center: Optional[Sequence[float]] = None) -> GeometrySpec:
    """Dairesel delikli dikdörtgen plaka (2B, z = 0 düzleminde).

    Plaka [0, width] × [0, height] dikdörtgenidir. Alanı
    width·height − π·hole_radius².

    Args:
        width, height: kenar uzunlukları [m].
        hole_radius: delik yarıçapı [m].
        hole_center: delik merkezi (x, y) [m]; verilmezse plakanın ortası.

    Sınır kümeleri: sol_kenar (x = 0), sag_kenar (x = width),
    alt_kenar (y = 0), ust_kenar (y = height), delik.
    """
    _positive(width=width, height=height, hole_radius=hole_radius)
    cx, cy = (0.5 * width, 0.5 * height) if hole_center is None else map(float, hole_center)
    if not (hole_radius < cx < width - hole_radius
            and hole_radius < cy < height - hole_radius):
        raise GeometryError("Delik plakanın tamamen içinde kalmalı (kenara değmemeli).")

    def builder() -> None:
        occ = gmsh.model.occ
        plate = occ.addRectangle(0.0, 0.0, 0.0, width, height)
        hole = occ.addDisk(cx, cy, 0.0, hole_radius, hole_radius)
        occ.cut([(2, plate)], [(2, hole)])

    return GeometrySpec(
        name="plate_with_hole", dim=2,
        params={"width": width, "height": height, "hole_radius": hole_radius,
                "hole_center": (cx, cy)},
        builder=builder,
        sets={"sol_kenar": plane_min("x"), "sag_kenar": plane_max("x"),
              "alt_kenar": plane_min("y"), "ust_kenar": plane_max("y"),
              "delik": cylinder(hole_radius)})


def notched_plate(width: float, height: float, notch_depth: float,
                  notch_radius: float, notch_x: Optional[float] = None) -> GeometrySpec:
    """Üst kenarından U çentikli dikdörtgen plaka (2B).

    Plaka [0, width] × [0, height]. Çentik üst kenardan aşağı iner: genişliği
    2·notch_radius, derinliği notch_depth (üst kenardan çentik dibinin en alt
    noktasına), dibi notch_radius yarıçaplı yarım dairedir. Çentiğin
    kapladığı alan 2r·(d − r) + π·r²/2.

    Args:
        width, height: plaka boyutları [m]. Çekme yükü genellikle x yönündedir.
        notch_depth: çentik derinliği d [m]; d ≥ r olmalı.
        notch_radius: çentik dibi yarıçapı r [m].
        notch_x: çentik ekseninin x konumu [m]; verilmezse width / 2.

    Sınır kümeleri: sol_kenar, sag_kenar, alt_kenar, ust_kenar (çentiğin iki
    yanındaki iki parça), centik (iki yanak + dip yayı).
    """
    _positive(width=width, height=height, notch_depth=notch_depth,
              notch_radius=notch_radius)
    x0 = 0.5 * width if notch_x is None else float(notch_x)
    r, d = float(notch_radius), float(notch_depth)
    if d < r:
        raise GeometryError("Çentik derinliği yarıçaptan küçük olamaz (d ≥ r).")
    if not d < height:
        raise GeometryError("Çentik plakayı boydan boya kesemez (d < height).")
    if not (r < x0 < width - r):
        raise GeometryError("Çentik plakanın yan kenarlarına değmemeli.")
    y_center = height - d + r          # dip yayının merkezi

    def builder() -> None:
        occ = gmsh.model.occ
        plate = occ.addRectangle(0.0, 0.0, 0.0, width, height)
        tools = [(2, occ.addDisk(x0, y_center, 0.0, r, r)),
                 # Yanaklar: dip merkezinden üst kenarın r kadar üstüne uzanan şerit.
                 (2, occ.addRectangle(x0 - r, y_center, 0.0, 2.0 * r, d))]
        occ.cut([(2, plate)], tools)

    return GeometrySpec(
        name="notched_plate", dim=2,
        params={"width": width, "height": height, "notch_depth": d,
                "notch_radius": r, "notch_x": x0},
        builder=builder,
        sets={"sol_kenar": plane_min("x"), "sag_kenar": plane_max("x"),
              "alt_kenar": plane_min("y"), "ust_kenar": plane_max("y"),
              "centik": in_box((x0 - r, height - d), (x0 + r, height))})


def l_bracket(leg_x: float, leg_y: float, thickness: float,
              fillet_radius: float = 0.0, outer_radius: float = 0.0) -> GeometrySpec:
    """L biçimli plaka; iç (girintili) köşesi yuvarlatılabilir (2B).

    Köşeleri sırasıyla (0,0), (leg_x,0), (leg_x,t), (t,t), (t,leg_y),
    (0,leg_y) olan L; t = thickness kol genişliğidir. Yuvarlatmasız alan
    leg_x·t + (leg_y − t)·t.

    İç köşe (t, t) GİRİNTİLİ köşedir: keskin bırakılırsa gerilme kuramsal
    olarak sonsuzdur. `fillet_radius` = r verilirse köşe, iki iç kenara teğet
    r yarıçaplı yayla doldurulur; bu MALZEME EKLER, alan r²·(1 − π/4) kadar
    BÜYÜR. `outer_radius` = R verilirse dış köşe (0,0) yuvarlatılır; bu
    malzeme alır, alan R²·(1 − π/4) kadar KÜÇÜLÜR.

    Args:
        leg_x: yatay kolun dış uzunluğu [m].
        leg_y: düşey kolun dış uzunluğu [m].
        thickness: kol genişliği t [m].
        fillet_radius: iç köşe yuvarlatma yarıçapı r [m]; 0 → keskin köşe.
        outer_radius: dış köşe yuvarlatma yarıçapı R [m]; 0 → keskin.

    Sınır kümeleri: alt_kenar (y = 0), sol_kenar (x = 0), sag_uc (x = leg_x),
    ust_uc (y = leg_y), ic_yatay (y = t), ic_dusey (x = t); r > 0 ise
    ic_kose, R > 0 ise dis_kose.
    """
    _positive(leg_x=leg_x, leg_y=leg_y, thickness=thickness)
    a, b, t = float(leg_x), float(leg_y), float(thickness)
    r, big_r = float(fillet_radius), float(outer_radius)
    if r < 0 or big_r < 0:
        raise GeometryError("Yuvarlatma yarıçapları negatif olamaz.")
    if not (t < a and t < b):
        raise GeometryError("Kol genişliği iki kol uzunluğundan da küçük olmalı.")
    if not r < min(a - t, b - t):
        raise GeometryError("İç köşe yarıçapı iç kenarlardan kısa olmalı.")
    if not big_r <= t:
        raise GeometryError("Dış köşe yarıçapı kol genişliğini aşamaz.")

    def builder() -> None:
        occ = gmsh.model.occ
        curves: List[int] = []

        def point(x: float, y: float) -> int:
            return occ.addPoint(x, y, 0.0)

        def line(p: int, q: int) -> None:
            curves.append(occ.addLine(p, q))

        centers: List[int] = []

        def arc(p: int, center: Tuple[float, float], q: int) -> None:
            centers.append(point(*center))
            curves.append(occ.addCircleArc(p, centers[-1], q))

        # Dış sınır saat yönünün tersine dolaşılır.
        if big_r > 0:
            start, heel_end = point(big_r, 0.0), point(0.0, big_r)
        else:
            start = heel_end = point(0.0, 0.0)
        p_a0, p_at = point(a, 0.0), point(a, t)
        line(start, p_a0)                      # alt kenar
        line(p_a0, p_at)                       # yatay kolun ucu
        if r > 0:
            q1, q2 = point(t + r, t), point(t, t + r)
            line(p_at, q1)                     # iç yatay kenar
            arc(q1, (t + r, t + r), q2)        # İÇ KÖŞE YUVARLATMASI
        else:
            q2 = point(t, t)
            line(p_at, q2)
        p_tb, p_0b = point(t, b), point(0.0, b)
        line(q2, p_tb)                         # iç düşey kenar
        line(p_tb, p_0b)                       # düşey kolun ucu
        line(p_0b, heel_end)                   # sol kenar
        if big_r > 0:
            arc(heel_end, (big_r, big_r), start)   # dış köşe yuvarlatması
        occ.addPlaneSurface([occ.addCurveLoop(curves)])
        # Yay merkezleri yalnız çizim yardımcısıydı; parçanın köşesi değiller.
        if centers:
            occ.remove([(0, c) for c in centers])

    sets: Dict[str, Selector] = {
        "alt_kenar": plane_min("y"), "sol_kenar": plane_min("x"),
        "sag_uc": plane_max("x"), "ust_uc": plane_max("y"),
        "ic_yatay": plane_at("y", t), "ic_dusey": plane_at("x", t)}
    refine_points: Tuple = ()
    if r > 0:
        sets["ic_kose"] = in_box((t, t), (t + r, t + r))
    else:
        # Keskin girintili köşe: yarıçap yok, sıklaştırma merkezi köşenin kendisi.
        refine_points = (((t, t, 0.0), t),)
    if big_r > 0:
        sets["dis_kose"] = in_box((0.0, 0.0), (big_r, big_r))

    return GeometrySpec(
        name="l_bracket", dim=2,
        params={"leg_x": a, "leg_y": b, "thickness": t, "fillet_radius": r,
                "outer_radius": big_r},
        builder=builder, sets=sets, refine_points=refine_points)


def block_with_hole(length: float, width: float, height: float, hole_radius: float,
                    hole_center: Optional[Sequence[float]] = None) -> GeometrySpec:
    """z yönünde boydan boya dairesel delikli dikdörtgen blok (3B).

    Blok [0, length] × [0, width] × [0, height]. Hacmi
    length·width·height − π·hole_radius²·height.

    Args:
        length, width, height: x, y, z boyutları [m].
        hole_radius: delik yarıçapı [m].
        hole_center: delik ekseninin (x, y) konumu [m]; verilmezse orta.

    Sınır kümeleri: sol_yuz (x = 0), sag_yuz (x = length), on_yuz (y = 0),
    arka_yuz (y = width), alt_yuz (z = 0), ust_yuz (z = height), delik.
    """
    _positive(length=length, width=width, height=height, hole_radius=hole_radius)
    cx, cy = (0.5 * length, 0.5 * width) if hole_center is None else map(float, hole_center)
    if not (hole_radius < cx < length - hole_radius
            and hole_radius < cy < width - hole_radius):
        raise GeometryError("Delik bloğun yan yüzlerine değmemeli.")

    def builder() -> None:
        occ = gmsh.model.occ
        block = occ.addBox(0.0, 0.0, 0.0, length, width, height)
        # Silindir bloğu iki yandan aşar ki kesim temiz olsun.
        hole = occ.addCylinder(cx, cy, -0.5 * height, 0.0, 0.0, 2.0 * height, hole_radius)
        occ.cut([(3, block)], [(3, hole)])

    return GeometrySpec(
        name="block_with_hole", dim=3,
        params={"length": length, "width": width, "height": height,
                "hole_radius": hole_radius, "hole_center": (cx, cy)},
        builder=builder,
        sets={"sol_yuz": plane_min("x"), "sag_yuz": plane_max("x"),
              "on_yuz": plane_min("y"), "arka_yuz": plane_max("y"),
              "alt_yuz": plane_min("z"), "ust_yuz": plane_max("z"),
              "delik": cylinder(hole_radius)})


# ===========================================================================
# STEP
# ===========================================================================

_SI_PREFIX_UNITS = {"$": "m", ".MILLI.": "mm", ".CENTI.": "cm"}


def read_step_length_unit(path: str) -> Optional[str]:
    """STEP dosyasının BAŞLIĞINDA yazan uzunluk birimi.

    Dosyanın geometri bağlamının (GLOBAL_UNIT_ASSIGNED_CONTEXT) gösterdiği
    uzunluk birimi okunur.

    Returns:
        "mm", "cm", "m", "inch"; birim bulunamazsa None; dosyada birbirinden
        farklı birimler ya da tanınmayan bir birim varsa "belirsiz".
    """
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        compact = re.sub(r"\s+", "", fh.read()).upper()
    entities = dict(re.findall(r"(#\d+)=([^;]*);", compact))
    found = set()
    for refs in re.findall(r"GLOBAL_UNIT_ASSIGNED_CONTEXT\(\(([#\d,]+)\)\)", compact):
        for ref in refs.split(","):
            body = entities.get(ref, "")
            if "LENGTH_UNIT()" not in body:
                continue
            si = re.search(r"SI_UNIT\((\$|\.[A-Z]+\.),\.METRE\.\)", body)
            if si:
                found.add(_SI_PREFIX_UNITS.get(si.group(1), "belirsiz"))
            elif "CONVERSION_BASED_UNIT('INCH'" in body:
                found.add("inch")
            else:
                found.add("belirsiz")
    if not found:
        return None
    return found.pop() if len(found) == 1 else "belirsiz"


_REQUIRED = object()


def import_step(path, *, unit=_REQUIRED,
                sets: Optional[Mapping[str, Selector]] = None,
                on_header_conflict: str = "error") -> GeometrySpec:
    """STEP dosyasından parça. Birim beyanı ZORUNLUDUR.

    STEP dosyaları çoğunlukla milimetredir; SPINE metre kullanır. Birim
    sessizce varsayılırsa parça 1000 kat küçük ya da büyük gelir (plan
    §3.3: milimetre başlıklı 0,1'lik model, metre seçilince 0,0001 oldu).
    Burada kural şudur:

        - `unit`, dosyadaki sayıların birimi için SİZİN beyanınızdır
          ("mm" ya da "m"). Verilmezse hata.
        - Dosyanın başlığında yazan birim ayrıca okunur. Beyanla aynıysa
          parça metreye çevrilir.
        - Başlık beyanla ÇELİŞİYORSA varsayılan davranış hatadır; ileti iki
          yoruma göre kutu boyutunu da yazar. Başlığın yanlış olduğundan
          eminseniz `on_header_conflict="declared"` ile beyan esas alınır
          (uyarı düşülür). gmsh'in kendi yazdığı STEP'ler böyledir: sayıları
          olduğu gibi yazar ama başlığa hep "milimetre" koyar [ölçüm].
        - Ölçeklenmiş parçanın kutu boyutu dönen tarifte durur
          (`spec.size`, `print(spec.summary())`) ve günlüğe yazılır.
          Mesh'ten önce bakın: "bu parça 100 × 60 × 20 mm, doğru mu?"

    Args:
        path: .step / .stp dosyası.
        unit: "mm" ya da "m" — zorunlu.
        sets: küme adı → seçici. Verilmezse parça yalnız incelenebilir;
            `spec.with_sets({...})` ile sonradan eklenir. STEP yüzlerinin adı
            yoktur; `spec.faces` / `spec.summary()` yüz listesini verir.
        on_header_conflict: "error" (varsayılan) ya da "declared".

    Returns:
        Kutu boyutu ve yüz listesi doldurulmuş `GeometrySpec`.
    """
    if unit is _REQUIRED or unit is None:
        raise GeometryError(
            "import_step: birim (unit) yazılmadı. unit='mm' ya da unit='m' "
            "açıkça verilmeli; birim sessizce varsayılmaz.")
    if unit not in UNIT_FACTORS:
        raise GeometryError(f"unit {tuple(UNIT_FACTORS)} içinden olmalı; gelen {unit!r}.")
    if on_header_conflict not in ("error", "declared"):
        raise GeometryError("on_header_conflict 'error' ya da 'declared' olmalı.")
    path = os.fspath(path)
    if not os.path.isfile(path):
        raise GeometryError(f"STEP dosyası bulunamadı: {path}")
    if os.path.splitext(path)[1].lower() not in (".step", ".stp"):
        raise GeometryError("Dosya uzantısı .step ya da .stp olmalı.")

    header = read_step_length_unit(path)
    if header not in HEADER_UNIT_FACTORS:
        raise GeometryError(
            "STEP başlığındaki uzunluk birimi "
            + ("bulunamadı" if header is None else "tanınmadı ya da dosyada birden çok birim var")
            + f" ({path}). Bu durumda dosyadaki sayılar güvenle ölçeklenemez; "
            "dosyayı CAD programında milimetre ya da metre olarak yeniden kaydedin.")
    f_header, f_declared = HEADER_UNIT_FACTORS[header], UNIT_FACTORS[unit]
    conflict = header != unit

    # OCC dosyayı okurken başlıktaki birimden "hedef birim"e çevirir:
    #   gmsh koordinatı = dosyadaki sayı × f_header / f_hedef.
    # İstenen: dosyadaki sayı × f_declared. Demek ki f_hedef = f_header / f_declared.
    wanted = f_header / f_declared
    target = next((name for name, f in OCC_TARGET_UNITS.items()
                   if abs(f - wanted) <= 1e-12 * wanted), None)
    dilate = 1.0
    if target is None:
        # Uygun hedef birim yok: metreye çevirt, kalan çarpanı elle uygula.
        # (Elle ölçekleme yüzeyleri spline'a çevirir [ölçüm]; seçiciler türe
        # değil eğriliğe baktığı için çalışmayı sürdürür.)
        target, dilate = "M", f_declared / f_header

    def builder() -> None:
        gmsh.option.setString("Geometry.OCCTargetUnit", target)
        shapes = gmsh.model.occ.importShapes(path)
        if not shapes:
            raise GeometryError(f"STEP dosyasından hiçbir şekil okunamadı: {path}")
        if dilate != 1.0:
            gmsh.model.occ.dilate(shapes, 0.0, 0.0, 0.0, dilate, dilate, dilate)

    # Boyutu belirle ve parçayı ölç (mesh üretmeden).
    with gmsh_session():
        builder()
        gmsh.model.occ.synchronize()
        dim = 3 if gmsh.model.getEntities(3) else 2
        if not gmsh.model.getEntities(dim):
            raise GeometryError(f"STEP dosyasında yüzey ya da hacim yok: {path}")
        real = _measure(dim, {}, (), resolve=False)
    spec = GeometrySpec(
        name="step", dim=dim,
        params={"path": path, "unit": unit, "header_unit": header,
                "on_header_conflict": on_header_conflict},
        builder=builder, sets=dict(sets or {}),
        bbox_min=real.bbox_min, bbox_max=real.bbox_max, faces=real.faces)

    size = np.asarray(spec.size)
    notes = [f"Birim beyanı: {unit}; dosya başlığındaki birim: {header}."]
    if conflict:
        as_header = " × ".join(f"{1e3 * v:.6g}" for v in size * f_header / f_declared)
        as_declared = " × ".join(f"{1e3 * v:.6g}" for v in size)
        detail = (f"Beyana göre ({unit}) kutu {as_declared} mm; başlığa göre "
                  f"({header}) kutu {as_header} mm.")
        if on_header_conflict == "error":
            raise GeometryError(
                f"STEP birimi çelişkili: siz '{unit}' dediniz, dosya başlığı "
                f"'{header}' diyor ({path}). {detail} Doğrusu beyanınızsa "
                "on_header_conflict='declared' verin; doğrusu başlıksa "
                f"unit='{header}' yazın.")
        notes.append("UYARI: başlık beyanla çelişiyor; BEYAN esas alındı. " + detail)
    spec = replace(spec, notes=tuple(notes))
    log = logger.warning if conflict else logger.info
    log("STEP içe aktarıldı: %s\n%s", path, spec.summary())
    return spec


def write_step(spec: GeometrySpec, path) -> None:
    """Bir parçayı STEP'e METRE olarak yazar (başlık da metre der).

    gmsh STEP yazarken sayıları olduğu gibi (bizde metre) yazar ama başlığa
    her zaman "milimetre" koyar [ölçüm] — dosyayı okuyan program parçayı
    1000 kat küçük görür. Bu işlev başlıktaki uzunluk birimini
    metreye düzeltip öyle yazar; düzeltemezse hata verir ve dosyayı hiç
    yazmaz (yanlış başlıklı dosya bırakmaz).
    """
    path = os.fspath(path)
    if os.path.splitext(path)[1].lower() not in (".step", ".stp"):
        raise GeometryError("Dosya uzantısı .step ya da .stp olmalı.")
    with tempfile.TemporaryDirectory() as tmp:
        raw = os.path.join(tmp, "ham.step")
        with gmsh_session():
            spec.builder()
            gmsh.model.occ.synchronize()
            gmsh.write(raw)
        with open(raw, "r", encoding="utf-8") as fh:
            text = fh.read()
        fixed, n = re.subn(r"SI_UNIT\(\s*\.MILLI\.\s*,\s*\.METRE\.\s*\)",
                           "SI_UNIT($,.METRE.)", text)
        if n != 1:
            raise GeometryError(
                "STEP başlığında düzeltilecek tek bir milimetre birimi "
                f"bekleniyordu, {n} bulundu; dosya yazılmadı ({path}).")
        checked = os.path.join(tmp, "metre.step")
        with open(checked, "w", encoding="utf-8") as fh:
            fh.write(fixed)
        if read_step_length_unit(checked) != "m":
            raise GeometryError(f"STEP başlığı metreye çevrilemedi; dosya yazılmadı ({path}).")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(fixed)


__all__ = [
    "GeometryError", "GeometrySpec", "RealizedGeometry", "DOMAIN_GROUP",
    "gmsh_session", "session_messages", "realize", "inspect_geometry",
    "plate_with_hole", "notched_plate", "l_bracket", "block_with_hole",
    "import_step", "read_step_length_unit", "write_step",
]
