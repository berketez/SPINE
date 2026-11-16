"""
Mesh hattı testlerinin ortak yardımcıları (test içermez).

- Elle kurulmuş küçük mesh'ler: referansları kâğıt üstünde belli olan,
  gmsh'e dayanmayan örnekler.
- Ölçülerin ANALİTİK değerleri (CAD çekirdeğinden okunmaz).
- Aynı mesh'i her testte yeniden üretmemek için önbellekli üreticiler.
"""

import functools
import math

import numpy as np
import pytest

pytest.importorskip("gmsh")

from spine_mesh import geometry, mesh                      # noqa: E402
from spine_mesh.model import MIDSIDE_EDGES                 # noqa: E402

# ---------------------------------------------------------------------------
# Test parçalarının ölçüleri [m] ve analitik alan / hacimleri
# ---------------------------------------------------------------------------

PLATE = dict(width=0.2, height=0.1, hole_radius=0.02)
PLATE_AREA = 0.2 * 0.1 - math.pi * 0.02 ** 2

NOTCH = dict(width=0.2, height=0.1, notch_depth=0.03, notch_radius=0.01)
#: Çentik alanı: 2r·(d − r) dikdörtgen + yarım daire.
NOTCH_AREA = 0.2 * 0.1 - (2 * 0.01 * (0.03 - 0.01) + 0.5 * math.pi * 0.01 ** 2)

LEG = dict(leg_x=0.1, leg_y=0.08, thickness=0.02)
#: Yuvarlatmasız L: yatay kol + düşey kolun üstte kalan kısmı.
L_AREA = 0.1 * 0.02 + (0.08 - 0.02) * 0.02
#: Bir dik köşeyi r yarıçapla yuvarlatınca köşe karesi ile çeyrek daire
#: arasında kalan alan, r = 1 için.
CORNER_FACTOR = 1.0 - math.pi / 4.0

BLOCK = dict(length=0.1, width=0.06, height=0.02, hole_radius=0.01)
BLOCK_VOLUME = 0.1 * 0.06 * 0.02 - math.pi * 0.01 ** 2 * 0.02


@functools.lru_cache(maxsize=None)
def plate(size=0.01, order=2, curved=True):
    return mesh.build_mesh(geometry.plate_with_hole(**PLATE), size=size,
                           order=order, curved=curved)


@functools.lru_cache(maxsize=None)
def notch(size=0.01, order=2):
    return mesh.build_mesh(geometry.notched_plate(**NOTCH), size=size, order=order)


@functools.lru_cache(maxsize=None)
def bracket(fillet_radius=0.0, outer_radius=0.0, size=0.008, order=2):
    spec = geometry.l_bracket(**LEG, fillet_radius=fillet_radius,
                              outer_radius=outer_radius)
    return mesh.build_mesh(spec, size=size, order=order)


@functools.lru_cache(maxsize=None)
def block(size=0.012, order=2, curved=True):
    return mesh.build_mesh(geometry.block_with_hole(**BLOCK), size=size,
                           order=order, curved=curved)


# ---------------------------------------------------------------------------
# Elle kurulmuş mesh'ler
# ---------------------------------------------------------------------------

def unit_square():
    """Birim kare, köşegenle iki üçgene bölünmüş. Alan 1, 4 sınır kenarı."""
    points = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=float)
    cells = np.array([[0, 1, 2], [0, 2, 3]])
    sets = {"alt": np.array([[0, 1]]), "sag": np.array([[1, 2]]),
            "ust": np.array([[2, 3]]), "sol": np.array([[3, 0]])}
    return points, cells, sets


def square_frame():
    """Kare çerçeve: [0,3]² karesinden ortadaki [1,2]² kare çıkarılmış.

    8 üçgen, 8 düğüm; alan 9 − 1 = 8; iki sınır döngüsü (dış 4 kenar, iç 4
    kenar). Dış döngünün işaretli alanı +9, iç döngününki −1 olmalı.
    """
    points = np.array([[0, 0, 0], [3, 0, 0], [3, 3, 0], [0, 3, 0],
                       [1, 1, 0], [2, 1, 0], [2, 2, 0], [1, 2, 0]], dtype=float)
    cells = np.array([[0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5],
                      [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]])
    sets = {"dis": np.array([[0, 1], [1, 2], [2, 3], [3, 0]]),
            "delik": np.array([[4, 5], [5, 6], [6, 7], [7, 4]])}
    return points, cells, sets


def unit_tetra():
    """Birim dik dörtyüzlü: hacim 1/6, dört sınır yüzü."""
    points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=float)
    cells = np.array([[0, 1, 2, 3]])
    sets = {"taban": np.array([[0, 2, 1]]),
            "yanlar": np.array([[0, 1, 3], [1, 2, 3], [0, 3, 2]])}
    return points, cells, sets


def to_second_order(points, cells, cell_type):
    """Birinci derece mesh'i, kenar ortalarına düğüm ekleyerek ikinci dereceye çevirir.

    Orta düğümler `MIDSIDE_EDGES` tablosunun söylediği köşe çiftinin tam
    ortasına konur (düz kenarlı eleman).
    """
    table = MIDSIDE_EDGES[cell_type]
    pts = [tuple(p) for p in points]
    index = {}
    new_cells = []
    for cell in cells.tolist():
        row = list(cell)
        for mid in sorted(table):
            a, b = cell[table[mid][0]], cell[table[mid][1]]
            key = (min(a, b), max(a, b))
            if key not in index:
                index[key] = len(pts)
                pts.append(tuple(0.5 * (points[a] + points[b])))
            row.append(index[key])
        new_cells.append(row)
    return np.array(pts, dtype=float), np.array(new_cells), index


def midside_deviation(points, cells, cell_type):
    """Orta düğümlerin, tablodaki köşe çiftinin ortasından en büyük sapması [m]."""
    worst = 0.0
    for mid, (a, b) in MIDSIDE_EDGES[cell_type].items():
        gap = points[cells[:, mid]] - 0.5 * (points[cells[:, a]] + points[cells[:, b]])
        worst = max(worst, float(np.abs(gap).max()))
    return worst


def slope(sizes, errors):
    """log(hata) – log(boyut) doğrusunun eğimi (en küçük kareler)."""
    return float(np.polyfit(np.log(sizes), np.log(errors), 1)[0])
