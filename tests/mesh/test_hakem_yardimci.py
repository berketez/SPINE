"""
Hakem testlerinin yardımcıları: gmsh'ten DOĞRUDAN MeshModel kurar.

Mesh hattı (spine_mesh.geometry/mesh/boundary) başka bir ajanın işi; hakem
testleri ona bağlı olmasın diye burada küçük, bağımsız bir kurucu var.
Bütün geometriler DÜZ KENARLIDIR: ikinci derece mesh'te orta düğüm tam
kenar ortasındadır, iki hakem aynı ayrık problemi çözer.

Bu dosya pytest tarafından da toplanır; sondaki testler yardımcının
kendisini sınar (düğüm sırası, alan/hacim, küme kapsaması).
"""

from __future__ import annotations

import hashlib

import numpy as np
import pytest

gmsh = pytest.importorskip("gmsh")
pytest.importorskip("skfem")          # hakem testleri yalnız ~/SPINE-calisma/env'de

from spine_mesh.model import CELL_TYPES, FACET_TYPES, MIDSIDE_EDGES, MeshModel  # noqa: E402

#: gmsh eleman türü numarası → meshio/VTK adı.
GMSH_TYPES = {1: "line", 8: "line3", 2: "triangle", 9: "triangle6",
              4: "tetra", 11: "tetra10"}
_N_CORNERS = {"line": 2, "line3": 2, "triangle": 3, "triangle6": 3, "tetra": 4, "tetra10": 4}
#: Sınır elemanı (line3) için orta düğüm tablosu: köşe0, köşe1, orta.
_FACET_MIDSIDE = {"line3": {2: (0, 1)}, "triangle6": MIDSIDE_EDGES["triangle6"]}


def mesh_id_of(points, cells, cell_type, boundary_sets) -> str:
    """Testlerin kendi basit kimliği (spine_mesh.identity'ye bağımlı olmamak için)."""
    h = hashlib.sha256()
    h.update(cell_type.encode())
    h.update(np.ascontiguousarray(points, dtype="<f8").tobytes())
    h.update(np.ascontiguousarray(cells, dtype="<i8").tobytes())
    for name in sorted(boundary_sets):
        h.update(name.encode())
        h.update(np.ascontiguousarray(boundary_sets[name], dtype="<i8").tobytes())
    return h.hexdigest()


def gmsh_to_vtk_order(pts: np.ndarray, conn: np.ndarray, vtk_type: str) -> np.ndarray:
    """gmsh'in ikinci derece düğüm sırasını VTK sırasına çevirir.

    Permütasyon geometriden çıkarılır: her VTK orta düğüm yuvası (a, b)
    için, köşe a ile b'nin ortasına düşen gmsh sütunu aranır (düz kenarlı
    mesh). İlk elemandan bulunur, BÜTÜN elemanlarda doğrulanır.
    """
    table = MIDSIDE_EDGES.get(vtk_type) or _FACET_MIDSIDE.get(vtk_type)
    if table is None:
        return conn
    nc = _N_CORNERS[vtk_type]
    perm = list(range(nc)) + [None] * len(table)
    x0 = pts[conn[0]]
    for loc, (a, b) in table.items():
        mid = 0.5 * (x0[a] + x0[b])
        d = np.linalg.norm(x0[nc:] - mid, axis=1)
        perm[loc] = nc + int(np.argmin(d))
    out = conn[:, perm]
    for loc, (a, b) in table.items():
        err = np.linalg.norm(pts[out[:, loc]] - 0.5 * (pts[out[:, a]] + pts[out[:, b]]), axis=1)
        assert err.max() < 1e-12 * np.ptp(pts, axis=0).max(), "orta düğüm kenar ortasında değil"
    return out


def model_from_gmsh(dim: int, meta=None) -> MeshModel:
    """Açık gmsh modelinden MeshModel: hacim/yüzey elemanları + fiziksel
    gruplardan sınır kümeleri (her grup bir küme)."""
    tags, coords, _ = gmsh.model.mesh.getNodes()
    pts = coords.reshape(-1, 3)
    index = np.full(int(tags.max()) + 1, -1, dtype=np.int64)
    index[tags.astype(np.int64)] = np.arange(len(tags))

    etypes, _, enodes = gmsh.model.mesh.getElements(dim)
    cell_type, cells = None, None
    for et, en in zip(etypes, enodes):
        name = GMSH_TYPES[int(et)]
        if CELL_TYPES.get(name, (None,))[0] == dim:
            cell_type = name
            cells = index[en.astype(np.int64)].reshape(-1, CELL_TYPES[name][1])
    assert cell_type is not None
    cells = gmsh_to_vtk_order(pts, cells, cell_type)

    # Yalnız elemana bağlı düğümleri tut, sıkıştır (yetim düğüm bırakma).
    used = np.unique(cells)
    remap = np.full(len(pts), -1, dtype=np.int64)
    remap[used] = np.arange(len(used))
    pts = pts[used].copy()
    cells = remap[cells]
    if dim == 2:
        pts[:, 2] = 0.0

    ftype = FACET_TYPES[cell_type]
    n_facet = {"line": 2, "line3": 3, "triangle": 3, "triangle6": 6}[ftype]
    boundary = {}
    for d, ptag in gmsh.model.getPhysicalGroups(dim - 1):
        name = gmsh.model.getPhysicalName(d, ptag)
        rows = []
        for ent in gmsh.model.getEntitiesForPhysicalGroup(d, ptag):
            ets, _, ens = gmsh.model.mesh.getElements(d, ent)
            for et, en in zip(ets, ens):
                assert GMSH_TYPES[int(et)] == ftype
                rows.append(index[en.astype(np.int64)].reshape(-1, n_facet))
        conn = remap[np.vstack(rows)]
        boundary[name] = gmsh_to_vtk_order(pts, conn, ftype)
    return MeshModel(points=pts, cells=cells, cell_type=cell_type,
                     boundary_sets=boundary,
                     mesh_id=mesh_id_of(pts, cells, cell_type, boundary),
                     meta=dict(meta or {}, gmsh_version=gmsh.__version__))


def _init():
    gmsh.initialize(readConfigFiles=False)
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.option.setNumber("General.NumThreads", 1)


# Panel boyutları (m): dış dikdörtgen ve dikdörtgen delik (merkezden kaçık).
PANEL = {"L": 0.10, "H": 0.06, "hole": (0.030, 0.020, 0.060, 0.035)}   # x0, y0, x1, y1


def plate_with_rect_hole(h: float = 0.01, order: int = 2) -> MeshModel:
    """Dikdörtgen delikli düz kenarlı panel (2B). Kümeler: sol, sag, alt,
    ust, delik. Alan = L·H − delik alanı."""
    L, H = PANEL["L"], PANEL["H"]
    x0, y0, x1, y1 = PANEL["hole"]
    _init()
    try:
        geo = gmsh.model.geo
        P = [geo.addPoint(*xy, 0.0) for xy in [(0, 0), (L, 0), (L, H), (0, H)]]
        Q = [geo.addPoint(*xy, 0.0) for xy in [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]]
        alt, sag, ust, sol = (geo.addLine(P[i], P[(i + 1) % 4]) for i in range(4))
        hole = [geo.addLine(Q[i], Q[(i + 1) % 4]) for i in range(4)]
        outer = geo.addCurveLoop([alt, sag, ust, sol])
        inner = geo.addCurveLoop(hole)
        surf = geo.addPlaneSurface([outer, inner])
        geo.synchronize()
        for name, lines in [("alt", [alt]), ("sag", [sag]), ("ust", [ust]),
                            ("sol", [sol]), ("delik", hole)]:
            gmsh.model.setPhysicalName(1, gmsh.model.addPhysicalGroup(1, lines), name)
        gmsh.model.setPhysicalName(2, gmsh.model.addPhysicalGroup(2, [surf]), "panel")
        gmsh.option.setNumber("Mesh.MeshSizeMax", h)
        gmsh.option.setNumber("Mesh.MeshSizeMin", h / 3)
        gmsh.option.setNumber("Mesh.Algorithm", 6)
        gmsh.model.mesh.generate(2)
        if order == 2:
            gmsh.model.mesh.setOrder(2)
        return model_from_gmsh(2, {"geometry": "plate_with_rect_hole", "h": h})
    finally:
        gmsh.finalize()


# Blok boyutları (m) ve z boyunca geçen dikdörtgen delik.
BLOCK = {"L": 0.10, "W": 0.04, "H": 0.03, "hole": (0.04, 0.012, 0.07, 0.028)}  # x0, y0, x1, y1


def block_with_rect_hole(h: float = 0.012, order: int = 2) -> MeshModel:
    """z boyunca dikdörtgen delikli düz kenarlı blok (3B). Kümeler:
    sol (x=0), sag (x=L), ust (z=H), diger (kalan bütün yüzler)."""
    L, W, H = BLOCK["L"], BLOCK["W"], BLOCK["H"]
    x0, y0, x1, y1 = BLOCK["hole"]
    _init()
    try:
        occ = gmsh.model.occ
        box = occ.addBox(0, 0, 0, L, W, H)
        cut = occ.addBox(x0, y0, -H, x1 - x0, y1 - y0, 3 * H)
        occ.cut([(3, box)], [(3, cut)])
        occ.synchronize()
        vols = gmsh.model.getEntities(3)
        groups = {"sol": [], "sag": [], "ust": [], "diger": []}
        eps = 1e-6
        for _, s in gmsh.model.getEntities(2):
            xa, ya, za, xb, yb, zb = gmsh.model.getBoundingBox(2, s)
            if xb - xa < eps and abs(xa) < eps:
                groups["sol"].append(s)
            elif xb - xa < eps and abs(xa - L) < eps:
                groups["sag"].append(s)
            elif zb - za < eps and abs(za - H) < eps:
                groups["ust"].append(s)
            else:
                groups["diger"].append(s)
        for name, surfs in groups.items():
            gmsh.model.setPhysicalName(2, gmsh.model.addPhysicalGroup(2, surfs), name)
        gmsh.model.setPhysicalName(3, gmsh.model.addPhysicalGroup(3, [v for _, v in vols]), "blok")
        gmsh.option.setNumber("Mesh.MeshSizeMax", h)
        gmsh.option.setNumber("Mesh.MeshSizeMin", h / 3)
        gmsh.model.mesh.generate(3)
        if order == 2:
            gmsh.model.mesh.setOrder(2)
        return model_from_gmsh(3, {"geometry": "block_with_rect_hole", "h": h})
    finally:
        gmsh.finalize()


def box(h: float = 0.02, order: int = 2, size=(0.1, 0.04, 0.03)) -> MeshModel:
    """Delik­siz dikdörtgen blok; altı yüz ayrı küme: xmin, xmax, ymin, ymax, zmin, zmax."""
    L, W, H = size
    _init()
    try:
        occ = gmsh.model.occ
        occ.addBox(0, 0, 0, L, W, H)
        occ.synchronize()
        eps = 1e-6
        for _, s in gmsh.model.getEntities(2):
            bb = np.array(gmsh.model.getBoundingBox(2, s))
            ax = int(np.argmin(bb[3:] - bb[:3]))
            side = "min" if abs(bb[ax]) < eps else "max"
            name = "xyz"[ax] + side
            gmsh.model.setPhysicalName(2, gmsh.model.addPhysicalGroup(2, [s]), name)
        gmsh.model.addPhysicalGroup(3, [v for _, v in gmsh.model.getEntities(3)])
        gmsh.option.setNumber("Mesh.MeshSizeMax", h)
        gmsh.option.setNumber("Mesh.MeshSizeMin", h / 3)
        gmsh.model.mesh.generate(3)
        if order == 2:
            gmsh.model.mesh.setOrder(2)
        return model_from_gmsh(3, {"geometry": "box", "h": h})
    finally:
        gmsh.finalize()


def rectangle(h: float = 0.02, order: int = 2, size=(0.1, 0.05)) -> MeshModel:
    """Dikdörtgen panel (2B); kümeler: alt, sag, ust, sol."""
    L, H = size
    _init()
    try:
        geo = gmsh.model.geo
        P = [geo.addPoint(*xy, 0.0) for xy in [(0, 0), (L, 0), (L, H), (0, H)]]
        lines = [geo.addLine(P[i], P[(i + 1) % 4]) for i in range(4)]
        geo.addPlaneSurface([geo.addCurveLoop(lines)])
        geo.synchronize()
        for name, ln in zip(("alt", "sag", "ust", "sol"), lines):
            gmsh.model.setPhysicalName(1, gmsh.model.addPhysicalGroup(1, [ln]), name)
        gmsh.model.addPhysicalGroup(2, [1])
        gmsh.option.setNumber("Mesh.MeshSizeMax", h)
        gmsh.option.setNumber("Mesh.MeshSizeMin", h / 3)
        gmsh.model.mesh.generate(2)
        if order == 2:
            gmsh.model.mesh.setOrder(2)
        return model_from_gmsh(2, {"geometry": "rectangle", "h": h})
    finally:
        gmsh.finalize()


def card_2d(boundary, thickness=0.002, E=70e9, nu=0.33, body_force=None) -> dict:
    c = {"units": "SI", "analysis": "linear_static", "model": "plane_stress",
         "thickness": thickness, "material": {"E": E, "nu": nu}, "boundary": boundary}
    if body_force is not None:
        c["body_force"] = body_force
    return c


def card_3d(boundary, E=210e9, nu=0.3, body_force=None) -> dict:
    c = {"units": "SI", "analysis": "linear_static", "model": "solid3d",
         "material": {"E": E, "nu": nu}, "boundary": boundary}
    if body_force is not None:
        c["body_force"] = body_force
    return c


def mesh_measure(model: MeshModel) -> float:
    """Düz kenarlı mesh'in köşelerden alanı/hacmi."""
    x = model.points[model.cells[:, :_N_CORNERS[model.cell_type]]]
    if model.dim == 2:
        a, b = x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]
        return float(np.abs(0.5 * (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])).sum())
    a, b, c = x[:, 1] - x[:, 0], x[:, 2] - x[:, 0], x[:, 3] - x[:, 0]
    return float(np.abs(np.einsum("ij,ij->i", np.cross(a, b), c)).sum() / 6.0)


def facet_measure(model: MeshModel, name: str) -> float:
    """Sınır kümesinin toplam uzunluğu (2B) / alanı (3B), düz kenarlı."""
    conn = model.boundary_sets[name]
    x = model.points
    if model.dim == 2:
        return float(np.linalg.norm(x[conn[:, 1]] - x[conn[:, 0]], axis=1).sum())
    n = np.cross(x[conn[:, 1]] - x[conn[:, 0]], x[conn[:, 2]] - x[conn[:, 0]])
    return float(0.5 * np.linalg.norm(n, axis=1).sum())


# ---------------------------------------------------------------------------
# Yardımcının kendi testleri
# ---------------------------------------------------------------------------

def test_panel_alani_ve_orta_dugum():
    m = plate_with_rect_hole(h=0.01)
    x0, y0, x1, y1 = PANEL["hole"]
    area = PANEL["L"] * PANEL["H"] - (x1 - x0) * (y1 - y0)
    assert m.cell_type == "triangle6"
    assert abs(mesh_measure(m) - area) <= 1e-12 * area
    for loc, (a, b) in MIDSIDE_EDGES["triangle6"].items():
        mid = 0.5 * (m.points[m.cells[:, a]] + m.points[m.cells[:, b]])
        assert np.abs(m.points[m.cells[:, loc]] - mid).max() < 1e-12 * np.ptp(m.points, axis=0).max()
    assert set(m.boundary_sets) == {"sol", "sag", "alt", "ust", "delik"}
    assert abs(facet_measure(m, "sag") - PANEL["H"]) < 1e-14


def test_blok_hacmi_ve_tet10_sirasi():
    m = block_with_rect_hole(h=0.015)
    x0, y0, x1, y1 = BLOCK["hole"]
    vol = BLOCK["L"] * BLOCK["W"] * BLOCK["H"] - (x1 - x0) * (y1 - y0) * BLOCK["H"]
    assert m.cell_type == "tetra10"
    assert abs(mesh_measure(m) - vol) <= 1e-12 * vol
    for loc, (a, b) in MIDSIDE_EDGES["tetra10"].items():
        mid = 0.5 * (m.points[m.cells[:, a]] + m.points[m.cells[:, b]])
        assert np.abs(m.points[m.cells[:, loc]] - mid).max() < 1e-12 * np.ptp(m.points, axis=0).max()
    # Her sınır yüzü tam olarak bir kümede.
    keys = [tuple(sorted(r[:3])) for c in m.boundary_sets.values() for r in c.tolist()]
    assert len(keys) == len(set(keys))
    assert abs(facet_measure(m, "sag") - BLOCK["W"] * BLOCK["H"]) < 1e-15
