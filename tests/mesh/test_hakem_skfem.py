"""
scikit-fem hakem köprüsünün testleri — referanslar ANALİTİK (CalculiX'e bakılmaz).

Sınananlar:
  - yama testi (T1): düzgün gerilme alanı, P1 ve P2, 2B ve 3B, ≤ 1e-10;
  - ikinci derece kesinlik: ν = 0'da düzgün hacim kuvveti altındaki çubuğun
    tam çözümü x'te ikinci derecedir; P2 onu düğümlerde tam vermelidir. Bu,
    orta düğüm çevirisi yanlışsa düşer;
  - sıfırdan farklı verilmiş yer değiştirme: enerji ve tepki kapalı formla;
  - denge (T8): Σ tepki + Σ yük ≈ 0 ve Σ yük = elle hesaplanan toplam;
  - düğüm sırası çevirisi: scikit-fem'in derece konumları = MeshModel düğümleri;
  - geçersiz kart → CardError.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("skfem")

from spine_mesh.model import CardError, MeshModel  # noqa: E402
from spine_mesh.referees import skfem as sk  # noqa: E402
from test_hakem_yardimci import (  # noqa: E402
    box, card_2d, card_3d, facet_measure, mesh_measure, rectangle,
)

#: Yama ve kesinlik testlerinin eşiği (MESH_PLANI.md §7.4 T1: ≤ 1e-10).
EXACT_TOL = 1e-10


def _rel(a, b):
    return np.linalg.norm(a - b) / np.linalg.norm(b)


def _uniform_2d(m, E, nu, sx, sy):
    x, y = m.points[:, 0], m.points[:, 1]
    return np.c_[(sx - nu * sy) / E * x, (sy - nu * sx) / E * y]


def _uniform_3d(m, E, nu, s):
    eps = (np.asarray(s) * (1 + nu) - nu * sum(s)) / E     # C⁻¹σ, normal bileşenler
    return m.points * eps[None, :]


@pytest.mark.parametrize("order", [1, 2])
def test_yama_2b(order):
    m = rectangle(h=0.02, order=order)
    E, nu, sx, sy = 70e9, 0.33, 40e6, -15e6
    card = card_2d({"sol": {"type": "symmetry", "normal": [1, 0, 0]},
                    "alt": {"type": "symmetry", "normal": [0, 1, 0]},
                    "sag": {"type": "traction", "t": [sx, 0, 0]},
                    "ust": {"type": "traction", "t": [0, sy, 0]}}, E=E, nu=nu)
    r = sk.solve(m, card)
    assert _rel(r.u, _uniform_2d(m, E, nu, sx, sy)) < EXACT_TOL
    area = mesh_measure(m)
    e_exact = 0.5 * area * card["thickness"] * (sx**2 + sy**2 - 2 * nu * sx * sy) / E
    assert abs(r.energy - e_exact) < EXACT_TOL * e_exact


@pytest.mark.parametrize("order", [1, 2])
def test_yama_3b(order):
    m = box(h=0.02, order=order)
    E, nu, s = 210e9, 0.3, (30e6, -10e6, 5e6)
    card = card_3d({"xmin": {"type": "symmetry", "normal": [1, 0, 0]},
                    "ymin": {"type": "symmetry", "normal": [0, 1, 0]},
                    "zmin": {"type": "symmetry", "normal": [0, 0, 1]},
                    "xmax": {"type": "traction", "t": [s[0], 0, 0]},
                    "ymax": {"type": "traction", "t": [0, s[1], 0]},
                    "zmax": {"type": "traction", "t": [0, 0, s[2]]}}, E=E, nu=nu)
    r = sk.solve(m, card)
    assert _rel(r.u, _uniform_3d(m, E, nu, s)) < EXACT_TOL


def test_ikinci_derece_kesinlik_2b():
    """ν = 0, sol kenar ankastre, hacim kuvveti b_x: u_x = (b/E)(Lx − x²/2), u_y = 0."""
    L, H = 0.1, 0.05
    m = rectangle(h=0.02, size=(L, H))
    E, b = 70e9, 3e7
    card = card_2d({"sol": {"type": "fixed"}, "sag": {"type": "free"},
                    "alt": {"type": "free"}, "ust": {"type": "free"}},
                   E=E, nu=0.0, body_force=[b, 0, 0])
    r = sk.solve(m, card)
    x = m.points[:, 0]
    exact = np.c_[b / E * (L * x - x**2 / 2), np.zeros_like(x)]
    assert _rel(r.u, exact) < EXACT_TOL
    # Tepki: mesnet cisme −b·A·t uygular.
    total = b * L * H * card["thickness"]
    assert abs(r.reaction["sol"][0] + total) < EXACT_TOL * total
    assert r.meta["equilibrium_residual"] < EXACT_TOL


def test_ikinci_derece_kesinlik_3b():
    L, W, H = 0.1, 0.04, 0.03
    m = box(h=0.02, size=(L, W, H))
    E, b = 210e9, 5e7
    bnd = {k: {"type": "free"} for k in ("xmax", "ymin", "ymax", "zmin", "zmax")}
    bnd["xmin"] = {"type": "fixed"}
    r = sk.solve(m, card_3d(bnd, E=E, nu=0.0, body_force=[b, 0, 0]))
    x = m.points[:, 0]
    exact = np.c_[b / E * (L * x - x**2 / 2), np.zeros_like(x), np.zeros_like(x)]
    assert _rel(r.u, exact) < EXACT_TOL
    assert abs(r.reaction["xmin"][0] + b * L * W * H) < EXACT_TOL * b * L * W * H


def test_verilen_yer_degistirme_enerji_ve_tepki():
    L, W, H = 0.1, 0.04, 0.03
    m = box(h=0.02, size=(L, W, H))
    E, nu, d = 210e9, 0.3, 2e-5
    bnd = {"xmin": {"type": "symmetry", "normal": [1, 0, 0]},
           "ymin": {"type": "symmetry", "normal": [0, 1, 0]},
           "zmin": {"type": "symmetry", "normal": [0, 0, 1]},
           "xmax": {"type": "displacement", "u": [d, None, None]},
           "ymax": {"type": "free"}, "zmax": {"type": "free"}}
    r = sk.solve(m, card_3d(bnd, E=E, nu=nu))
    eps = d / L
    exact = m.points * np.array([eps, -nu * eps, -nu * eps])
    assert _rel(r.u, exact) < EXACT_TOL
    V, F = L * W * H, E * eps * W * H
    assert abs(r.energy - 0.5 * E * eps**2 * V) < EXACT_TOL * 0.5 * E * eps**2 * V
    assert abs(r.reaction["xmax"][0] - F) < EXACT_TOL * F
    assert abs(r.reaction["xmin"][0] + F) < EXACT_TOL * F


def test_denge_ve_uygulanan_yuk_toplami():
    """Σ yük = t·uzunluk·kalınlık + b·alan·kalınlık (elle) ve Σ tepki = −Σ yük."""
    m = rectangle(h=0.02)
    th, t, b = 0.003, (2e6, -1e6, 0), (1e5, 4e5, 0)
    card = card_2d({"sol": {"type": "fixed"}, "sag": {"type": "traction", "t": list(t)},
                    "alt": {"type": "free"}, "ust": {"type": "free"}},
                   thickness=th, body_force=list(b))
    r = sk.solve(m, card)
    expected = (np.array(t[:2]) * facet_measure(m, "sag") * th
                + np.array(b[:2]) * mesh_measure(m) * th)
    assert np.allclose(r.meta["applied_load_total"], expected, rtol=1e-12, atol=0)
    assert np.allclose(r.reaction["sol"], -expected, rtol=1e-10, atol=0)
    assert r.meta["equilibrium_residual"] < 1e-12


@pytest.mark.parametrize("maker", [rectangle, box])
def test_dugum_sirasi_cevirisi(maker):
    """scikit-fem'in köşe ve kenar derecelerinin konumu, eşlenen MeshModel
    düğümünün konumuyla birebir aynı olmalı."""
    m = maker(h=0.02)
    mesh, vnodes, enodes = sk.to_skfem_mesh(m)
    dim = m.dim
    import skfem
    sb = skfem.Basis(mesh, skfem.ElementTriP2() if dim == 2 else skfem.ElementTetP2())
    loc = sb.doflocs          # izoparametrik eşlemeyle hesaplanır → yuvarlama payı
    tol = 1e-14 * np.ptp(m.points, axis=0).max()
    assert np.abs(loc[:, sb.nodal_dofs[0]].T - m.points[vnodes, :dim]).max() < tol
    edofs = (sb.facet_dofs if dim == 2 else sb.edge_dofs)[0]
    assert np.abs(loc[:, edofs].T - m.points[enodes, :dim]).max() < tol
    assert len(vnodes) + len(enodes) == len(m.points)


def test_egri_orta_dugum_izoparametrik():
    """Bir iç orta düğüm kaydırılınca scikit-fem onu geometriye almalı
    (köprü düz kenar varsaymıyor)."""
    m = rectangle(h=0.02)
    i = int(m.cells[0, 3])
    pts = m.points.copy()
    pts[i, :2] += 1e-4
    m2 = MeshModel(pts, m.cells, m.cell_type, m.boundary_sets, "egri", {})
    mesh, vnodes, enodes = sk.to_skfem_mesh(m2)
    k = int(np.flatnonzero(enodes == i)[0])
    import skfem
    sb = skfem.Basis(mesh, skfem.ElementTriP2())
    assert np.abs(sb.doflocs[:, sb.facet_dofs[0][k]] - pts[i, :2]).max() < 1e-15


def test_gecersiz_kart():
    m = rectangle(h=0.03)
    good = card_2d({"sol": {"type": "fixed"}, "sag": {"type": "free"},
                    "alt": {"type": "free"}, "ust": {"type": "free"}})
    bad = [dict(good, units="mm"),
           dict(good, boundary={k: v for k, v in good["boundary"].items() if k != "ust"}),
           dict(good, boundary=dict(good["boundary"], sag={"type": "traction", "t": [0, 0, 5.0]})),
           dict(good, model="solid3d"),
           dict(good, boundary={k: {"type": "free"} for k in good["boundary"]})]
    for card in bad:
        with pytest.raises(CardError):
            sk.solve(m, card)
