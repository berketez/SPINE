"""
CalculiX hakem köprüsünün testleri — referanslar ANALİTİK ya da ccx'in kendi
çıktısı (scikit-fem'e bakılmaz; o karşılaştırma test_hakem_uyum.py'de).

CalculiX sonuçları .dat'tan 7 anlamlı basamakla okunur; değer başına bağıl
yuvarlama ≤ 5·10⁻⁷, dolayısıyla bağıl L2 hatası da ≤ 5·10⁻⁷ olmalıdır.
"Makine hassasiyetine yakın" CalculiX için bu yuvarlama sınırıdır.
"""

from __future__ import annotations

import re

import numpy as np
import pytest

pytest.importorskip("skfem")

from spine_mesh.model import CardError, MIDSIDE_EDGES, MeshModel  # noqa: E402
from spine_mesh.referees import calculix as cc  # noqa: E402
from test_hakem_yardimci import (  # noqa: E402
    box, card_2d, card_3d, facet_measure, mesh_measure, mesh_id_of, rectangle,
)

try:
    cc.find_ccx()
except cc.CalculixError:                       # pragma: no cover
    pytest.skip("ccx bulunamadı", allow_module_level=True)

#: .dat yuvarlamasının bağıl üst sınırı: 0,5·10^(1−7).
DAT_TOL = 0.5 * 10.0 ** (1 - cc.DAT_SIGNIFICANT_DIGITS)


def _rel(a, b):
    return np.linalg.norm(a - b) / np.linalg.norm(b)


# ---------------------------------------------------------------------------
# Tek eleman (elle kurulmuş, simetrisiz) — düğüm sırası ve hacim
# ---------------------------------------------------------------------------

def _single(cell_type):
    """Simetrisiz, düz kenarlı tek eleman; her yüzü/kenarı ayrı küme."""
    if cell_type == "tetra10":
        c = np.array([[0, 0, 0], [0.03, 0.002, 0.001], [0.004, 0.025, 0.003],
                      [0.002, 0.005, 0.02]], float)
        faces = [(0, 1, 2), (0, 3, 1), (1, 3, 2), (2, 3, 0)]
    else:
        c = np.array([[0, 0, 0], [0.03, 0.004, 0], [0.007, 0.025, 0]], float)
        faces = [(0, 1), (1, 2), (2, 0)]
    table = MIDSIDE_EDGES[cell_type]
    mids = np.array([(c[a] + c[b]) / 2 for _, (a, b) in sorted(table.items())])
    pts = np.vstack([c, mids])
    cells = np.arange(len(pts))[None, :]
    pair_to_loc = {frozenset(p): loc for loc, p in table.items()}
    bnd = {}
    for k, f in enumerate(faces):
        if len(f) == 2:
            row = [f[0], f[1], pair_to_loc[frozenset(f)]]
        else:
            row = list(f) + [pair_to_loc[frozenset((f[i], f[(i + 1) % 3]))] for i in range(3)]
        bnd[f"f{k}"] = np.array([row])
    return MeshModel(pts, cells, cell_type, bnd, mesh_id_of(pts, cells, cell_type, bnd))


def _single_card(m):
    bnd = {n: {"type": "free"} for n in m.boundary_sets}
    bnd["f0"] = {"type": "fixed"}
    return card_2d(bnd) if m.dim == 2 else card_3d(bnd)


@pytest.mark.parametrize("cell_type", ["triangle6", "tetra10"])
def test_vtk_ccx_tablosu_orta_dugum(cell_type):
    """Hesaplanan permütasyonla CalculiX yuvası (a, b)'deki orta düğüm, tam
    olarak CalculiX köşeleri a ile b'nin ortasında (çevrilmiş elemanda da)."""
    m = _single(cell_type)
    nc = 3 if cell_type == "triangle6" else 4
    swap = [0, 2, 1] + ([3] if nc == 4 else [])
    for corner_perm in (None, swap):
        perm = cc.vtk_to_ccx_permutation(cell_type, corner_perm)
        conn = m.cells[:, perm]
        for loc, (a, b) in cc.CCX_MIDSIDE_EDGES[cell_type].items():
            mid = 0.5 * (m.points[conn[0, a]] + m.points[conn[0, b]])
            assert np.array_equal(m.points[conn[0, loc]], mid)
    # Bu iki türde VTK ve CalculiX sırası aynı çıkıyor (tablolardan hesaplandı).
    assert list(cc.vtk_to_ccx_permutation(cell_type)) == list(range(len(m.cells[0])))


@pytest.mark.parametrize("cell_type", ["triangle6", "tetra10"])
def test_ccx_eleman_hacmi(cell_type):
    """CalculiX'in KENDİ hesapladığı eleman hacmi (EVOL) gerçek hacme eşit:
    orta düğümler yanlış yuvaya gitseydi eleman eğrilir, hacim değişirdi."""
    m = _single(cell_type)
    r = cc.solve(m, _single_card(m))
    true = mesh_measure(m) * (_single_card(m).get("thickness", 1.0) if m.dim == 2 else 1.0)
    assert abs(r.meta["element_volume_sum"] - true) <= DAT_TOL * true


def test_yanlis_tablo_yakalanir(monkeypatch):
    """Kör nokta denetimi (T7): CalculiX tablosunda iki orta düğüm yer
    değiştirirse hacim testi düşmeli (ya da ccx hata vermeli)."""
    m = _single("tetra10")
    bad = dict(cc.CCX_MIDSIDE_EDGES["tetra10"])
    bad[6], bad[7] = bad[7], bad[6]
    monkeypatch.setitem(cc.CCX_MIDSIDE_EDGES, "tetra10", bad)
    try:
        r = cc.solve(m, _single_card(m))
    except cc.CalculixError:
        return
    assert abs(r.meta["element_volume_sum"] - mesh_measure(m)) > 1e-3 * mesh_measure(m)


def test_ters_yonlu_eleman_duzeltilir():
    """Yarısı ters numaralanmış mesh aynı sonucu vermeli."""
    m = rectangle(h=0.02)
    cells = m.cells.copy()
    cells[::2] = cells[::2][:, [0, 2, 1, 5, 4, 3]]        # VTK triangle6'da köşe 1↔2
    m2 = MeshModel(m.points, cells, m.cell_type, m.boundary_sets, m.mesh_id)
    card = card_2d({"sol": {"type": "fixed"}, "sag": {"type": "traction", "t": [3e7, 0, 0]},
                    "alt": {"type": "free"}, "ust": {"type": "traction", "t": [0, -1e6, 0]}})
    r1, r2 = cc.solve(m, card), cc.solve(m2, card)
    assert r2.meta["n_flipped_elements"] == len(cells[::2])
    assert np.array_equal(r1.u, r2.u)


# ---------------------------------------------------------------------------
# Çıktı hassasiyeti ve girdi biçimi
# ---------------------------------------------------------------------------

def test_dat_ucbasamakli_us_okunur(tmp_path):
    p = tmp_path / "x.dat"
    p.write_text(" displacements (vx,vy,vz) for set NALL and time  0.1000000E+01\n\n"
                 "         1  1.000000-100 -2.500000E-05  0.000000E+00\n")
    d = cc.parse_dat(p)["displacements"]
    assert d[0, 1] == 1e-100 and d[0, 2] == -2.5e-5


def test_sayi_bicimi_alan_genisligi():
    """Girdiye yazılan her sayı ≤ 20 karakter; |üs| < 100 iken ≥ 14 anlamlı
    basamak (bağıl ≤ 5e-14), aksi hâlde ≥ 13 (≤ 5e-13)."""
    rng = np.random.default_rng(0)
    vals = np.concatenate([rng.normal(size=200) * 10.0 ** rng.integers(-150, 150, 200),
                           [0.0, 1e-5, -2.0e-1, 1.0 / 3.0, -1e-300, 6.02214076e23]])
    for v in vals:
        s = cc._num(v)
        assert len(s) <= cc.CCX_FIELD_WIDTH, s
        tol = 5e-14 if (v == 0 or 1e-99 <= abs(v) < 1e99) else 5e-13
        assert abs(float(s) - v) <= tol * abs(v), s


@pytest.mark.parametrize("thickness", [1e-5, 0.002, 0.5])
def test_yama_2b(thickness):
    """Düzgün iki eksenli gerilme, CPE yolu, çok ince ile kalın arası."""
    m = rectangle(h=0.02)
    E, nu, sx, sy = 70e9, 0.33, 40e6, -15e6
    card = card_2d({"sol": {"type": "symmetry", "normal": [1, 0, 0]},
                    "alt": {"type": "symmetry", "normal": [0, 1, 0]},
                    "sag": {"type": "traction", "t": [sx, 0, 0]},
                    "ust": {"type": "traction", "t": [0, sy, 0]}},
                   thickness=thickness, E=E, nu=nu)
    r = cc.solve(m, card)
    x, y = m.points[:, 0], m.points[:, 1]
    exact = np.c_[(sx - nu * sy) / E * x, (sy - nu * sx) / E * y]
    assert _rel(r.u, exact) <= DAT_TOL
    e_exact = 0.5 * mesh_measure(m) * thickness * (sx**2 + sy**2 - 2 * nu * sx * sy) / E
    assert abs(r.energy - e_exact) <= 2 * DAT_TOL * e_exact
    assert r.meta["n_equations"] == 2 * len(m.points) - len(m.set_nodes("sol")) - len(m.set_nodes("alt"))


def test_yama_3b_ve_yuz_numaralari(tmp_path):
    """Düzgün üç eksenli gerilme; basınç dört yerel yüz numarasının hepsine
    (P1…P4) düşmeli — yüz tablosu ve basınç işareti böylece analitik çözümle
    sınanır."""
    m = box(h=0.02)
    E, nu, s = 210e9, 0.3, (30e6, -10e6, 5e6)
    card = card_3d({"xmin": {"type": "symmetry", "normal": [1, 0, 0]},
                    "ymin": {"type": "symmetry", "normal": [0, 1, 0]},
                    "zmin": {"type": "symmetry", "normal": [0, 0, 1]},
                    "xmax": {"type": "traction", "t": [s[0], 0, 0]},
                    "ymax": {"type": "traction", "t": [0, s[1], 0]},
                    "zmax": {"type": "traction", "t": [0, 0, s[2]]}}, E=E, nu=nu)
    r = cc.solve(m, card, workdir=str(tmp_path))
    labels = set(re.findall(r"^\d+, (P\d), ", (tmp_path / "job.inp").read_text(), re.M))
    assert labels == {"P1", "P2", "P3", "P4"}
    eps = (np.asarray(s) * (1 + nu) - nu * sum(s)) / E
    assert _rel(r.u, m.points * eps) <= DAT_TOL
    assert r.solver == "calculix-2.23" and r.meta["ccx_version"] == "2.23"
    assert r.wall_time_s is not None and r.wall_time_s > 0


def test_ikinci_derece_kesinlik_3b():
    """ν = 0, hacim kuvveti b_x, xmin ankastre: u_x = (b/E)(Lx − x²/2)."""
    L, W, H = 0.1, 0.04, 0.03
    m = box(h=0.02, size=(L, W, H))
    E, b = 210e9, 5e7
    bnd = {k: {"type": "free"} for k in ("xmax", "ymin", "ymax", "zmin", "zmax")}
    bnd["xmin"] = {"type": "fixed"}
    r = cc.solve(m, card_3d(bnd, E=E, nu=0.0, body_force=[b, 0, 0]))
    x = m.points[:, 0]
    exact = np.c_[b / E * (L * x - x**2 / 2), np.zeros((len(x), 2))]
    assert _rel(r.u, exact) <= DAT_TOL
    # Tepki düzeltmesi burada sıfırdan farklı (hacim kuvveti mesnet düğümlerine de düşer).
    assert abs(r.meta["reaction_load_correction"]["xmin"][0]) > 0
    total = b * L * W * H
    assert abs(r.reaction["xmin"][0] + total) <= 2 * DAT_TOL * total


def test_ikinci_derece_kesinlik_2b():
    L, H = 0.1, 0.05
    m = rectangle(h=0.02, size=(L, H))
    E, b = 70e9, 3e7
    card = card_2d({"sol": {"type": "fixed"}, "sag": {"type": "free"},
                    "alt": {"type": "free"}, "ust": {"type": "free"}},
                   E=E, nu=0.0, body_force=[b, 0, 0])
    r = cc.solve(m, card)
    x = m.points[:, 0]
    exact = np.c_[b / E * (L * x - x**2 / 2), np.zeros_like(x)]
    assert _rel(r.u, exact) <= DAT_TOL


def test_verilen_yer_degistirme_enerji_ve_tepki():
    L, W, H = 0.1, 0.04, 0.03
    m = box(h=0.02, size=(L, W, H))
    E, nu, d = 210e9, 0.3, 2e-5
    bnd = {"xmin": {"type": "symmetry", "normal": [1, 0, 0]},
           "ymin": {"type": "symmetry", "normal": [0, 1, 0]},
           "zmin": {"type": "symmetry", "normal": [0, 0, 1]},
           "xmax": {"type": "displacement", "u": [d, None, None]},
           "ymax": {"type": "free"}, "zmax": {"type": "free"}}
    r = cc.solve(m, card_3d(bnd, E=E, nu=nu))
    eps = d / L
    assert _rel(r.u, m.points * np.array([eps, -nu * eps, -nu * eps])) <= DAT_TOL
    e_exact, F = 0.5 * E * eps**2 * L * W * H, E * eps * W * H
    assert abs(r.energy - e_exact) <= 2 * DAT_TOL * e_exact
    assert abs(r.meta["energy_u_rf"] - e_exact) <= 2 * DAT_TOL * e_exact
    assert abs(r.reaction["xmax"][0] - F) <= 2 * DAT_TOL * F
    assert abs(r.reaction["xmin"][0] + F) <= 2 * DAT_TOL * F


def test_denge_ve_uygulanan_yuk_toplami():
    """Σ tepki = −(t·uzunluk·kalınlık + b·alan·kalınlık), elle hesaplanan toplam.
    Yüklü kenar mesnetle köşe paylaşır → tepki düzeltmesi devrede."""
    m = rectangle(h=0.02)
    th, t, b = 0.003, (-2e6, 0, 0), (1e5, 4e5, 0)
    card = card_2d({"sol": {"type": "fixed"}, "sag": {"type": "traction", "t": list(t)},
                    "alt": {"type": "free"}, "ust": {"type": "free"}},
                   thickness=th, body_force=list(b))
    r = cc.solve(m, card)
    expected = (np.array(t[:2]) * facet_measure(m, "sag") * th
                + np.array(b[:2]) * mesh_measure(m) * th)
    assert np.allclose(r.meta["applied_load_total"], expected, rtol=1e-12, atol=0)
    assert np.linalg.norm(r.reaction["sol"] + expected) <= 2 * DAT_TOL * np.linalg.norm(expected)
    assert r.meta["equilibrium_residual"] <= 2 * DAT_TOL


def test_kopru_yuk_integrali_kapali_form():
    """Köprünün kendi tutarlı düğüm yükü, ders kitabı kapalı formlarıyla:
    line3 [1/6, 1/6, 2/3]·L; triangle6 yüz [0,0,0,1/3,1/3,1/3]·A;
    tetra10 hacim köşe −V/20, orta +V/5."""
    m3 = _single("tetra10")
    V = mesh_measure(m3)
    f = cc.consistent_nodal_load(m3.points, m3.cells, "tetra10", np.array([1.0, 0, 0]))
    assert np.allclose(f[:4, 0], -V / 20, rtol=1e-13) and np.allclose(f[4:, 0], V / 5, rtol=1e-13)
    row = m3.boundary_sets["f0"]
    A = 0.5 * np.linalg.norm(np.cross(*(m3.points[row[0, 1:3]] - m3.points[row[0, 0]])))
    f = cc.consistent_nodal_load(m3.points, row, "triangle6", np.array([0, 0, 1.0]))
    assert np.allclose(f[row[0, :3], 2], 0, atol=1e-18) and np.allclose(f[row[0, 3:], 2], A / 3, rtol=1e-13)
    m2 = _single("triangle6")
    row = m2.boundary_sets["f0"]
    Lg = np.linalg.norm(m2.points[row[0, 1]] - m2.points[row[0, 0]])
    f = cc.consistent_nodal_load(m2.points, row, "line3", np.array([1.0, 0]))
    assert np.allclose(f[row[0], 0], [Lg / 6, Lg / 6, 2 * Lg / 3], rtol=1e-13)


def test_teget_yuzey_kuvveti():
    """CalculiX teğetsel yüzey kuvveti kabul etmez: varsayılan kip hata verir;
    'nodal' kipi çözer ama bağımlılığı meta'ya yazar."""
    m = rectangle(h=0.02)
    card = card_2d({"sol": {"type": "fixed"}, "sag": {"type": "traction", "t": [0, 1e6, 0]},
                    "alt": {"type": "free"}, "ust": {"type": "free"}})
    with pytest.raises(cc.UnsupportedLoadError):
        cc.solve(m, card)
    r = cc.solve(m, card, traction_mode="nodal")
    assert r.meta["independence"].startswith("BAĞIMLI")
    assert r.meta["equilibrium_residual"] <= 2 * DAT_TOL


def test_cps_secenegi_ve_yetim_dugum():
    """CPS (CalculiX'in kendi düzlem gerilmesi) düzgün gerilmede de doğru;
    elemana bağlı olmayan düğüm 0 yazılır ve sayılır."""
    m = rectangle(h=0.02)
    pts = np.vstack([m.points, [[0.5, 0.5, 0.0]]])
    m2 = MeshModel(pts, m.cells, m.cell_type, m.boundary_sets, "yetim")
    E, nu, sx = 70e9, 0.33, 40e6
    card = card_2d({"sol": {"type": "symmetry", "normal": [1, 0, 0]},
                    "alt": {"type": "symmetry", "normal": [0, 1, 0]},
                    "sag": {"type": "traction", "t": [sx, 0, 0]},
                    "ust": {"type": "free"}}, E=E, nu=nu)
    r = cc.solve(m2, card, plane_stress_element="CPS")
    assert r.meta["element"] == "CPS6" and r.meta["orphan_nodes"] == 1
    assert np.all(r.u[-1] == 0)
    exact = np.c_[sx / E * pts[:, 0], -nu * sx / E * pts[:, 1]]
    exact[-1] = 0
    assert _rel(r.u, exact) <= DAT_TOL


def test_gecersiz_kart():
    m = rectangle(h=0.03)
    good = card_2d({"sol": {"type": "fixed"}, "sag": {"type": "free"},
                    "alt": {"type": "free"}, "ust": {"type": "free"}})
    bad = [dict(good, units=None),
           dict(good, boundary=dict(good["boundary"], fazla={"type": "free"})),
           dict(good, boundary=dict(good["boundary"], alt={"type": "symmetry", "normal": [0, 0, 1]})),
           dict(good, boundary=dict(good["boundary"],
                                    alt={"type": "displacement", "u": [1e-3, None, None]},
                                    sag={"type": "displacement", "u": [2e-3, None, None]})),
           dict(good, material={"E": 70e9, "nu": 0.5})]
    for card in bad:
        with pytest.raises(CardError):
            cc.solve(m, card)
