"""
M0 çıkış ölçütü 3 (MESH_PLANI.md §8.1): İKİ HAKEM BİRBİRİNİ TUTAR.

    "aynı düz kenarlı ikinci derece mesh'te CalculiX ile scikit-fem'in yer
     değiştirmeleri ≤ 2·10⁻⁶ (bir düzlem, bir 3B vaka). SPINE bu testte yoktur."

Eşik ÖN KAYITLIDIR (U_TOL); gevşetilmez. Enerji farkı ve tepki farkı
raporlanır (pytest -s ile tablo basılır). Ek olarak:
  - "yuvarlama özdeşliği": scikit-fem sonucu 7 anlamlı basamağa
    yuvarlanınca CalculiX'in .dat değerleriyle birebir aynı mı? Aynı ayrık
    problemi çözen iki kodda farkın tamamı .dat yuvarlamasıdır;
  - kör nokta denetimi (T7): E %5 bozulunca / bir yükün işareti
    çevrilince karşılaştırma kırmızıya düşmeli;
  - CalculiX'in kendi düzlem gerilme elemanı (CPS) ile ölçülen kalınlık
    bağımlılığı (ana oturumun / Onuncu Adam'ın bulgusu) tablo olarak.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("skfem")

from spine_mesh.model import relative_difference  # noqa: E402
from spine_mesh.referees import calculix as cc  # noqa: E402
from spine_mesh.referees import skfem as sk  # noqa: E402
from test_hakem_yardimci import (  # noqa: E402
    block_with_rect_hole, card_2d, card_3d, plate_with_rect_hole,
)

try:
    cc.find_ccx()
except cc.CalculixError:                       # pragma: no cover
    pytest.skip("ccx bulunamadı", allow_module_level=True)

#: ÖN KAYITLI eşik — MESH_PLANI.md §8.1 M0 ölçüt 3 ve §7.4 T3. Gevşetilmez.
U_TOL = 2e-6

#: Vaka 2B: dikdörtgen delikli düz kenarlı panel, sol kenar ankastre, sağ
#: kenarda çekme, üst kenarda basınç (yüzeye dik → CalculiX'te *DLOAD P).
CARD_2D = dict(boundary={"sol": {"type": "fixed"},
                         "sag": {"type": "traction", "t": [50e6, 0, 0]},
                         "ust": {"type": "traction", "t": [0, -5e6, 0]},
                         "alt": {"type": "free"}, "delik": {"type": "free"}},
               thickness=0.002, E=70e9, nu=0.33)
#: Vaka 3B: z boyunca dikdörtgen delikli blok, x = 0 ankastre, x = L'de
#: çekme, üst yüzde basınç; kalan yüzler serbest.
CARD_3D = dict(boundary={"sol": {"type": "fixed"},
                         "sag": {"type": "traction", "t": [20e6, 0, 0]},
                         "ust": {"type": "traction", "t": [0, 0, -2e6]},
                         "diger": {"type": "free"}},
               E=210e9, nu=0.3)


def _round7(a: np.ndarray) -> np.ndarray:
    return np.array([float(f"{v:.6e}") for v in a.ravel()]).reshape(a.shape)


def _compare(model, card, label, **ccx_kw):
    rs = sk.solve(model, card)
    rc = cc.solve(model, card, **ccx_kw)
    d = relative_difference(rc, rs)
    load = np.linalg.norm(rs.meta["applied_load_total"])
    dR = max(np.linalg.norm(rc.reaction[k] - rs.reaction[k]) for k in rs.reaction) / load
    same7 = float(np.mean(_round7(rs.u) == rc.u))
    floor = float(np.linalg.norm(_round7(rs.u) - rs.u) / np.linalg.norm(rs.u))
    print(f"\n[{label}] düğüm={len(model.points)} eleman={len(model.cells)} "
          f"u_l2={d['u_l2']:.3e} (yuvarlama tabanı {floor:.3e}) enerji={d['energy']:.3e} "
          f"tepki={dR:.3e} 7-basamak-özdeş={same7:.4f} "
          f"süre skfem={rs.wall_time_s:.3f}s ccx={rc.wall_time_s:.3f}s "
          f"denge skfem={rs.meta['equilibrium_residual']:.1e} ccx={rc.meta['equilibrium_residual']:.1e}")
    return rs, rc, d, dR, same7


@pytest.fixture(scope="module")
def panel():
    return plate_with_rect_hole(h=0.01)


@pytest.fixture(scope="module")
def blok():
    return block_with_rect_hole(h=0.012)


def test_olcut3_duzlem(panel):
    card = card_2d(**CARD_2D)
    rs, rc, d, dR, same7 = _compare(panel, card, "2B panel, CPE6 eşdeğeri")
    assert rc.meta["element"] == "CPE6"
    assert d["u_l2"] <= U_TOL
    assert same7 >= 0.99
    assert dR <= U_TOL
    assert rs.meta["equilibrium_residual"] < 1e-10
    assert rc.meta["equilibrium_residual"] < U_TOL


def test_olcut3_3b(blok):
    card = card_3d(**CARD_3D)
    rs, rc, d, dR, same7 = _compare(blok, card, "3B blok, C3D10")
    assert rc.meta["element"] == "C3D10"
    assert d["u_l2"] <= U_TOL
    assert same7 >= 0.99
    assert dR <= U_TOL
    assert rs.meta["equilibrium_residual"] < 1e-10
    assert rc.meta["equilibrium_residual"] < U_TOL


@pytest.mark.parametrize("bozma", ["E_yuzde5", "yuk_isareti"])
def test_kor_nokta(blok, bozma):
    """T7: bozulmuş girdi farkı eşiğin çok üstüne çıkarmalı."""
    card = card_3d(**CARD_3D)
    bad = card_3d(**CARD_3D)
    if bozma == "E_yuzde5":
        bad["material"] = {"E": 1.05 * card["material"]["E"], "nu": card["material"]["nu"]}
    else:
        bad["boundary"] = dict(bad["boundary"], ust={"type": "traction", "t": [0, 0, 2e6]})
    d = relative_difference(cc.solve(blok, card), sk.solve(blok, bad))
    print(f"\n[T7 {bozma}] u_l2={d['u_l2']:.3e} enerji={d['energy']:.3e}")
    assert d["u_l2"] > 100 * U_TOL


def test_cps_kalinlik_taramasi(panel):
    """CalculiX'in KENDİ düzlem gerilme elemanı (CPS6, içeride C3D15'e
    açılıyor) düzgün olmayan alanda gerçek 2B düzlem gerilmeden ayrılıyor
    ve fark kalınlığa bağlı; CPE6 eşdeğeri her kalınlıkta eşiğin altında.
    Bu test bulguyu belgeler: CPS hakem yolu olarak KULLANILMAZ."""
    rows = []
    for th in (1e-4, 0.002, 0.1, 0.5):
        card = card_2d(**dict(CARD_2D, thickness=th))
        rs = sk.solve(panel, card)
        out = {}
        for mode in ("CPE", "CPS"):
            rc = cc.solve(panel, card, plane_stress_element=mode)
            out[mode] = (relative_difference(rc, rs), rc.meta["n_equations"])
        rows.append((th, out))
    print("\n[CPS/CPE kalınlık taraması] t[m] | CPE u_l2, enerji, denklem | CPS u_l2, enerji, denklem")
    for th, out in rows:
        (dE, nE), (dS, nS) = out["CPE"], out["CPS"]
        print(f"  {th:<7g}| {dE['u_l2']:.2e}, {dE['energy']:.2e}, {nE} | "
              f"{dS['u_l2']:.2e}, {dS['energy']:.2e}, {nS}")
        assert dE["u_l2"] <= U_TOL
        assert dS["u_l2"] > 10 * U_TOL
        assert nS > nE
    # Kalınlık arttıkça CPS farkı büyüyor (ince sınırda bile sıfıra inmiyor).
    cps = [out["CPS"][0]["u_l2"] for _, out in rows]
    assert cps == sorted(cps)
