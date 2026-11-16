"""
M0 çıkış ölçütü 1 (devam): mesh alanı / hacmi analitik değerle.

- Düz kenarlı 2B parçada mesh alanı = çokgen alanı, bağıl hata ≤ 1e-10.
- Eğri kenarlı parçada mesh inceldikçe analitik değere yakınsar; kuramsal
  eğim birinci derecede 2 (çember çokgenle yaklaşılır), ikinci derecede 4
  (çember parabol yaylarıyla yaklaşılır).
- Köşe yuvarlatmasının alan farkı analitik (eski kodda yuvarlatma hiç
  uygulanmıyordu, fark 0 çıkardı).

Analitik değerler `test_hat_ortak`'ta elle yazılmıştır; CAD çekirdeğinden
(gmsh `getMass`) OKUNMAZ.
"""

import math

import numpy as np
import pytest

pytest.importorskip("gmsh")

import test_hat_ortak as ortak                              # noqa: E402
from spine_mesh import geometry, mesh                       # noqa: E402
from spine_mesh.mesh import (_quadrature, element_quality,  # noqa: E402
                             jacobian_determinants, make_mesh_model, mesh_measure)

STRAIGHT_RTOL = 1e-10        # M0 ölçütü: düz kenarlı 2B'de alan hatası
#: Yakınsama eğiminin kuramsal değerden aşağı sapma payı (ön tanımlı).
SLOPE_MARGIN = 0.3


# ---------------------------------------------------------------------------
# Kareleme kuralları tam mı? (alan hesabının dayanağı)
# ---------------------------------------------------------------------------

def _monomial_integral(powers):
    """Birim simplekste ∫ Π x_i^{p_i} = Π p_i! / (Σp_i + boyut)!."""
    dim = len(powers)
    return (math.prod(math.factorial(p) for p in powers)
            / math.factorial(sum(powers) + dim))


@pytest.mark.parametrize("dim, degree", [(2, 2), (3, 3)])
def test_kareleme_tek_terimlileri_tam_integre_eder(dim, degree):
    bary, weights = _quadrature(dim)
    xi = bary[:, 1:]                       # ξ = (λ1, λ2[, λ3])
    ranges = [range(degree + 1)] * dim
    for powers in np.ndindex(*[len(r) for r in ranges]):
        if sum(powers) > degree:
            continue
        numeric = float(np.sum(weights * np.prod(xi ** np.array(powers), axis=1)))
        assert numeric == pytest.approx(_monomial_integral(powers), abs=1e-15), powers


# ---------------------------------------------------------------------------
# Elle kurulmuş mesh'ler
# ---------------------------------------------------------------------------

@pytest.mark.filterwarnings("ignore::spine_mesh.mesh.MeshQualityWarning")
def test_elle_mesh_alanlari():
    p, c, s = ortak.unit_square()
    assert make_mesh_model(p, c, "triangle", s).meta["measure"] == pytest.approx(1.0, abs=1e-15)
    p, c, s = ortak.square_frame()
    assert make_mesh_model(p, c, "triangle", s).meta["measure"] == pytest.approx(8.0, abs=1e-14)
    p, c, s = ortak.unit_tetra()
    assert make_mesh_model(p, c, "tetra", s).meta["measure"] == pytest.approx(1 / 6, abs=1e-15)


def test_egri_kenarli_ucgenin_alani():
    """Bir kenarı parabol olan ikinci derece üçgen.

    Köşeler (0,0), (1,0), (0,1); (0-1) kenarının orta düğümü (0,5, −0,1)'e
    çekilmiş. O kenar x(s) = s, y(s) = −0,4·s·(1 − s) parabolüdür; düz
    kenarla arasındaki alan ∫ 0,4·s(1−s) ds = 0,4/6. Toplam 0,5 + 0,4/6.
    """
    points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0],
                       [0.5, -0.1, 0], [0.5, 0.5, 0], [0, 0.5, 0]], dtype=float)
    cells = np.array([[0, 1, 2, 3, 4, 5]])
    sets = {"hepsi": np.array([[0, 1, 3], [1, 2, 4], [2, 0, 5]])}
    m = make_mesh_model(points, cells, "triangle6", sets)
    assert mesh_measure(m) == pytest.approx(0.5 + 0.4 / 6.0, abs=1e-15)


# ---------------------------------------------------------------------------
# Düz kenarlı 2B: alan ≤ 1e-10
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("size", [0.02, 0.008, 0.003])
def test_duz_kenarli_l_alani(order, size):
    m = ortak.bracket(size=size, order=order)
    assert abs(m.meta["measure"] - ortak.L_AREA) / ortak.L_AREA <= STRAIGHT_RTOL


def test_duz_kenarli_alan_olcege_duyarli():
    """Kör nokta denetimi: kol %0,1 uzarsa alan testi kırmızıya düşmeli."""
    spec = geometry.l_bracket(leg_x=0.1001, leg_y=0.08, thickness=0.02)
    m = mesh.build_mesh(spec, size=0.008, order=2)
    assert abs(m.meta["measure"] - ortak.L_AREA) / ortak.L_AREA > 1e-4


# ---------------------------------------------------------------------------
# Eğri kenarlı: yakınsama
# ---------------------------------------------------------------------------

def _errors(spec, sizes, order, exact):
    out = []
    for h in sizes:
        m = mesh.build_mesh(spec, size=h, order=order, elements_per_circle=0)
        out.append(abs(m.meta["measure"] - exact) / exact)
    return out


@pytest.mark.parametrize("order, theory", [(1, 2.0), (2, 4.0)])
def test_delikli_plaka_alani_yakinsar(order, theory, record_property):
    sizes = [0.02, 0.01, 0.005]
    errors = _errors(geometry.plate_with_hole(**ortak.PLATE), sizes, order,
                     ortak.PLATE_AREA)
    measured = ortak.slope(sizes, errors)
    record_property("alan_yakinsama_egimi", measured)
    print(f"\n[ölçüm] delikli plaka, derece {order}: bağıl alan hataları "
          f"{['%.3e' % e for e in errors]}, eğim {measured:.2f} (kuram {theory:g})")
    assert errors[0] > errors[1] > errors[2]
    assert measured >= theory - SLOPE_MARGIN


@pytest.mark.filterwarnings("ignore::spine_mesh.mesh.MeshQualityWarning")
@pytest.mark.parametrize("order, theory", [(1, 2.0), (2, 4.0)])
def test_delikli_blok_hacmi_yakinsar(order, theory, record_property):
    sizes = [0.016, 0.008, 0.004]
    errors = _errors(geometry.block_with_hole(**ortak.BLOCK), sizes, order,
                     ortak.BLOCK_VOLUME)
    measured = ortak.slope(sizes, errors)
    record_property("hacim_yakinsama_egimi", measured)
    print(f"\n[ölçüm] delikli blok, derece {order}: bağıl hacim hataları "
          f"{['%.3e' % e for e in errors]}, eğim {measured:.2f} (kuram {theory:g})")
    assert errors[0] > errors[1] > errors[2]
    assert measured >= theory - SLOPE_MARGIN


def test_ikinci_derece_egri_kenar_alani_iyilestirir():
    """Aynı düğümlerle: eğri kenarlı eleman, düz kenarlıdan çok daha doğru."""
    curved = ortak.plate(size=0.01, order=2, curved=True)
    straight = ortak.plate(size=0.01, order=2, curved=False)
    e_curved = abs(curved.meta["measure"] - ortak.PLATE_AREA)
    e_straight = abs(straight.meta["measure"] - ortak.PLATE_AREA)
    assert e_curved < 1e-2 * e_straight
    # Düz kenarlı ikinci derece = birinci derece ile aynı çokgen.
    assert straight.meta["measure"] == pytest.approx(
        ortak.plate(size=0.01, order=1).meta["measure"], rel=1e-12)


# ---------------------------------------------------------------------------
# Köşe yuvarlatması (eski hatanın testi, denetim M15)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("r", [0.004, 0.008])
def test_ic_kose_yuvarlatmasi_alani_analitik_kadar_degistirir(r):
    """İç (girintili) köşeyi yuvarlatmak malzeme EKLER: ΔA = +r²(1 − π/4).

    Eski kodda yuvarlatma uygulanmıyordu; ΔA = 0 çıkardı.
    """
    sharp = ortak.bracket(size=0.004)
    filleted = ortak.bracket(fillet_radius=r, size=0.004)
    delta = filleted.meta["measure"] - sharp.meta["measure"]
    exact = r ** 2 * ortak.CORNER_FACTOR
    assert delta == pytest.approx(exact, rel=1e-3)
    assert filleted.meta["measure"] == pytest.approx(ortak.L_AREA + exact, rel=1e-6)


def test_dis_kose_yuvarlatmasi_alani_analitik_kadar_kucultur():
    """Dış köşeyi yuvarlatmak malzeme ALIR: ΔA = −R²(1 − π/4)."""
    big_r = 0.01
    sharp = ortak.bracket(size=0.004)
    rounded = ortak.bracket(outer_radius=big_r, size=0.004)
    delta = rounded.meta["measure"] - sharp.meta["measure"]
    assert delta == pytest.approx(-big_r ** 2 * ortak.CORNER_FACTOR, rel=1e-3)
    assert "dis_kose" in rounded.boundary_sets


def test_centikli_plaka_alani_yakinsar():
    spec = geometry.notched_plate(**ortak.NOTCH)
    sizes = [0.02, 0.01, 0.005]
    errors = _errors(spec, sizes, 2, ortak.NOTCH_AREA)
    assert errors[0] > errors[1] > errors[2]
    assert ortak.slope(sizes, errors) >= 4.0 - SLOPE_MARGIN


# ---------------------------------------------------------------------------
# Kalite ölçüsü ve Jacobian
# ---------------------------------------------------------------------------

def test_kalite_olcusu_bilinen_elemanlarda():
    # Eşkenar üçgen → 1; düzgün dörtyüzlü → 1.
    tri = np.array([[0, 0, 0], [1, 0, 0], [0.5, math.sqrt(3) / 2, 0]])
    assert element_quality(tri, np.array([[0, 1, 2]]), "triangle")[0] == pytest.approx(1.0)
    tet = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], dtype=float)
    assert element_quality(tet, np.array([[0, 1, 2, 3]]), "tetra")[0] == pytest.approx(1.0)
    # Dik ikizkenar üçgen: r_iç = (2 − √2)/2, r_çevrel = √2/2 → 2r/R = 2(√2 − 1).
    p, c, _ = ortak.unit_square()
    assert element_quality(p, c[:1], "triangle")[0] == pytest.approx(2 * (math.sqrt(2) - 1))
    # Birim dik dörtyüzlü: r_iç = 1/(3 + √3), r_çevrel = √3/2.
    p, c, _ = ortak.unit_tetra()
    assert element_quality(p, c, "tetra")[0] == pytest.approx(
        3 * (1 / (3 + math.sqrt(3))) / (math.sqrt(3) / 2))


def test_kalite_gmsh_olcusuyle_ayni():
    """Bağımsız hesap: gmsh'in 'gamma' ölçüsü aynı yarıçap oranını verir."""
    import gmsh
    spec = geometry.block_with_hole(**ortak.BLOCK)
    with geometry.gmsh_session():
        real = geometry.realize(spec)
        gmsh.option.setNumber("Mesh.MeshSizeMax", 0.012)
        gmsh.model.mesh.generate(3)
        tags, coords, _ = gmsh.model.mesh.getNodes()
        _, etags, enodes = gmsh.model.mesh.getElements(3, real.domain_tag)
        gamma = np.asarray(gmsh.model.mesh.getElementQualities(list(etags[0]), "gamma"))
    points = np.zeros((int(tags.max()) + 1, 3))
    points[tags.astype(int)] = coords.reshape(-1, 3)
    cells = enodes[0].reshape(-1, 4).astype(int)
    assert np.allclose(element_quality(points, cells, "tetra"), gamma, rtol=1e-9)


def test_duz_elemanda_jacobian_sabit():
    p, c, _ = ortak.unit_tetra()
    p2, c2, _ = ortak.to_second_order(p, c, "tetra10")
    bary = np.random.default_rng(0).dirichlet(np.ones(4), size=7)
    det = jacobian_determinants(p2, c2, "tetra10", bary)
    assert np.allclose(det, 1.0, atol=1e-13)      # det J = 6 × hacim = 1


def test_mesh_kalite_raporu_meta_icinde():
    q = ortak.block().meta["quality"]
    assert 0 < q["worst"] <= q["median"] <= 1
    assert q["n_inverted"] == 0 and 0 < q["min_jacobian_ratio"] <= 1.0 + 1e-12
    # Düz kenarlı elemanlarda Jacobian oranı tam 1.
    assert ortak.block(curved=False).meta["quality"]["min_jacobian_ratio"] == \
        pytest.approx(1.0, abs=1e-9)
