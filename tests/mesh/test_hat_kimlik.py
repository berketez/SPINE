"""
Mesh kimliği: belirlenimci SHA-256.

Aynı mesh → aynı kimlik (gösterimden bağımsız: dtype, bellek düzeni,
sözlük sırası, küme içi satır sırası). İçerik değişince (tek düğüm, tek
bağlantı, tek küme üyeliği, numaralama) kimlik değişir.
"""

import hashlib

import numpy as np
import pytest

pytest.importorskip("gmsh")

import test_hat_ortak as ortak                              # noqa: E402
from spine_mesh import geometry, mesh                       # noqa: E402
from spine_mesh.identity import (MeshIdentityError, compute_mesh_id,   # noqa: E402
                                 verify_mesh_id)
from spine_mesh.model import MeshModel                      # noqa: E402


def frame_id(points=None, cells=None, sets=None):
    p, c, s = ortak.square_frame()
    return compute_mesh_id(p if points is None else points,
                           c if cells is None else cells, "triangle",
                           s if sets is None else sets)


# ---------------------------------------------------------------------------
# Belirlenimcilik
# ---------------------------------------------------------------------------

def test_kimlik_sha256_hex():
    ident = frame_id()
    assert len(ident) == 64 and int(ident, 16) >= 0
    assert ident == frame_id()


def test_ayni_mesh_iki_kez_uretilince_ayni_kimlik():
    spec = geometry.plate_with_hole(**ortak.PLATE)
    a = mesh.build_mesh(spec, size=0.01, order=2)
    b = mesh.build_mesh(geometry.plate_with_hole(**ortak.PLATE), size=0.01, order=2)
    assert a is not b
    assert a.mesh_id == b.mesh_id
    assert np.array_equal(a.points, b.points) and np.array_equal(a.cells, b.cells)


def test_ayni_3b_mesh_iki_kez_uretilince_ayni_kimlik():
    spec = geometry.block_with_hole(**ortak.BLOCK)
    a = mesh.build_mesh(spec, size=0.012, order=2)
    b = mesh.build_mesh(spec, size=0.012, order=2)
    assert a.mesh_id == b.mesh_id


def test_uretilen_modelin_kimligi_dizileriyle_tutarli():
    for m in (ortak.plate(), ortak.block()):
        verify_mesh_id(m)
        assert m.mesh_id == compute_mesh_id(m.points, m.cells, m.cell_type,
                                            m.boundary_sets)


def test_farkli_ayar_farkli_kimlik():
    ids = {ortak.plate(size=0.01, order=1).mesh_id,
           ortak.plate(size=0.01, order=2).mesh_id,
           ortak.plate(size=0.01, order=2, curved=False).mesh_id,
           ortak.plate(size=0.02, order=2).mesh_id}
    assert len(ids) == 4


# ---------------------------------------------------------------------------
# Gösterimden bağımsızlık
# ---------------------------------------------------------------------------

def test_dtype_ve_bellek_duzeninden_bagimsiz():
    p, c, s = ortak.square_frame()          # koordinatlar float32'de tam temsil edilir
    ref = frame_id()
    assert frame_id(points=p.astype(np.float32)) == ref
    assert frame_id(points=p.astype(int)) == ref
    assert frame_id(points=p.astype(">f8")) == ref                     # bayt sırası
    assert frame_id(points=np.asfortranarray(p)) == ref                # Fortran düzeni
    assert frame_id(cells=c.astype(np.int32)) == ref
    assert frame_id(cells=c.astype(np.uint16)) == ref
    assert frame_id(cells=np.asfortranarray(c)) == ref
    assert frame_id(points=p.tolist(), cells=c.tolist()) == ref        # liste girdisi
    wide = np.zeros((len(p), 6)); wide[:, ::2] = p
    assert frame_id(points=wide[:, ::2]) == ref                        # bitişik olmayan dilim
    assert frame_id(sets={k: v.astype(np.int32) for k, v in s.items()}) == ref


def test_sozluk_ve_satir_sirasindan_bagimsiz():
    p, c, s = ortak.square_frame()
    ref = frame_id()
    assert frame_id(sets={"delik": s["delik"], "dis": s["dis"]}) == ref
    assert frame_id(sets={"dis": s["dis"][[3, 1, 0, 2]],
                          "delik": s["delik"][::-1]}) == ref


def test_eksi_sifir_arti_sifirla_ayni():
    p, _, _ = ortak.square_frame()
    q = p.copy()
    q[:, 2] = -0.0
    assert frame_id(points=q) == frame_id()


# ---------------------------------------------------------------------------
# Değişiklikte değişir
# ---------------------------------------------------------------------------

def test_tek_dugum_kayinca_degisir():
    p, _, _ = ortak.square_frame()
    ref = frame_id()
    for node, axis in ((0, 0), (5, 1), (7, 2)):
        q = p.copy()
        q[node, axis] = np.nextafter(q[node, axis], np.inf)      # en küçük adım
        assert frame_id(points=q) != ref


def test_baglanti_degisince_degisir():
    _, c, _ = ortak.square_frame()
    ref = frame_id()
    rotated = c.copy()
    rotated[0] = rotated[0, [1, 2, 0]]            # aynı eleman, farklı başlangıç düğümü
    assert frame_id(cells=rotated) != ref
    assert frame_id(cells=c[::-1]) != ref         # eleman sırası kimliğin parçası


def test_dugum_numaralamasi_degisince_degisir():
    """Sonuçlar düğüm sırasıyla tutulur; yeniden numaralanmış mesh başka mesh'tir."""
    p, c, s = ortak.square_frame()
    perm = np.array([1, 0, 2, 3, 4, 5, 6, 7])
    assert frame_id(points=p[perm], cells=perm[c],
                    sets={k: perm[v] for k, v in s.items()}) != frame_id()


def test_kume_degisince_degisir():
    _, _, s = ortak.square_frame()
    ref = frame_id()
    assert frame_id(sets={"dis": s["dis"], "hole": s["delik"]}) != ref          # ad
    # Sıralamadaki yeri değişmeyen ad değişikliği de (delik → delim) kimliği değiştirir.
    assert frame_id(sets={"dis": s["dis"], "delim": s["delik"]}) != ref
    moved = {"dis": np.vstack([s["dis"], s["delik"][:1]]), "delik": s["delik"][1:]}
    assert frame_id(sets=moved) != ref                                          # üyelik
    assert frame_id(sets={"dis": s["dis"][:, ::-1], "delik": s["delik"]}) != ref  # yön
    assert frame_id(sets={"dis": s["dis"]}) != ref                              # eksik küme


def test_eleman_turu_kimligin_parcasi():
    p, c, _ = ortak.unit_tetra()
    as_tetra = compute_mesh_id(p, c, "tetra", {})
    # Aynı baytlar "iki kenar" gibi parçalansa da kimlik aynı çıkmaz.
    h = hashlib.sha256(p.tobytes() + c.astype("<i8").tobytes()).hexdigest()
    assert as_tetra != h
    assert as_tetra != compute_mesh_id(p, c, "tetra", {"hepsi": np.array([[0, 2, 1]])})


def test_meta_kimligi_etkilemez():
    m = ortak.plate(order=1)
    other = MeshModel(m.points, m.cells, m.cell_type, m.boundary_sets, m.mesh_id,
                      meta={"not": "başka"})
    verify_mesh_id(other)


# ---------------------------------------------------------------------------
# Bozuk girdi
# ---------------------------------------------------------------------------

def test_degismis_model_dogrulamada_yakalanir():
    m = ortak.plate(order=1)
    moved = m.points.copy()
    moved[3, 1] += 1e-12
    with pytest.raises(MeshIdentityError, match="uyuşmuyor"):
        verify_mesh_id(MeshModel(moved, m.cells, m.cell_type, m.boundary_sets, m.mesh_id))


def test_bozuk_girdi_hata_verir():
    p, c, s = ortak.square_frame()
    with pytest.raises(MeshIdentityError):
        compute_mesh_id(p[:, :2], c, "triangle", s)                # (n, 2) koordinat
    with pytest.raises(MeshIdentityError):
        compute_mesh_id(p, c.astype(float), "triangle", s)         # kesirli bağlantı
    with pytest.raises(MeshIdentityError):
        compute_mesh_id(p, c, "tetra", s)                          # yanlış düğüm sayısı
    with pytest.raises(MeshIdentityError):
        compute_mesh_id(p, c, "hexahedron", s)
    bad = p.copy(); bad[0, 0] = np.nan
    with pytest.raises(MeshIdentityError):
        compute_mesh_id(bad, c, "triangle", s)
    with pytest.raises(MeshIdentityError):
        compute_mesh_id(p, c, "triangle", {"dis": s["dis"][:, :1]})
