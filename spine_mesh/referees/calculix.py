"""
CalculiX hakem köprüsü — doğrusal statik elastisite, dış süreç (ccx 2.23).

    solve(model: MeshModel, card: dict, *, ccx=None, workdir=None,
          plane_stress_element="CPE", traction_mode="pressure") -> SolveResult

Ne yapar (Berke için kısa):
    MeshModel + kartı CalculiX'in girdi dosyasına (.inp) yazar, ccx'i
    geçici bir dizinde koşturur, sonuçları .dat dosyasından okur ve
    MeshModel düğüm sırasında SolveResult döndürür. Yük ve sınır koşulu
    CalculiX'in KENDİ anahtar kelimeleriyle girer (*BOUNDARY, *DLOAD);
    scikit-fem köprüsüyle hiçbir yük/sınır koşulu kodu paylaşılmaz.

ÇIKTI HASSASİYETİ — neden .dat, neden .frd değil (ölçüldü, 2026-11-16):
    - .frd (ASCII) düğüm değerlerini E12.5 yazar: 6 anlamlı basamak,
      değer başına bağıl yuvarlama ≤ 5·10⁻⁶. Ölçüt 3'ün 2·10⁻⁶ eşiği için
      yetersiz.
    - .dat (*NODE PRINT / *EL PRINT) Fortran biçimi (i10,1p,3(1x,e13.6)):
      7 anlamlı basamak, değer başına bağıl yuvarlama ≤ 5·10⁻⁷. Bağıl L2
      farkına katkısı da ≤ 5·10⁻⁷ → 2·10⁻⁶ eşiğinin dörtte biri.
      Bu köprü bütün sonuçları .dat'tan okur.
    - İkili .frd: bu ccx yapısında ulaşılamadı. `ccx -i job -o bin`
      denendi, çıktı yine ASCII (ikilide "-o" seçeneği hiç geçmiyor).
    - *FREQUENCY, SOLVER=MATRIXSTORAGE rijitlik matrisini 14 basamakla
      (%20.13e) .sti dosyasına yazıyor (denendi); yalnız K verir, yük
      vektörünü vermez, bu yüzden çözüm yolu olarak kullanılmadı.
    - Ana oturumun duman testinde .dat'ın BOŞ kalmasının nedeni: CalculiX
      "NALL" kümesini kendiliğinden TANIMLAMAZ (o ad cgx'in alışkanlığı).
      Günlükte "*WARNING reading *NODE PRINT: node set NALL does not exist"
      yazıyor ve istek yok sayılıyor. Bu köprü kümeyi *NODE, NSET=NALL ile
      kendisi tanımlar.
    - GİRDİ tarafı da hassasiyet kaybettirebilir: ccx sayısal alanı 20
      karakterle okuyor (CCX_FIELD_WIDTH; 21 karakterlik bir sayı SESSİZCE
      yanlış okundu). Bu köprü her sayıyı ≤ 20 karakterle, ≥ 14 anlamlı
      basamakla yazar (|üs| ≥ 100 ise ≥ 13).

DÜZLEM GERİLME — CalculiX'in CPS elemanı neden varsayılan değil (ölçüldü):
    CalculiX bütün 2B elemanları içeride 3B kamaya "açar". Kanıt: ikilinin
    dizgi tablosunda iç eleman etiketleri "C3D6  S", "C3D15 S" (düzlem
    gerilme), "C3D6  E", "C3D15 E" (düzlem şekil değiştirme) duruyor; aynı
    delikli panelde (378 düğüm) CPS6 1486 denklem, CPE6 730 denklem
    çözüyor (2B'de serbest derece sayısı 730). Yani CPS'te kalınlık
    yönündeki yer değiştirmeler gerçek bilinmeyen olarak kalıyor.
    Yorum (ölçümle tutarlı, kılavuzdan doğrulanmadı): σzz = 0 noktasal
    değil, açılmış 3B elemanın çözümüyle sağlanıyor; εzz düğüm değerlerinden
    sürekli enterpole ediliyor (gerçek düzlem gerilmede eleman içinde
    −ν/(1−ν)(εxx+εyy), elemanlar arası süreksiz) ve kalınlıkla enine kayma
    ekleniyor. Ölçülen: düzgün gerilmede CPS birebir tutuyor (yuvarlama
    düzeyi); düzgün olmayan alanda fark ince sınırda bile ~1,6·10⁻⁴'te
    takılıyor ve kalınlıkla büyüyor (t = 0,5 m'de 5,9·10⁻²). Tablo:
    tests/mesh/test_hakem_uyum.py::test_cps_kalinlik_taramasi.
    Gerçek 2B düzlem gerilmeyi CalculiX'in kendi elemanıyla kurmanın yolu:
    DÜZLEM ŞEKİL DEĞİŞTİRME elemanı (CPE3/CPE6) + dönüştürülmüş malzeme
        E* = E (1 + 2ν) / (1 + ν)²,   ν* = ν / (1 + ν).
    Bu, kapalı form bir özdeşliktir: D_düzlem-şekil-değiştirme(E*, ν*) ≡
    D_düzlem-gerilme(E, ν) (üç terim de birebir aynı; test edildi).
    CPE açılımında kalınlık yönü kilitlidir, düzlem içi yer değiştirme
    kalınlık boyunca sabittir → açılmış eleman tam olarak 2B elemandır.
    Bedeli: CalculiX'in raporladığı u_z ve σzz bu yolda anlamsızdır
    (zaten 2B sonuçta yok). ν ≤ −0,5 için 1 + ν* ≤ 0 olur; bu yol o
    malzemede çalışmaz (hata verilir). plane_stress_element="CPS" ile
    CalculiX'in kendi düzlem gerilme elemanı seçilebilir (yalnız ölçüm için).

YÜKLER — CalculiX vektör yüzey kuvvetini doğrudan desteklemiyor:
    ccx 2.23'te katı/düzlem eleman yüzeyine yalnız BASINÇ (yüzeye dik,
    *DLOAD Pn) verilebilir; "TRVEC/TRSHR" gibi teğetsel yüzey kuvveti
    anahtarı yok (ikilinin dizgilerinde aranıp bulunamadı). Bu yüzden:
      traction_mode="pressure" (varsayılan): kümenin her yüzü düz ise ve
        t yüzeye dikse (|t − (t·n)n| ≤ PRESSURE_RTOL·|t|) *DLOAD P ile
        p = −t·n verilir (pozitif basınç yüzeye doğru iter; denendi).
        Aksi hâlde UnsupportedLoadError.
      traction_mode="nodal": basınca çevrilemeyen kümeler için tutarlı
        düğüm yükü BU KÖPRÜNÜN kendi Gauss integraliyle hesaplanıp
        *CLOAD olarak verilir. Bu yol CalculiX'in mekanizması DEĞİLDİR;
        meta['independence'] bunu kayda geçirir. Hakem uyumu testleri bu
        yolu kullanmaz.
    Hacim kuvveti: *DLOAD EALL, BX/BY/BZ (birim hacim başına; denendi).

TEPKİ — CalculiX'in RF'si iç kuvvettir:
    Ölçüldü: *NODE PRINT RF her düğümde iç kuvveti (K u) yazar; kısıtlı
    düğüme etkiyen dış yükü ÇIKARMAZ (kısıtlı düğüme verilen *CLOAD RF'yi
    değiştirmedi). Mesnet tepkisi R = K u − f olduğundan, kısıtlı
    derecelere düşen dış yük payı (f_c) bu köprünün kendi integraliyle
    hesaplanıp çıkarılır. f_c yalnız yük, kısıtlı düğüme değdiğinde
    sıfırdan farklıdır (yüklü kenarla mesnedin ortak köşesi, hacim
    kuvveti). Büyüklüğü meta['reaction_load_correction']'da durur.
    Denge denetimi meta['equilibrium_residual']: |Σtepki + Σyük| / |Σyük|;
    Σyük bu köprünün integralidir, yani bu sayı CalculiX'in uyguladığı
    yükle köprünün integralinin tutarlılığını da sınar.

ENERJİ: Σ *EL PRINT ELSE (CalculiX'in eleman şekil değiştirme enerjisi).
    Denetim için ½ Σ u·RF (RF = K u, bütün düğümler) meta['energy_u_rf'].

DÜĞÜM SIRASI: CalculiX tabloları (CCX_MIDSIDE_EDGES, CCX_FACES) ccx
    kılavuzunun eleman çizimlerinden yazıldı; VTK→CalculiX permütasyonu
    tablodan HESAPLANIR (elle yazılmaz) ve testte orta düğüm = kenar ortası,
    CalculiX'in kendi hesapladığı eleman hacmi/alanı (EVOL) ve yüz
    numarası (basınç yönü) ile doğrulanır. Ters yönlü eleman (negatif
    hacim/alan) köşe 1↔2 değiştirilerek düzeltilir.

wall_time_s: ccx sürecinin duvar saati (girdi okuma + montaj + çözüm +
    çıktı yazma). .inp yazma ve .dat okuma dahil değil.
"""

from __future__ import annotations

import functools
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from spine_mesh.model import FACET_TYPES, MIDSIDE_EDGES, MeshModel, SolveResult
from spine_mesh.referees._common import CONSTRAINT_TYPES, used_nodes, validate

# ---------------------------------------------------------------------------
# Sabitler
# ---------------------------------------------------------------------------

#: ccx yolunu veren ortam değişkeni (varsa öncelikli).
CCX_ENV_VAR = "SPINE_CCX"
#: Ortam değişkeni yoksa ve Python'un yanında ccx yoksa bakılan yer.
DEFAULT_CCX = Path.home() / "SPINE-calisma" / "env" / "bin" / "ccx"
#: ccx süreci için üst süre sınırı (s).
CCX_TIMEOUT_S = 600.0
#: ccx girdideki sayısal alanı en çok bu kadar karakterle okur (Fortran
#: f20.0). ÖLÇÜLDÜ: 21 karakterlik "2.000000000000000e-01" hata vermeden
#: 2.0 diye okundu (dörtyüzlü hacmi 10 kat çıktı); 22 karakterlik üstel
#: yazım hata verdi. Bu yüzden her sayı en çok 20 karakterle yazılır.
CCX_FIELD_WIDTH = 20
#: .dat'ın anlamlı basamak sayısı (Fortran e13.6) — değer başına bağıl
#: yuvarlama ≤ 0,5·10^(1−DAT_SIGNIFICANT_DIGITS).
DAT_SIGNIFICANT_DIGITS = 7
#: Yüzey kuvvetinin "yüzeye dik" sayılması için teğetsel payı (|t|'ye oranla).
PRESSURE_RTOL = 1e-9
#: Orta düğümün kenar ortasından sapma payı (kenar uzunluğuna oranla);
#: bunun üstündeki yüz "eğri" sayılır ve basınca çevrilmez.
STRAIGHT_RTOL = 1e-9
#: Köprünün kendi yük integrali için yön başına Gauss noktası sayısı
#: (çökertilmiş tensör kuralı; 4 nokta derece ≤ 5 polinomu tam integreler).
GAUSS_POINTS = 4

#: Eleman türü (CalculiX adı). "CPE" yolu düzlem gerilmeyi CPE + dönüştürülmüş
#: malzemeyle kurar (modül açıklaması).
CCX_ELEMENT = {
    ("solid3d", "tetra"): "C3D4",
    ("solid3d", "tetra10"): "C3D10",
    ("CPE", "triangle"): "CPE3",
    ("CPE", "triangle6"): "CPE6",
    ("CPS", "triangle"): "CPS3",
    ("CPS", "triangle6"): "CPS6",
}

#: CalculiX orta düğüm tablosu (0 tabanlı; kılavuz, C3D10 ve CPS6/CPE6
#: çizimleri): yerel düğüm → bağladığı köşe çifti.
CCX_MIDSIDE_EDGES = {
    "triangle6": {3: (0, 1), 4: (1, 2), 5: (2, 0)},
    "tetra10": {4: (0, 1), 5: (1, 2), 6: (2, 0), 7: (0, 3), 8: (1, 3), 9: (2, 3)},
}

#: CalculiX yüz numaraları (0 tabanlı köşe demetleri; *DLOAD "P1" = ilk demet).
#: Dörtyüzlü: 1-2-3, 1-4-2, 2-4-3, 3-4-1. Üçgen: 1-2, 2-3, 3-1.
CCX_FACES = {
    "triangle": [(0, 1), (1, 2), (2, 0)],
    "tetra": [(0, 1, 2), (0, 3, 1), (1, 3, 2), (2, 3, 0)],
}

_N_CORNERS = {"triangle": 3, "triangle6": 3, "tetra": 4, "tetra10": 4}
_BASE = {"triangle": "triangle", "triangle6": "triangle", "tetra": "tetra", "tetra10": "tetra"}


class CalculixError(RuntimeError):
    """ccx bulunamadı, hata verdi ya da beklenen çıktıyı yazmadı."""


class UnsupportedLoadError(NotImplementedError):
    """Yük, CalculiX'in kendi mekanizmasıyla (basınç) ifade edilemiyor."""


# ---------------------------------------------------------------------------
# ccx'i bulma ve sürüm
# ---------------------------------------------------------------------------

def find_ccx(explicit: Optional[str] = None) -> Path:
    """ccx yolunu bulur: argüman → $SPINE_CCX → Python'un yanındaki ccx →
    DEFAULT_CCX. PATH'e bakılmaz: Homebrew kopyası bu makinede kırık
    (MESH_PLANI.md §2.2)."""
    candidates = [explicit, os.environ.get(CCX_ENV_VAR),
                  Path(sys.executable).parent / "ccx", DEFAULT_CCX]
    for c in candidates:
        if c and Path(c).is_file() and os.access(c, os.X_OK):
            return Path(c)
    raise CalculixError("ccx bulunamadı (argüman, $SPINE_CCX, Python'un yanı, "
                        f"{DEFAULT_CCX} denendi).")


@functools.lru_cache(maxsize=None)
def ccx_version(ccx: str) -> str:
    """`ccx -v` çıktısından sürüm (ör. "2.23")."""
    out = subprocess.run([ccx, "-v"], capture_output=True, text=True, timeout=60)
    m = re.search(r"Version\s+([0-9][0-9.]*)", out.stdout + out.stderr)
    if not m:
        raise CalculixError(f"ccx sürümü okunamadı: {out.stdout!r}")
    return m.group(1)


# ---------------------------------------------------------------------------
# Düğüm sırası (VTK → CalculiX)
# ---------------------------------------------------------------------------

def vtk_to_ccx_permutation(cell_type: str, corner_perm=None) -> np.ndarray:
    """ccx_conn = vtk_conn[:, perm] olacak permütasyon.

    Köşeler `corner_perm` ile (varsayılan: aynı sıra) yeniden dizilir; her
    CalculiX orta düğüm yuvası (a, b) için VTK tablosunda AYNI köşe
    çiftini bağlayan yuva aranır. Yani permütasyon iki tablodan hesaplanır,
    elle yazılmaz.
    """
    nc = _N_CORNERS[cell_type]
    cp = list(range(nc)) if corner_perm is None else list(corner_perm)
    if cell_type not in MIDSIDE_EDGES:
        return np.array(cp)
    vtk_pairs = {frozenset(pair): loc for loc, pair in MIDSIDE_EDGES[cell_type].items()}
    perm = cp + [None] * len(CCX_MIDSIDE_EDGES[cell_type])
    for loc, (a, b) in CCX_MIDSIDE_EDGES[cell_type].items():
        perm[loc] = vtk_pairs[frozenset((cp[a], cp[b]))]
    return np.array(perm)


def _signed_measure(pts: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """Köşelerden işaretli alan (2B) ya da hacim (3B)."""
    x = pts[corners]
    if corners.shape[1] == 3:
        a, b = x[:, 1, :2] - x[:, 0, :2], x[:, 2, :2] - x[:, 0, :2]
        return 0.5 * (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])
    a, b, c = x[:, 1] - x[:, 0], x[:, 2] - x[:, 0], x[:, 3] - x[:, 0]
    return np.einsum("ij,ij->i", np.cross(a, b), c) / 6.0


def to_ccx_connectivity(model: MeshModel) -> Tuple[np.ndarray, int]:
    """CalculiX sırasında 0 tabanlı bağlantı; ters yönlü elemanlar köşe
    1↔2 değiştirilerek düzeltilir. Döndürür: (bağlantı, çevrilen eleman sayısı)."""
    ct = model.cell_type
    cells = np.asarray(model.cells, dtype=np.int64)
    pts = np.asarray(model.points, dtype=float)
    nc = _N_CORNERS[ct]
    flip = _signed_measure(pts, cells[:, :nc]) < 0.0
    swap = [0, 2, 1] + ([3] if nc == 4 else [])
    out = cells[:, vtk_to_ccx_permutation(ct)]
    out[flip] = cells[flip][:, vtk_to_ccx_permutation(ct, swap)]
    return out, int(flip.sum())


# ---------------------------------------------------------------------------
# Köprünün kendi yük integrali (yalnız tepki düzeltmesi ve "nodal" kip için)
# ---------------------------------------------------------------------------

_KIND_DIM = {"line": 1, "line3": 1, "triangle": 2, "triangle6": 2, "tetra": 3, "tetra10": 3}


def _kind_nodes(kind: str) -> List[Tuple[int, int]]:
    """Şekil fonksiyonu düğümleri: (i, i) köşe, (a, b) kenar ortası."""
    d = _KIND_DIM[kind]
    corners = [(i, i) for i in range(d + 1)]
    if kind == "line3":
        return corners + [(0, 1)]                      # köşe0, köşe1, orta
    if kind in MIDSIDE_EDGES:
        return corners + [MIDSIDE_EDGES[kind][k] for k in sorted(MIDSIDE_EDGES[kind])]
    return corners


def _simplex_rule(d: int, n: int = GAUSS_POINTS):
    """Referans simpleks {r ≥ 0, Σr ≤ 1} üzerinde çökertilmiş Gauss kuralı.
    Ağırlıkların toplamı simpleksin ölçüsüdür (1, 1/2, 1/6)."""
    g, w = np.polynomial.legendre.leggauss(n)
    g, w = (g + 1.0) / 2.0, w / 2.0
    if d == 1:
        return g[:, None], w
    if d == 2:
        U, V = np.meshgrid(g, g, indexing="ij")
        WU, WV = np.meshgrid(w, w, indexing="ij")
        pts = np.c_[U.ravel(), (V * (1 - U)).ravel()]
        return pts, (WU * WV * (1 - U)).ravel()
    U, V, W = np.meshgrid(g, g, g, indexing="ij")
    WU, WV, WW = np.meshgrid(w, w, w, indexing="ij")
    pts = np.c_[U.ravel(), (V * (1 - U)).ravel(), (W * (1 - U) * (1 - V)).ravel()]
    return pts, (WU * WV * WW * (1 - U) ** 2 * (1 - V)).ravel()


def _shape(kind: str, r: np.ndarray):
    """N (nq, nn) ve dN/dr (nq, nn, d), barisentrik koordinatlarla."""
    d = _KIND_DIM[kind]
    nq = len(r)
    L = np.c_[1.0 - r.sum(axis=1), r]                   # (nq, d+1)
    dL = np.vstack([-np.ones(d), np.eye(d)])             # (d+1, d)
    nodes = _kind_nodes(kind)
    quadratic = len(nodes) > d + 1
    N = np.empty((nq, len(nodes)))
    dN = np.empty((nq, len(nodes), d))
    for k, (a, b) in enumerate(nodes):
        if a == b and quadratic:
            N[:, k] = L[:, a] * (2 * L[:, a] - 1)
            dN[:, k] = (4 * L[:, a] - 1)[:, None] * dL[a]
        elif a == b:
            N[:, k] = L[:, a]
            dN[:, k] = dL[a]
        else:
            N[:, k] = 4 * L[:, a] * L[:, b]
            dN[:, k] = 4 * (L[:, a][:, None] * dL[b] + L[:, b][:, None] * dL[a])
    return N, dN


def consistent_nodal_load(points: np.ndarray, conn: np.ndarray, kind: str,
                          vec: np.ndarray, scale: float = 1.0) -> np.ndarray:
    """∫ N_i · vec dΩ (× scale) — sabit vektör yük için tutarlı düğüm yükü.
    Eleman eğri olabilir (izoparametrik eşleme, Gauss integrali).
    Döndürür: (n_düğüm, len(vec)) toplam."""
    d = _KIND_DIM[kind]
    r, w = _simplex_rule(d)
    N, dN = _shape(kind, r)
    X = points[conn]                                     # (ne, nn, 3)
    J = np.einsum("enx,qnd->eqxd", X, dN)                # (ne, nq, 3, d)
    G = np.einsum("eqxd,eqxk->eqdk", J, J)
    meas = np.sqrt(np.abs(np.linalg.det(G)))             # (ne, nq)
    nodal = np.einsum("q,qn,eq->en", w, N, meas) * scale  # (ne, nn)
    out = np.zeros((len(points), len(vec)))
    np.add.at(out, conn.ravel(), (nodal.ravel()[:, None] * np.asarray(vec)[None, :]))
    return out


# ---------------------------------------------------------------------------
# .inp yazma
# ---------------------------------------------------------------------------

def _num(v: float) -> str:
    """Sayıyı ccx'in okuyabileceği en çok CCX_FIELD_WIDTH karakterle yazar.

    Önce Python'un en kısa geri-dönüşümlü gösterimi (repr) denenir; sığmazsa
    üstel biçimde sığan en çok basamak: |üs| < 100 iken ≥ 14 anlamlı basamak
    (bağıl yuvarlama ≤ 5·10⁻¹⁴), daha büyük üste ≥ 13."""
    v = float(v)
    s = repr(v)
    if len(s) <= CCX_FIELD_WIDTH:
        return s
    for digits in range(16, 0, -1):
        s = f"{v:.{digits}e}"
        if len(s) <= CCX_FIELD_WIDTH:
            return s
    raise ValueError(f"{v!r} {CCX_FIELD_WIDTH} karaktere sığmıyor.")


def _id_lines(ids) -> List[str]:
    ids = [str(int(i)) for i in ids]
    return [", ".join(ids[k:k + 16]) for k in range(0, len(ids), 16)]


def _outward_normal(pts, facet_corners, opposite) -> np.ndarray:
    """Düz yüzün/kenarın dış birim normali (karşı köşeden uzağa)."""
    x = pts[facet_corners]
    if len(facet_corners) == 2:
        e = x[1, :2] - x[0, :2]
        n = np.array([e[1], -e[0], 0.0])
    else:
        n = np.cross(x[1] - x[0], x[2] - x[0])
    n /= np.linalg.norm(n)
    if np.dot(n, pts[opposite] - x[0]) > 0:
        n = -n
    return n


def _facet_is_straight(pts, row: np.ndarray, kind: str) -> bool:
    if kind not in ("line3", "triangle6"):
        return True
    pairs = [(0, 1)] if kind == "line3" else [MIDSIDE_EDGES["triangle6"][k] for k in (3, 4, 5)]
    mids = [2] if kind == "line3" else [3, 4, 5]
    for m, (a, b) in zip(mids, pairs):
        h = np.linalg.norm(pts[row[a]] - pts[row[b]])
        if np.linalg.norm(pts[row[m]] - 0.5 * (pts[row[a]] + pts[row[b]])) > STRAIGHT_RTOL * h:
            return False
    return True


def write_inp(model: MeshModel, card: dict, path: Path, *,
              plane_stress_element: str = "CPE",
              traction_mode: str = "pressure") -> dict:
    """CalculiX girdi dosyasını yazar. Döndürür: tepki/yük hesabı için bilgi."""
    if plane_stress_element not in ("CPE", "CPS"):
        raise ValueError("plane_stress_element 'CPE' ya da 'CPS' olmalı.")
    if traction_mode not in ("pressure", "nodal"):
        raise ValueError("traction_mode 'pressure' ya da 'nodal' olmalı.")
    dim = model.dim
    ct = model.cell_type
    pts = np.asarray(model.points, dtype=float)
    thick = float(card["thickness"]) if dim == 2 else 1.0
    E = float(card["material"]["E"])
    nu = float(card["material"]["nu"])
    if dim == 2:
        etype = CCX_ELEMENT[(plane_stress_element, ct)]
        if plane_stress_element == "CPE":
            if nu <= -0.5:
                raise ValueError("CPE eşdeğeri ν ≤ −0,5'te tanımsız (1 + ν* ≤ 0).")
            E, nu = E * (1 + 2 * nu) / (1 + nu) ** 2, nu / (1 + nu)
    else:
        etype = CCX_ELEMENT[("solid3d", ct)]

    conn, n_flipped = to_ccx_connectivity(model)
    nodes = used_nodes(model)
    lines = ["** SPINE hakem koprusu (spine_mesh/referees/calculix.py)",
             f"** mesh_id {model.mesh_id}",
             "*NODE, NSET=NALL"]
    lines += [f"{n + 1}, {_num(pts[n, 0])}, {_num(pts[n, 1])}, {_num(pts[n, 2])}" for n in nodes]
    lines.append(f"*ELEMENT, TYPE={etype}, ELSET=EALL")
    lines += [f"{e + 1}, " + ", ".join(str(int(v) + 1) for v in row) for e, row in enumerate(conn)]

    # Küme adları CalculiX'e güvenli adlarla (S1, S2, …) gider: ccx adları
    # büyük harfe çevirir ve yalnız ASCII kabul eder.
    set_alias = {name: f"S{k + 1}" for k, name in enumerate(sorted(card["boundary"]))}
    for name, alias in set_alias.items():
        if card["boundary"][name]["type"] in CONSTRAINT_TYPES:
            lines.append(f"*NSET, NSET={alias}")
            lines += _id_lines(model.set_nodes(name) + 1)

    lines += ["*MATERIAL, NAME=MAT", "*ELASTIC", f"{_num(E)}, {_num(nu)}",
              "*SOLID SECTION, ELSET=EALL, MATERIAL=MAT"]
    if dim == 2:
        lines.append(_num(thick))

    lines += ["*STEP", "*STATIC", "*BOUNDARY"]
    constrained: Dict[str, Dict[int, float]] = {}
    for name in sorted(card["boundary"]):
        bc = card["boundary"][name]
        kind = bc["type"]
        if kind == "fixed":
            comps = {c: 0.0 for c in range(dim)}
        elif kind == "symmetry":
            comps = {int(np.argmax(np.abs(bc["normal"]))): 0.0}
        elif kind == "displacement":
            comps = {c: float(v) for c, v in enumerate(bc["u"][:dim]) if v is not None}
        else:
            continue
        constrained[name] = comps
        for c, val in comps.items():
            lines.append(f"{set_alias[name]}, {c + 1}, {c + 1}, {_num(val)}")

    # Yükler.
    facet_kind = FACET_TYPES[ct]
    base = _BASE[ct]
    nc = _N_CORNERS[ct]
    face_lookup: Dict[Tuple[int, ...], Tuple[int, int, int]] = {}
    for e, row in enumerate(conn):
        for k, face in enumerate(CCX_FACES[base]):
            key = tuple(sorted(int(row[i]) for i in face))
            opposite = int(row[[i for i in range(nc) if i not in face][0]])
            face_lookup.setdefault(key, (e, k, opposite))

    dload, cload = [], []
    f_bridge = np.zeros((len(pts), dim))
    nodal_sets = []
    for name in sorted(card["boundary"]):
        bc = card["boundary"][name]
        if bc["type"] != "traction":
            continue
        tvec = np.array([float(c) for c in bc["t"]])
        if not np.any(tvec):
            continue
        fconn = np.asarray(model.boundary_sets[name], dtype=np.int64)
        f_set = consistent_nodal_load(pts, fconn, facet_kind, tvec[:dim], thick)
        f_bridge += f_set
        set_lines = []
        ok = True
        for row in fconn:
            key = tuple(sorted(int(v) for v in row[:dim]))
            if key not in face_lookup:
                raise ValueError(f"'{name}': sınır elemanı {row.tolist()} hiçbir elemanın yüzü değil.")
            e, k, opposite = face_lookup[key]
            n = _outward_normal(pts, row[:dim], opposite)
            tang = tvec - np.dot(tvec, n) * n
            if (not _facet_is_straight(pts, row, facet_kind)
                    or np.linalg.norm(tang) > PRESSURE_RTOL * np.linalg.norm(tvec)):
                ok = False
                break
            set_lines.append(f"{e + 1}, P{k + 1}, {_num(-np.dot(tvec, n))}")
        if ok:
            dload += set_lines
        elif traction_mode == "nodal":
            nodal_sets.append(name)
            for node in np.flatnonzero(np.any(f_set != 0.0, axis=1)):
                for c in range(dim):
                    if f_set[node, c] != 0.0:
                        cload.append(f"{node + 1}, {c + 1}, {_num(f_set[node, c])}")
        else:
            raise UnsupportedLoadError(
                f"'{name}': yüzey kuvveti yüzeye dik değil ya da yüz eğri; CalculiX "
                "yalnız basınç kabul eder. traction_mode='nodal' köprünün kendi "
                "düğüm yüküyle çözer (bağımsızlık kaybı meta'ya yazılır).")

    bf = card.get("body_force")
    if bf is not None and any(float(c) != 0.0 for c in bf[:dim]):
        bvec = np.array([float(c) for c in bf[:dim]])
        cells_vtk = np.asarray(model.cells, dtype=np.int64)
        f_bridge += consistent_nodal_load(pts, cells_vtk, ct, bvec, thick)
        for c, lab in enumerate(("BX", "BY", "BZ")[:dim]):
            if bvec[c] != 0.0:
                dload.append(f"EALL, {lab}, {_num(bvec[c])}")

    if dload:
        lines += ["*DLOAD"] + dload
    if cload:
        lines += ["*CLOAD"] + cload
    lines += ["*NODE PRINT, NSET=NALL", "U",
              "*NODE PRINT, NSET=NALL", "RF",
              "*EL PRINT, ELSET=EALL", "ELSE",
              "*EL PRINT, ELSET=EALL", "EVOL",
              "*END STEP", ""]
    path.write_text("\n".join(lines), encoding="ascii")
    return {"constrained": constrained, "f_bridge": f_bridge, "element": etype,
            "material_ccx": (E, nu), "n_flipped": n_flipped, "nodal_sets": nodal_sets,
            "set_alias": set_alias}


# ---------------------------------------------------------------------------
# .dat okuma
# ---------------------------------------------------------------------------

_FORTRAN_EXP = re.compile(r"(?<=[0-9])([+-][0-9]{3})$")


def _to_float(tok: str) -> float:
    """Fortran e13.6, üç basamaklı üste 'E' harfini düşürür (1.000000-100)."""
    try:
        return float(tok)
    except ValueError:
        return float(_FORTRAN_EXP.sub(r"E\1", tok))


def parse_dat(path: Path) -> Dict[str, np.ndarray]:
    """.dat bloklarını okur: başlıktaki ilk sözcük grubu → (n, 1 + k) dizi
    (ilk sütun düğüm/eleman numarası). Ör. "displacements", "forces",
    "internal energy", "volume"."""
    blocks: Dict[str, List[List[float]]] = {}
    current = None
    for line in Path(path).read_text(errors="replace").splitlines():
        s = line.strip()
        if not s:
            continue
        if " for set " in s:
            key = s.split(" for set ")[0].split("(")[0].strip()
            if key in blocks:
                raise CalculixError(f".dat'ta '{key}' bloğu iki kez var (birden çok artım?).")
            current = blocks.setdefault(key, [])
            continue
        if s.startswith(("S T E P", "INCREMENT")):
            current = None
            continue
        if current is not None:
            current.append([_to_float(t) for t in s.split()])
    return {k: np.array(v, dtype=float) for k, v in blocks.items()}


# ---------------------------------------------------------------------------
# Çözüm
# ---------------------------------------------------------------------------

def solve(model: MeshModel, card: dict, *, ccx: Optional[str] = None,
          workdir: Optional[str] = None, plane_stress_element: str = "CPE",
          traction_mode: str = "pressure") -> SolveResult:
    """Kartı CalculiX ile çözer (bkz. modül açıklaması).

    workdir verilirse dosyalar orada kalır (job.inp, job.dat, …); verilmezse
    geçici dizin kullanılır ve silinir.
    """
    validate(model, card)
    exe = str(find_ccx(ccx))
    version = ccx_version(exe)
    dim = model.dim

    if workdir is None:
        tmp = tempfile.TemporaryDirectory(prefix="spine-ccx-")
        wd = Path(tmp.name)
    else:
        tmp = None
        wd = Path(workdir)
        wd.mkdir(parents=True, exist_ok=True)
    try:
        info = write_inp(model, card, wd / "job.inp",
                         plane_stress_element=plane_stress_element,
                         traction_mode=traction_mode)
        t0 = time.perf_counter()
        proc = subprocess.run([exe, "-i", "job"], cwd=wd, capture_output=True,
                              text=True, timeout=CCX_TIMEOUT_S)
        wall = time.perf_counter() - t0
        log = proc.stdout + proc.stderr
        (wd / "ccx.log").write_text(log)
        errors = [ln.strip() for ln in log.splitlines() if "*ERROR" in ln]
        if proc.returncode != 0 or errors:
            raise CalculixError(f"ccx hata verdi (çıkış {proc.returncode}): {errors[:5]}")
        warnings = [ln.strip() for ln in log.splitlines() if "*WARNING" in ln]
        m = re.search(r"number of equations\s+(\d+)", log)
        n_equations = int(m.group(1)) if m else None
        blocks = parse_dat(wd / "job.dat")
    finally:
        if tmp is not None:
            tmp.cleanup()

    for key in ("displacements", "forces", "internal energy", "volume"):
        if key not in blocks:
            raise CalculixError(f".dat'ta '{key}' bloğu yok.")
    n_pts = len(model.points)
    used = used_nodes(model)
    U = np.zeros((n_pts, 3))
    RF = np.zeros((n_pts, 3))
    disp, forc = blocks["displacements"], blocks["forces"]
    if len(disp) != len(used) or len(forc) != len(used):
        raise CalculixError("Okunan düğüm sayısı yazılanla uyuşmuyor.")
    U[disp[:, 0].astype(int) - 1] = disp[:, 1:4]
    RF[forc[:, 0].astype(int) - 1] = forc[:, 1:4]
    u = U[:, :dim].copy()
    rf = RF[:, :dim]

    f = info["f_bridge"]
    reaction = {}
    correction = {}
    seen = np.zeros((n_pts, dim), dtype=np.int64)
    for name, comps in info["constrained"].items():
        nodes = model.set_nodes(name)
        R = np.zeros(dim)
        C = np.zeros(dim)
        for c in comps:
            R[c] = rf[nodes, c].sum() - f[nodes, c].sum()
            C[c] = f[nodes, c].sum()
            seen[nodes, c] += 1
        reaction[name] = R
        correction[name] = C
    mask = seen > 0
    reaction_total = np.array([(rf[:, c] - f[:, c])[mask[:, c]].sum() for c in range(dim)])
    applied_total = f.sum(axis=0)
    scale = max(np.linalg.norm(applied_total), np.linalg.norm(reaction_total), 1e-300)

    meta_warn = []
    shared = int(np.count_nonzero(seen > 1))
    if shared:
        meta_warn.append(f"{shared} kısıtlı derece birden çok kümede; tepkisi her kümede sayıldı.")
    n_orphan = n_pts - len(used)
    if n_orphan:
        meta_warn.append(f"{n_orphan} düğüm hiçbir elemana bağlı değil; u = 0 yazıldı.")
    independence = "full"
    if info["nodal_sets"]:
        independence = ("BAĞIMLI: şu kümelerin yükü köprünün kendi düğüm yüküyle "
                        f"(*CLOAD) verildi, CalculiX basıncı değil: {info['nodal_sets']}")
        meta_warn.append(independence)

    return SolveResult(
        solver=f"calculix-{version}",
        mesh_id=model.mesh_id,
        u=u,
        reaction=reaction,
        energy=float(blocks["internal energy"][:, 1].sum()),
        wall_time_s=wall,
        meta={
            "ccx_version": version,
            "ccx_path": exe,
            "element": info["element"],
            "material_ccx": info["material_ccx"],
            "output_source": f".dat (e13.6, {DAT_SIGNIFICANT_DIGITS} anlamlı basamak)",
            "n_equations": n_equations,
            "n_flipped_elements": info["n_flipped"],
            "element_volume_sum": float(blocks["volume"][:, 1].sum()),
            "energy_u_rf": float(0.5 * np.sum(U * RF)),
            "reaction_total": reaction_total,
            "applied_load_total": applied_total,
            "reaction_load_correction": correction,
            "equilibrium_residual": float(np.linalg.norm(reaction_total + applied_total) / scale),
            "shared_constrained_dofs": shared,
            "orphan_nodes": n_orphan,
            "independence": independence,
            "set_alias": info["set_alias"],
            "ccx_warnings": warnings,
            "warnings": meta_warn,
        },
    )


__all__ = ["solve", "write_inp", "parse_dat", "find_ccx", "ccx_version",
           "vtk_to_ccx_permutation", "to_ccx_connectivity", "consistent_nodal_load",
           "CalculixError", "UnsupportedLoadError", "CCX_MIDSIDE_EDGES", "CCX_FACES"]
