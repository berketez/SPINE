"""
spine_mesh ortak arayüzü (sözleşme) — MeshModel, analiz kartı, çözüm sonucu.

Bu dosya mesh hattı (geometri → mesh → sınır kümeleri) ile hakem köprüleri
(CalculiX, scikit-fem) ve ileride SPINE'ın mesh çekirdeği arasındaki TEK
ortak dildir. Değişikliği ana oturum yapar; ajanlar yalnız okur
(denetim/MESH_PLANI.md §3.3–3.4, §7.5).

Kurallar:
- Birim SI'dır (m, N, Pa, kg, K). Kart birimi açıkça "SI" diye yazar;
  yazmazsa hata. Sessiz birim varsayımı yok.
- Düğüm sırası meshio (VTK) sırasıdır; aşağıdaki kenar tabloları ikinci
  derece elemanların orta düğümlerini tanımlar. Her köprü kendi
  çözücüsünün sırasına kendisi çevirir ve çevirmeyi testle doğrular
  (düz kenarlı mesh'te orta düğüm = kenar ortası).
- Her sınır kümesinin koşulu kartta AÇIKÇA yazılır; "free" de yazılır.
  Kartta olmayan küme, kümede olmayan sınır yüzü/kenarı hatadır.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

# ---------------------------------------------------------------------------
# Eleman türleri ve düğüm sırası (meshio / VTK)
# ---------------------------------------------------------------------------

#: Eleman türü → (boyut, düğüm sayısı)
CELL_TYPES = {
    "triangle": (2, 3),
    "triangle6": (2, 6),
    "tetra": (3, 4),
    "tetra10": (3, 10),
}

#: İkinci derece elemanlarda orta düğüm → bağladığı köşe çifti (VTK sırası).
#: Düz kenarlı mesh'te points[mid] == (points[a] + points[b]) / 2 olmalı.
MIDSIDE_EDGES = {
    "triangle6": {3: (0, 1), 4: (1, 2), 5: (2, 0)},
    "tetra10": {4: (0, 1), 5: (1, 2), 6: (0, 2), 7: (0, 3), 8: (1, 3), 9: (2, 3)},
}

#: Sınır elemanı türü: 2B'de kenar, 3B'de yüz.
FACET_TYPES = {
    "triangle": "line",
    "triangle6": "line3",       # köşe0, köşe1, orta
    "tetra": "triangle",
    "tetra10": "triangle6",
}


@dataclass(frozen=True)
class MeshModel:
    """Çözülmeye hazır mesh.

    Attributes:
        points: (n_düğüm, 3) float64, metre. 2B'de z = 0.
        cells: (n_eleman, k) int64, 0 tabanlı düğüm indisleri, VTK sırası.
        cell_type: CELL_TYPES anahtarlarından biri.
        boundary_sets: sınır kümesi adı → (n_facet, m) int64 sınır elemanı
            bağlantısı (FACET_TYPES[cell_type] türünde). Her sınır kenarı/yüzü
            TAM OLARAK bir kümede bulunur. Yön: 2B'de parça kenarın SOLUNDA
            (dış sınır saat yönünün tersine, delik saat yönünde); 3B'de yüz
            normali dışarı bakar. Küme adı ASCII tanımlayıcı, en çok 60
            karakter (spine_mesh.boundary dayatır).
        mesh_id: points, cells ve boundary_sets'ten SHA-256 özeti (hex).
            Her sonuç hangi mesh'ten çıktığını bununla taşır. Düğüm ve eleman
            SIRASINA bağlıdır: aynı mesh yeniden numaralanırsa kimlik değişir.
        meta: serbest bilgi (kaynak dosya, gmsh sürümü, eleman boyutu …).
    """
    points: np.ndarray
    cells: np.ndarray
    cell_type: str
    boundary_sets: Dict[str, np.ndarray]
    mesh_id: str
    meta: Dict[str, object] = field(default_factory=dict)

    @property
    def dim(self) -> int:
        return CELL_TYPES[self.cell_type][0]

    def set_nodes(self, name: str) -> np.ndarray:
        """Bir sınır kümesinin düğümleri (sıralı, tekrarsız)."""
        return np.unique(self.boundary_sets[name].ravel())


# ---------------------------------------------------------------------------
# Analiz kartı
# ---------------------------------------------------------------------------
#
# Kart düz bir sözlüktür (JSON'a yazılabilir). Örnek:
#
#   {
#     "units": "SI",
#     "analysis": "linear_static",
#     "model": "plane_stress",            # ya da "solid3d"
#     "thickness": 0.002,                 # yalnız plane_stress, metre
#     "material": {"E": 70e9, "nu": 0.33},
#     "boundary": {
#       "sol_kenar": {"type": "fixed"},
#       "alt_kenar": {"type": "symmetry", "normal": [0, 1, 0]},
#       "sag_kenar": {"type": "traction", "t": [1.0e6, 0, 0]},
#       "delik":     {"type": "free"},
#       "ust_kenar": {"type": "displacement", "u": [None, 0.0, None]}
#     },
#     "body_force": [0, 0, 0],            # N/m³, isteğe bağlı
#     "outputs": ["displacement", "reaction", "energy"]
#   }
#
# Koşul türleri:
#   fixed         bütün yer değiştirme bileşenleri 0
#   free          koşul yok (açıkça yazılır)
#   symmetry      kümenin düğümlerinde u·normal = 0 (normal bir eksen olmalı:
#                 [±1,0,0], [0,±1,0], [0,0,±1])
#   displacement  verilen bileşenler sabitlenir (None = serbest bileşen), metre
#   traction      yüzey kuvveti t [Pa] (kuvvet / sınır yüzey alanı).
#                 CalculiX yalnız yüzeye dik basınç alır; teğetsel bileşen
#                 için köprü varsayılan olarak hata verir (bkz. referees).
#                 plane_stress'te sınır yüzey alanı = kenar uzunluğu × kalınlık;
#                 kümeye etkiyen toplam kuvvet = t × alan. Tutarlı (consistent)
#                 düğüm yüküne çevrilir, düğüme toplu yük olarak DEĞİL.

# plane_stress GERÇEK 2B düzlem gerilmedir (σ_zz = 0, kalınlık yalnız çarpan).
# CalculiX'in CPS elemanları bunu içeride 3B kamaya açıp kalınlığa bağlı
# fark üretiyor (ölçüldü, f34f8d8); köprü CPE + dönüştürülmüş malzeme kullanır.
ANALYSES = ("linear_static",)
MODELS = ("plane_stress", "solid3d")
BC_TYPES = ("fixed", "free", "symmetry", "displacement", "traction")


class CardError(ValueError):
    """Analiz kartı ya da kart–mesh uyumsuzluğu."""


def check_card_schema(card: dict) -> None:
    """Kartın YAPISINI denetler (mesh'e bakmadan). Mesh'le uyum, rijit cisim
    ve sınır kapsaması denetimi mesh hattının işidir."""
    if card.get("units") != "SI":
        raise CardError("Kartta units = 'SI' açıkça yazılmalı.")
    if card.get("analysis") not in ANALYSES:
        raise CardError(f"analysis {ANALYSES} içinden olmalı.")
    if card.get("model") not in MODELS:
        raise CardError(f"model {MODELS} içinden olmalı.")
    if card["model"] == "plane_stress":
        t = card.get("thickness")
        if not isinstance(t, (int, float)) or t <= 0:
            raise CardError("plane_stress için pozitif thickness [m] gerekli.")
    mat = card.get("material", {})
    if not (isinstance(mat.get("E"), (int, float)) and mat["E"] > 0
            and isinstance(mat.get("nu"), (int, float)) and -1 < mat["nu"] < 0.5):
        raise CardError("material: E > 0 ve −1 < nu < 0,5 gerekli.")
    bnd = card.get("boundary")
    if not isinstance(bnd, dict) or not bnd:
        raise CardError("boundary sözlüğü boş olamaz; her küme açıkça yazılır.")
    for name, bc in bnd.items():
        if not isinstance(bc, dict):
            raise CardError(f"'{name}': koşul sözlük olmalı, ör. {{'type': 'fixed'}}.")
        kind = bc.get("type")
        if kind not in BC_TYPES:
            raise CardError(f"'{name}': type {BC_TYPES} içinden olmalı.")
        if kind == "symmetry":
            n = bc.get("normal")
            if (not isinstance(n, Sequence) or len(n) != 3
                    or sorted(abs(float(v)) for v in n) != [0.0, 0.0, 1.0]):
                raise CardError(f"'{name}': symmetry normal'i bir eksen olmalı.")
        if kind == "displacement":
            u = bc.get("u")
            if not isinstance(u, Sequence) or len(u) != 3 or all(v is None for v in u):
                raise CardError(f"'{name}': displacement u 3 bileşenli, en az biri dolu.")
        if kind == "traction":
            t = bc.get("t")
            if not isinstance(t, Sequence) or len(t) != 3:
                raise CardError(f"'{name}': traction t 3 bileşenli [Pa].")


# ---------------------------------------------------------------------------
# Çözüm sonucu (bütün çözücüler aynı biçimde döndürür)
# ---------------------------------------------------------------------------

@dataclass
class SolveResult:
    """Bir çözücünün sonucu.

    Attributes:
        solver: "calculix-2.23", "scikit-fem-12.0.2", "spine-…" gibi.
        mesh_id: çözülen MeshModel.mesh_id (eşleşmezse karşılaştırma yapılmaz).
        u: (n_düğüm, dim) float64 yer değiştirme, metre, MeshModel düğüm sırası.
        reaction: sınır kümesi adı → (dim,) toplam mesnet tepkisi [N]
            (fixed / displacement / symmetry kümeleri için).
        energy: şekil değiştirme enerjisi ½uᵀKu [J].
        wall_time_s: çözüm süresi (montaj + çözüm), saniye; ölçülmediyse None.
        meta: çözücü sürümü, ayarlar, uyarılar.
    """
    solver: str
    mesh_id: str
    u: np.ndarray
    reaction: Dict[str, np.ndarray]
    energy: float
    wall_time_s: Optional[float] = None
    meta: Dict[str, object] = field(default_factory=dict)


def relative_difference(a: SolveResult, b: SolveResult) -> Dict[str, float]:
    """İki sonucun bağıl farkları (aynı mesh şart)."""
    if a.mesh_id != b.mesh_id:
        raise ValueError("Farklı mesh'lerin sonuçları düğüm düğüm karşılaştırılamaz.")
    du = np.linalg.norm(a.u - b.u) / max(np.linalg.norm(b.u), 1e-300)
    de = abs(a.energy - b.energy) / max(abs(b.energy), 1e-300)
    return {"u_l2": float(du), "energy": float(de)}


__all__: List[str] = [
    "CELL_TYPES", "MIDSIDE_EDGES", "FACET_TYPES", "MeshModel",
    "ANALYSES", "MODELS", "BC_TYPES", "CardError", "check_card_schema",
    "SolveResult", "relative_difference",
]
