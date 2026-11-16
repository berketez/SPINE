"""
Mesh hattının sayısal sabitleri — eşikler ve toleranslar TEK yerde.

Her sabitin yanında kaynağı yazılıdır:
    [ölçüm]  bu makinede gmsh ile ölçüldü
    [kaynak] gmsh'in kendi ayarından okundu
    [seçim]  bizim kararımız; gerekçesi yanında, fizik değil pratik kural

Öbür modüller bu değerleri buradan içe aktarır; hiçbir modül aynı sayıyı
ikinci kez yazmaz.
"""

from __future__ import annotations

import re

# ---------------------------------------------------------------------------
# Birim
# ---------------------------------------------------------------------------

#: Kullanıcının beyan edebileceği STEP birimleri → metreye çarpan.
UNIT_FACTORS = {"mm": 1.0e-3, "m": 1.0}

#: STEP başlığında tanıdığımız uzunluk birimleri → metreye çarpan.
#: (Başlık yalnız beyanla KARŞILAŞTIRMAK için okunur.)
HEADER_UNIT_FACTORS = {"mm": 1.0e-3, "cm": 1.0e-2, "m": 1.0, "inch": 0.0254}

#: OpenCASCADE'in hedef birim adları → metreye çarpan (Geometry.OCCTargetUnit).
OCC_TARGET_UNITS = {"MM": 1.0e-3, "M": 1.0, "KM": 1.0e3}

# ---------------------------------------------------------------------------
# Geometri sorguları ve seçiciler
# ---------------------------------------------------------------------------

#: [ölçüm] gmsh/OCC `getBoundingBox` kutuyu her yönde 1e-7 model birimi
#: şişirir (0,1 m'lik blok −1e-7 … 0,1000001 döndü). Kutu karşılaştırmaları
#: bu payı hesaba katar.
OCC_BBOX_PAD = 1.0e-7

#: [seçim] Seçicilerin konum toleransı, parça köşegenine oranla.
SELECT_RTOL = 1.0e-6

#: [seçim] "Düz" ya da "sabit yarıçaplı" sayma toleransı: eğrilik × köşegen
#: (düzlük) ve yarıçapın örnek noktalar arasındaki bağıl oynaması.
CURVATURE_RTOL = 1.0e-6

#: [seçim] Silindir seçicisinde istenen yarıçapla bulunan yarıçapın bağıl
#: farkı için varsayılan pay (‰1: "6 mm'lik delik" 5,994–6,006 mm'yi tutar).
RADIUS_RTOL = 1.0e-3

#: [seçim] Normal yönü seçicisinin varsayılan açı payı (derece).
NORMAL_TOL_DEG = 1.0

#: [seçim] Dış normalin yönünü bulmak için yüzeyden içeri/dışarı atılan
#: adım, parça köşegenine oranla. OCC'nin 1e-7'lik payından büyük, ince
#: cidardan küçük olmalı.
NORMAL_PROBE_RTOL = 1.0e-4

#: Sınır kümesi adları ASCII tanımlayıcı olmalı: aynı ad analiz kartına ve
#: CalculiX girdisine (yalnız ASCII küme adı kabul eder) yazılır.
SET_NAME_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,59}$")

# ---------------------------------------------------------------------------
# Mesh boyutu ve sıklaştırma
# ---------------------------------------------------------------------------

#: [seçim] Delik / çentik dibi / köşe yuvarlatması üzerindeki eleman boyutu,
#: küresel boyuta oranla.
REFINE_RATIO = 1.0 / 3.0

#: [seçim] Sıklaştırma, eğri sınırdan (yarıçap × bu sayı) uzaklıkta küresel
#: boyuta döner. Dairesel delikte gerilme yığılması delik kenarından birkaç
#: yarıçap içinde söner (Kirsch çözümü: sapma (r/ρ)² ile azalır).
REFINE_REACH_RADII = 2.0

#: [seçim] Kaba mesh'te bile bir tam çemberin bölüneceği en az parça sayısı
#: (gmsh `Mesh.MeshSizeFromCurvature`). 0 → kapalı.
ELEMENTS_PER_CIRCLE = 12

#: Uzaklık alanı için yüzey başına örnekleme sayısı (gmsh Distance.Sampling).
DISTANCE_SAMPLING = 40

# ---------------------------------------------------------------------------
# Mesh kalitesi
# ---------------------------------------------------------------------------
#
# Kalite ölçüsü: köşe düğümlerinden kurulan düz elemanın yarıçap oranı
#   üçgen: 2·r_iç / r_çevrel,  dörtyüzlü: 3·r_iç / r_çevrel
# Eşkenar elemanda 1, yassılaştıkça 0'a iner.

#: [seçim] Bunun altı HATA. 0,1'in altındaki eleman fiilen yozdur (iğne ya
#: da pul); rijitlik matrisinin koşul sayısını ve gerilme doğruluğunu tek
#: başına bozar, sonuca güvenilmez.
QUALITY_ERROR = 0.1

#: [kaynak] Bunun altı UYARI. gmsh'in kendi iyileştiricisinin eşiği
#: (`Mesh.OptimizeThreshold` = 0,3; bu makinede okundu). Sağlıklı bir
#: dörtyüzlü mesh'te en kötü eleman bu bölgeye düşebilir (plan probunda
#: 0,28), o yüzden hata değil uyarı.
QUALITY_WARN = 0.3

#: [seçim] Jacobian determinantı bunun altına inen eleman ters dönmüştür
#: (hata). Karşılaştırma, elemanın düz hâlinin determinantına oranla yapılır.
MIN_JACOBIAN_RATIO = 0.0

#: [seçim] 2B mesh'te düğümlerin z = 0 düzleminden sapma payı (köşegene oranla).
PLANAR_RTOL = 1.0e-12

# ---------------------------------------------------------------------------
# Kart denetimi
# ---------------------------------------------------------------------------

#: [seçim] Rijit cisim denetiminde "sıfır" sayılan tekil değer, en büyük
#: tekil değere oranla. Koordinatlar parça merkezine çekilip boyutla
#: ölçeklendiği için gerçek bir kısıtın katkısı ≳ (kısıtlı bölge boyu /
#: parça boyu) mertebesindedir; 1e-10 yuvarlama gürültüsünün (~1e-16)
#: üstünde, her gerçekçi kısıtın altındadır.
RIGID_RANK_RTOL = 1.0e-10

# ---------------------------------------------------------------------------
# Mesh kimliği
# ---------------------------------------------------------------------------

#: Kimlik tanımının sürümü; tanım değişirse bu etiket değişir, eski
#: kimliklerle karışmaz.
MESH_ID_SCHEMA = "spine-mesh-id-v1"
