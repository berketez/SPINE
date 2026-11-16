"""T0 tavan testi — bütün sayısal sabitler tek yerde.

Kaynak: onkayit/T0_tavan_testi.md (commit 88c37c2). Buradaki ön kayıtlı değerler
koşudan sonra değiştirilmez; bütçeye göre ayarlanan her şey RAPOR.md'de SAPMA olarak yazılır.
Birimler: mm, N, MPa (N/mm²). Kuvvet birim kalınlık başına N.
"""

# --- Ön kayıt §2: malzeme ve vaka (SENT çekme; Miehe ve ark. 2010, değerler ezberden) ---
E_MODUL = 210.0e3          # MPa
POISSON = 0.3
G_C = 2.7                  # N/mm
ELL = 0.015                # mm
KENAR = 1.0                # mm (kare)
CENTIK_UCU_X = 0.5         # çentik sol kenardan ortaya
CENTIK_Y = 0.5

# --- Ön kayıt §3: tarama ---
H_BOLU_ELL = 0.5           # ana vaka
K_RES_ANA = 1.0e-6
K_RES_EK = 1.0e-4

# --- Ön kayıt §6: toleranslar ---
TOL_DOGRUSAL = 1.0e-8      # göreli rezidü, ön koşullu norm (‖r‖_{M⁻¹} / ‖b‖_{M⁻¹})
TOL_KADEMELI = 1.0e-4      # ardışık d değişiminin sonsuz normu
TOL_TEPE_YUK = 0.005       # yöntemler arası tepe yükü farkı

# --- Ön kayıt §5: kehanet ailesi ---
KEHANET_K = (4, 8, 16, 32)
KEHANET_ACI = (0.0, 0.10, 0.30)   # açısal hata: sin(θ); θ = bozuk sütunun kesin alt uzaya açısı
KEHANET_TOHUM = 20261116

# --- Ön kayıt §7: kapı eşikleri ---
G1_ESIK_FU = 0.5
G2_ESIK = 1.5
G3_ESIK_N = 1.0e3
G3_GPU_SAAT = (1.0, 10.0, 42.0)

# --- Uygulama seçimleri (ön kayıtta serbest bırakılanlar; RAPOR.md §2'de gerekçeli) ---
MAKS_DIS_ITER = 20000      # tek yük adımında kademeli iterasyon tavanı (aşılırsa koşu geçersiz)
MAKS_PCG = 2000
HASAR_ESIGI_BILESEN = 0.9  # spektrum gözleminde "çatlak" eşiği (ön kayıt §7)
