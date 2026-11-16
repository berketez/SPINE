# T0 tavan testi — rapor (u-adımında yoğun Z ile deflasyon ailesi)

**Tarih:** 2026-11-16 · **Ön kayıt:** `onkayit/T0_tavan_testi.md` (commit 88c37c2; değiştirilmedi) ·
**Kod:** `prototip/t0_tavan/` · **Ham veri:** `~/SPINE-calisma/veri/t0/` · **Koşuların toplam duvar saati:** 28,7 dk (bütçe 45 dk).

İşaretler: ölçüm = doğrudan sayaçtan; **[hesap]** = ölçümlerden türetilmiş; **[tahmin]** = ölçülmemiş öngörü;
"ezberden" = kaynağı bu oturumda açılmadı.

## 1. Sade özet (Berke için)

- **G1 (profil): GEÇTİ.** En iyi klasik yığınla (B* = B3) toplam sürenin %69,8'i u-adımının doğrusal çözümü (eşik %50).
  Yani u-çözümünü hızlandırmak ilke olarak değerdi.
- **G2 (öğrenilebilir pay): KALDI.** %30 bozulmuş kehanet, en iyi k (= 4), gerçekçi maliyetle B*'dan **daha yavaş**:
  B* ÷ kehanet = **0,60×** [hesap] (%95 aralık 0,51–0,68; eşik 1,5×). Kusursuz Z bedava verilse bile 0,84×;
  kehanet B*'ın geri dönüşüm vektörleriyle birleştirilse bile en iyi koşul 1,27× (ideal açı, ideal maliyet).
- **G3 (başa baş): KALDI.** Sorgu başına kazanç negatif (−22,6 s) → N* = ∞ (1, 10 ve 42 GPU-saatin hepsinde).
- **Hüküm:** Ön kayıtlı ölçüte göre "u-adımında yoğun Z ile deflasyon" ailesi **bu vakada ölür.**
- **Neden:** rijit cisim modu + bağlantı gücü süzgeçli AMG, çatlağın ürettiği küçük özdeğerleri zaten yok ediyor
  (ön koşullu operatörde aykırı küçük özdeğer yok: en küçük 0,20–0,40, 32.'si 0,47). Geriye kalan kazancı da
  öğrenmesiz "önceki çözümleri geri dönüştür" (B3) topluyor: PCG iterasyonu 7,0 → 2,8.
- **Hükmün sınırı:** tek vaka (2B SENT, 41 886 serbestlik derecesi, hibrit AT2, tek düz çatlak), yüklü bir makinede.
  Seyrek/yerel Z, öğrenilmiş AMG, dış iterasyonun hızlandırılması ve başlangıç tahmini bu testle ölmedi. 3B, dallanan
  çatlak ve çok daha büyük ağ ölçülmedi.

## 2. Problem, vaka ve doğruluk kontrolleri

**Formülasyon (ön kayıt §2):** AT2, hibrit. u-adımı: bütün rijitlik g(d) = (1−d)² + k_res ile bozunur; g, P1 elemanda
tam integralle ortalanır. d-adımı: (G_c/ℓ + 2H) d − G_c ℓ ∇²d = 2H; H = max ψ⁺ (Miehe spektral ayrışımı, düzlem şekil
değiştirme), yalnız kabul edilen yük adımında güncellenir. Kademeli döngü ‖Δd‖∞ ≤ 1e-4. İkisi de doğrusal SPD.

**Gerçekte koşulan vaka:**

| Nicelik | Değer |
|---|---|
| Geometri | 1 mm × 1 mm; çentik sol kenardan (0,5; 0,5)'e, çift düğümlü yarık |
| Malzeme | E = 210 GPa, ν = 0,3, G_c = 2,7 N/mm, ℓ = 0,015 mm; k_res = 1e-6 (ana), 1e-4 (ek) |
| Sınır koşulu | alt kenar tam tutulu; üst kenarda u_y = ū, u_x serbest |
| Mesh | gmsh Frontal-Delaunay, **bütün alanda** hedef h = ℓ/2 = 0,0075 mm; çatlak bandında kenar ort. 0,00748, en uzun 0,0102 mm |
| Boyut | 20 943 düğüm, 41 214 P1 üçgen; u: 41 886 serbestlik derecesi (405'i sabit), d: 20 943 |
| Yük programı | 63 adım: 8 × 5e-4 (→ 4,0e-3), 50 × 5e-5 (→ 6,5e-3), 5 × 2,5e-4 (→ 7,75e-3 mm) |
| Kademeli iterasyon | toplam 674; kırılma adımında (ū = 6,05e-3) 250; bütün yöntemlerde aynı |

Adım seçiminin gerekçesi: tepe çevresinde Δū = 5e-5 mm tepe yükünü ~%0,3 çözünürlükle verir (son iki adım farkı
737,06 → 739,49 N); tepe sonrası 15 adım tam kopmuş hâli kapsar. Kaba ön adımlar bütçe için.

**Birim testleri** (`test_t0.py`, 12 test, hepsi geçti, ~1 s): montajın scikit-fem ile eşitliği (K(d), A_d(H), sağ taraf;
göreli fark < 1e-9); kısıtlı hızlı yolun açık elemeyle eşitliği ve tepki kuvveti; u-adımı yama testi (doğrusal alan
1e-12'ye) ve üretilmiş çözümle ikinci mertebe yakınsama; ψ⁺'nın özdeğer tanımıyla eşitliği, saf çekme/bası; d-adımı
düzgün H analitik çözümü ve cosh profiliyle ikinci mertebe yakınsama; deflasyonlu PCG doğruluğu; bozma açısının tam
tutması; V döngüsünün doğrusal ve simetrik olması, M⁻¹K özçiftlerinin rezidüsü; B1/B2/B3 aynı çözüm ve durma ölçütü;
küçük SENT'te B1 ile B2'nin aynı eğrisi.

**Kuvvet–yer değiştirme eğrisi:** tepe yükü **739,49 N** (birim kalınlık), ū = 6,00e-3 mm; bir sonraki adımda 2,52 N
(ani kırılma), son adımda 1,31 N. Çatlak düz ve yatay; d > 0,9 düğümleri y ∈ [0,500; 0,5075], x ∈ [0,49; 1,0]. x > 0,6
için en büyük d çentik çizgisinin bir eleman sırası üstünde (y ≈ 0,5065). d > 0,5 bandı ≈ 0,020 mm.
Literatürle (Miehe 2010, ezberden: ℓ = 0,015 için tepe ≈ 0,7 kN, ū ≈ 5,5–6e-3 mm, düz yatay çatlak) **yön gösterici**
düzeyde uyumlu; bağımsız bir kodla çapraz doğrulama yapılmadı.

**Fiziksel eşdeğerlik (ön kayıt §6):** 9 ana koşunun tepe yükleri arasındaki en büyük göreli fark 4,6e-8 (eşik 5e-3);
bütün eğri boyunca max|ΔF|/F_tepe ≤ 1,9e-6; kademeli iterasyon sayıları adım adım aynı. Kıyas dışı kalan koşu yok.

## 3. B1 / B2 / B3 ve B* seçimi

Ana mesh, k_res = 1e-6, d-adımı bütün yığınlarda aynı (Jacobi ön koşullu PCG, sıcak başlangıç; küçük meshte LU'dan
8×, AMG'den 5× hızlı ölçüldü). Süreler saniye. "norm" = toplam ÷ montaj_u [hesap]: montaj bütün koşularda aynı iş
olduğu için makine yükündeki kaymayı ayıklayan kaba bir normalleştirme.

| Koşu | Yığın | Toplam | u-kurulum | u-çözüm | PCG it. | norm |
|---|---|---|---|---|---|---|
| ana_b1_1 | **B1** SuperLU, sıralama yeniden kullanılıyor | 142,47 | — | 133,80 | — | 70,8 |
| ana_b2_1 / _2 | **B2** SA-AMG (symmetric θ = 0,08) + PCG | 55,78 / 49,80 | 4,95 / 3,76 | 44,26 / 40,05 | 4708 | 29,2 / 30,0 |
| ana_b2evo_1 | B2, evolution (ε = 2) | 51,91 | 9,36 | 37,34 | 4825 | 36,4 |
| ana_b3m4_1 / _2 | **B3** = B2 + son 4 çözümle deflasyon | **38,04 / 31,08** | 4,96 / 3,71 | 26,35 / 21,86 | 1899 | 20,4 / 20,9 |
| ana_b3m8_1 | B3, son 8 çözüm | 27,57 | 3,45 | 19,33 | 1585 | 21,4 |
| ana_b1p12_1 | ek (ön kayıtta yok): bayat LU ön koşullu PCG | 33,15 | 6,63 | 21,03 | 3693 | 22,1 |

**B* = B3 (m = 4)**, ortalama 34,56 s. B3 (m = 8) ham sürede daha kısa ama daha hafif makine yükünde koştu;
normalleştirilince fark %2–5, gürültünün içinde. B* ÷ B2 = 1,53 (ham), 1,43 (norm).

**B2 nasıl ayarlandı** (zayıf taban tavanı şişirmesin diye):
- Yakın-sıfır uzayı: 3 rijit cisim modu, 2×2 blok yapısı. Modlar olmadan PCG iterasyonu 123 → 185 (17 anlık durum toplamı).
- Bağlantı gücü, 17 anlık durumda taze hiyerarşi + sıcak PCG (toplam iterasyon / çözüm ms / kurulum ms):
  symmetric θ = 0: 207 / 1703 / 1393; θ = 0,02: 137 / 1263 / 1587; **θ = 0,08: 123 / 1184 / 1706**; evolution ε = 2:
  125 / 1170 / 4666; ε = 4: 131 / 1263 / 4423; süzgeçsiz: 207 / 1836 / 1795. Seçilen: symmetric θ = 0,08
  (evolution aynı iterasyonu 2,7× pahalı kurulumla veriyor; uçtan uca da doğrulandı).
- Blok Gauss–Seidel, enerji düzgünleştirme, aday iyileştirme: iterasyon 122–131, fark ölçüm gürültüsü içinde.
- Sıcak başlangıç: önceki kademeli iterasyonun çözümü; yeni yük adımında ū oranıyla ölçeklenir. Soğuk 217 → sıcak 123 iterasyon.
- Hiyerarşi yeniden kullanımı (küçük mesh, gölge çözücüler; u-kurulum + u-çözüm s): her çözümde yeniden kur 21,7;
  τ = 0,05: 11,0; **τ = 0,2: 9,4**; τ = 0,5: 11,6; hiç yenileme: 39,3; τ = 0,5 + iterasyon tetiği: 9,6.
  Seçilen τ = 0,2 (max|d − d_kurulum| > 0,2 olunca yeniden kur); ana meshte 674 çözümde 49 kurulum.
- B3'te m (küçük mesh, aynı ölçü): m = 2: 7,2; **m = 4: 6,0**; m = 8: 5,9; m = 16: 6,6.

**B1 notu:** scipy SuperLU sembolik çarpanlamayı dışarı vermiyor; yeniden kullanılabilen tek parça dolgu azaltan
sıralama (küçük meshte u-çözüm 10,29 → 8,34 s). CHOLMOD yok. Süpernodal Cholesky B1'i hızlandırırdı [tahmin, ölçülmedi];
B1 B*'ı geçerse G2 daha da düşer, hüküm değişmez.

## 4. G1 — profil (B* = B3, iki koşunun ortalaması)

| Kalem | Süre [s] | Pay |
|---|---|---|
| u montajı (K, b) | 1,67 | %4,8 |
| AMG kurulumu (49 kez) | 4,34 | %12,5 |
| **u doğrusal çözümü** (deflasyon kurulumu + PCG) | **24,11** | **%69,8** |
| ψ⁺ ve tarihçe | 0,75 | %2,2 |
| d montajı | 0,43 | %1,2 |
| d çözümü | 3,19 | %9,2 |
| diğer | 0,08 | %0,2 |
| **Toplam** | **34,56** | |

Dış (kademeli) iterasyon: 674. **f_u = 0,698** (koşular 0,693 ve 0,703; kehanet koşusunda 0,697). Eşik 0,5 → **GEÇTİ.**
AMG kurulumu da sayılırsa 0,823. Amdahl sınırı (u-çözümü bedava olsa) 3,31× [hesap].
Isınma ayrılmadı: ilk AMG kurulumu 0,14–0,33 s (pyamg içe aktarımı dahil; ortanca 0,07–0,09 s), ilk çözüm 0,09–0,15 s;
toplamın ~%1'i.

## 5. G2 — öğrenilebilir pay

**Nasıl ölçüldü:** B3 koşusunun içinde, 26 temsilci kademeli iterasyonda (kırılma öncesi adım başı 3, kırılma öncesi
adım içi 12, kırılma adımı 7, kırılma sonrası 4) koşunun o andaki K, b, ön koşullayıcı M, sıcak başlangıç ve eşiğiyle:
düz PCG (B2 eşdeğeri), B3 ve kehanet çözümleri art arda, her biri 2 kez (en küçüğü). Z_k yalnız K ve M'den üretildi
(b ve çözüm hiç kullanılmadı). İki kaynak: **"onk"** = M⁻¹K'nın en küçük özvektörleri, **"ham"** = ham K'nınkiler.
Bozma: Z̃ = orth(Z cos θ + R sin θ), sin θ = 0,10 ve 0,30. Uçtan uca süre [hesap]:
T_v = T_B* − T_B*,u + Σ_katman T_B*,u,katman · (Σ t_v / Σ t_B*). Kestirici sınaması: aynı formül düz PCG için
B2/B* = 1,514 veriyor; ölçülen 1,527.

**Tablo: B* ÷ kehanet** (> 1 kehanet hızlı). Her hücre: ideal maliyet / gerçekçi maliyet (ortalama PCG iterasyonu).
Karşılaştırma için anlık durum ortalaması: düz PCG 6,4, B* 2,3 iterasyon.

Kaynak "onk" (ön koşullu operatör):

| k | ideal açı | %10 açı | %30 açı |
|---|---|---|---|
| 4 | 0,783 / 0,713 (5,0) | 0,691 / 0,627 (6,0) | 0,667 / 0,604 (6,3) |
| 8 | 0,827 / 0,697 (4,7) | 0,696 / 0,597 (6,0) | 0,671 / 0,583 (6,3) |
| 16 | 0,836 / 0,662 (4,6) | 0,710 / 0,580 (5,8) | 0,671 / 0,555 (6,3) |
| 32 | 0,841 / 0,563 (4,5) | 0,717 / 0,507 (5,7) | 0,674 / 0,484 (6,3) |

Kaynak "ham" (ham K):

| k | ideal açı | %10 açı | %30 açı |
|---|---|---|---|
| 4 | 0,685 / 0,626 (6,1) | 0,663 / 0,608 (6,4) | 0,660 / **0,605** (6,4) |
| 8 | 0,702 / 0,617 (5,9) | 0,663 / 0,577 (6,4) | 0,663 / 0,581 (6,4) |
| 16 | 0,742 / 0,606 (5,4) | 0,663 / 0,549 (6,4) | 0,663 / 0,553 (6,4) |
| 32 | 0,762 / 0,535 (5,2) | 0,671 / 0,480 (6,3) | 0,663 / 0,479 (6,4) |

**G2 (ön kayıtlı tanım: %30 açı, en iyi k, gerçekçi maliyet) = 0,605×** (k = 4; "ham" 0,605 ile "onk" 0,604 ayırt
edilemez). Anlık durumlar üzerinden özyükleme aralığı %95: 0,509–0,676. Eşik 1,5× → **KALDI.**

Yalnız bilgi:
- %10 açı, gerçekçi: 0,627×. İdeal açı, gerçekçi: 0,713×. İdeal açı + ideal maliyet: 0,841× (k = 32).
- **Kehanet ÷ B2** (yalnız AMG'ye karşı tavan): ideal açı + ideal maliyet 1,27×; ideal açı gerçekçi 1,08×; %30 gerçekçi 0,92× [hesap].
- Bozulma: %10 açısal hatada iterasyon 4,5–5,0'dan 5,7–6,0'a çıkıyor; %30'da 6,3 ile düz PCG'nin 6,4'üne eşit.
  Yani bozuk Z'nin kazancı sıfır, maliyeti artı.
- Deflasyon kurulumu (QR + KZ + ZᵀKZ): k = 4: 3,7 ms; 8: 6,9; 16: 13,1; 32: 27,1 ms. Düz PCG çözümü ort. 55,6 ms, B* 29,7 ms.

Ek ölçümler (ön kayıtta yok; aileye lehte ya da bağlam için, kapıya girmedi):

| Ek | Sonuç |
|---|---|
| Kehanet Z + B*'ın geri dönüşüm vektörleri ("onk+gd"), k = 4 | ideal açı: 1,221 / 0,962; %30: 1,129 / 0,893 |
| Aynısı, en iyi ideal/ideal (k = 16–32) | 1,269× — ailenin bu vakada ölçülen en yüksek sayısı |
| Klasik alt cisim rijit modları ile deflasyon (d > 0,9 bileşenleri, k = 3–6) | süre B*'ın 2,0–3,0 katı; düz PCG'ye göre kazanç yok |
| Ham Z (k = 32) + Jacobi ön koşullu PCG (AMG'siz) | 88 iterasyon; süre B*'ın 4,2 katı (6 anlık durum) |

**Ek vaka k_res = 1e-4** (ön kayıt §3; 15 anlık durum): tepe 739,64 N, 689 dış iterasyon; B* = B3 29,76 s (31,70 / 27,82),
B2 48,83 s; f_u = 0,693; **G2 = 0,582×** (aralık 0,460–0,686); kehanet + geri dönüşüm ideal/ideal 1,227×; kehanet ÷ B2
ideal/ideal 1,27×. Hüküm aynı.

## 6. G3 — başa baş

Sorgu başına kazanç = T_B* − T_kehanet(%30, gerçekçi) = 34,56 − 57,15 = **−22,6 s** [hesap]. Kazanç negatif olduğu için:

| Eğitim varsayımı | N* (veri süresi 0 sayılsa bile) |
|---|---|
| 1 GPU-saat | ∞ |
| 10 GPU-saat | ∞ |
| 42 GPU-saat | ∞ |

Eşik "10 GPU-saatte N* > 10³ → ölür" → **KALDI.** Duyarlılık [hesap]: ölçülen en lehte sayı (1,269×, ideal açı + ideal
maliyet + geri dönüşüm; öğrenilmiş bir Z'nin ulaşamayacağı koşul) alınsa kazanç 7,3 s/sorgu, N* = 491 / 4 914 / 20 640;
10 GPU-saatte yine > 10³. (1 GPU-saat = 1 duvar saati sayıldı.)

## 7. Spektrum gözlemi (yön gösterici)

| Durum | M⁻¹K: en küçük 3 … 32. | Ham K: en küçük 3 | d ≤ 0,9 bağlı bileşen |
|---|---|---|---|
| Adım 3 (hasarsıza yakın) | 0,263 0,322 0,405 … 0,473 | 5,31 49,4 84,6 | 1 |
| Adım 47 (tepe), it 10 | 0,222 0,246 0,379 … 0,470 | 4,78 45,9 81,3 | 1 |
| Kırılma adımı, it 46 | 0,203 0,231 0,391 … 0,476 | 4,46 43,8 80,0 | 1 |
| Kırılma adımı, it 226 | 0,302 0,364 0,400 … 0,471 | 1,19 30,9 73,5 | 1 |
| Adım 50 (kopmuş) | 0,400 0,401 0,406 … 0,474 | **0,0165** 26,1 68,0 | 2 |
| Adım 58 (kopmuş), k_res = 1e-4 | 0,401 0,402 0,406 … 0,474 | **0,073** 26,2 68,4 | 2 |

- **Ham K'da evet:** kopmadan sonra tek bir küçük özdeğer beliriyor (0,0165; bir sonraki 26). Özvektörü ayrılan
  parçaların rijit cisim modu uzayında (açının sinüsü 0,08) ve k_res ile ölçekleniyor (1e-6 → 0,011–0,017; 1e-4 → 0,073).
  Kırılma sürerken en küçük özdeğer yavaşça düşüyor (5,3 → 1,2); aykırı değil.
- **Ön koşullu operatörde hayır:** M⁻¹K'nın en küçük özdeğerleri hep 0,20–0,40, 32.'si 0,46–0,48; küçük özvektörler
  rijit mod uzayında değil (sinüs 0,5–1,0). AMG bu modları zaten taşıyor; deflasyona kalan boşluk [0,2; 0,47] arası,
  o da 6,4 iterasyonu ancak 4,5'e indiriyor.
- Tek çatlak, tek kopma: "çatlak dallandıkça gereken k büyür" sorusu bu vakayla sınanmadı. M⁻¹K'nın üst ucu ölçülmedi.

## 8. Sapmalar, doğrulayamadıklarım, ham veri

**SAPMALAR**

1. **Kehanet her dış iterasyonda üretilmedi** (ön kayıt §5'teki yedek yol). M⁻¹K'nın 32 özçifti anlık durum başına
   ort. 6,0 s tuttu; 674 iterasyonda ~67 dk olurdu [hesap]. 26 temsilci iterasyon ölçüldü, uçtan uca G2 katmanlı oran
   kestiricisiyle hesaplandı [hesap]. "Kırılma öncesi adım başı" katmanında yalnız 3, "kırılma sonrası"nda 4 durum var.
2. **Mesh:** bant yerine bütün alan h = ℓ/2 (bütçenin kaldırdığı en büyük ağ; yinelemeli yöntemlere ve aileye lehte).
   h gmsh'in hedef boyutu; bantta ortalama kenar 0,00748 ama en uzun kenar 0,0102 > ℓ/2. "h ≤ ℓ/2" en uzun kenar anlamında sağlanmıyor.
3. **Montaj scikit-fem çağrısıyla değil**, önceden hesaplanmış eleman matrisleriyle (K.data = S·g; taban hızlı olsun diye).
   scikit-fem ile eşitliği testli. Mesh `spine_mesh` yerine doğrudan gmsh ile (çift düğümlü yarık için).
4. **Durma eşiğinin paydası** (bᵀM⁻¹b) her çözümde değil, yük adımı ve hiyerarşi değiştiğinde yeniden hesaplandı.
   Etkisi ayrıca ölçülmedi; dolaylı kanıt: bütün yöntemlerin eğrileri 2e-6 içinde aynı.
5. **Açısal hata tanımı** ön kayıtta açık değildi: Öklid iç çarpımında sin θ; her bozuk sütun kesin alt uzaya tam θ açı
   yapar; R sabit serbestlik derecelerinde sıfır. Enerji normunda tanım başka sonuç verebilir (ölçülmedi).
6. **İdeal maliyet tanımı:** t_ideal = t_düzPCG · (n_kehanet + 1)/(n_düzPCG + 1) [hesap]; deflasyonun bütün işlemleri bedava.
7. **Ek ölçümler** (ön kayıtta yok): bayat LU ön koşullu PCG; kehanet + geri dönüşüm birleşimi; alt cisim rijit modu
   deflasyonu; ham Z + Jacobi; küçük mesh (6 544 serbestlik derecesi) kalibrasyon ve politika ayarı için ek değişken.
8. **Tekrar:** B2 ve B3 ikişer kez; B1, B2-evolution, B3 (m = 8) ve bayat LU ana meshte **birer kez** (B1'in u-çözüm
   süresi küçük meshte 4 koşuda 7,8–8,5 s). Anlık durum süreleri 2 tekrarın en küçüğü. Isınma ayrılmadı (§4).
9. **Makine yükü:** koşular sırasında başka süreçler çalışıyordu (yük ortalaması 5–16; 14 çekirdek) ve koşular `nice 10`
   ile yürüdü. Aynı işin süresi koşudan koşuya %10–20 oynadı (montaj_u 1,29–2,01 s). Kapı sayıları oranlara ve art arda
   ölçümlere dayanıyor; mutlak saniyeler ±%20 belirsiz. G3'teki saniye cinsinden kazanç bu belirsizliği taşır; işareti değişmez.
10. **Tohum:** kehanet ve bozma tohumlu. pyamg'nin spektral yarıçap kestirimi global rastgele üreteç kullanıyor; ana
    koşularda tohumlanmamıştı (aynı yöntemin iki koşusu arasında eğri farkı 3,8e-8), k_res = 1e-4 koşularında tohumlandı.
11. **Bütçe defteri:** küçük meshteki ilk gölge taraması (192 s) sınırsız bir ayar yüzünden uzadı; sonuçları saklı
    (`golge_kucuk_golge1_ilk_kosu_sinirsiz.txt`), ikinci koşu gölge başına 12 s sınırla. Defterde ikisi de var.
    Birim testleri ve okuma/analiz betikleri (her biri saniyeler) defterde yok.
12. **Tek iş parçacığı** (VECLIB/OMP = 1) bütün yöntemlerde.

**Doğrulayamadıklarım**

- Literatür değerleri (Miehe 2010 tepe yükü, Ambati 2015 hibrit tanımı, Saad ve ark. deflasyonlu CG) ezberden.
  Hibrit formülasyonun "ψ⁺ < ψ⁻ ise d = 0" kısıtı uygulanmadı (ön kayıtta yok; çekme vakasında etkisiz olması beklenir [tahmin]).
- Tam faz-alanı koşusu bağımsız bir kodla karşılaştırılmadı; doğruluk birim testlerine ve literatürle kaba uyuma dayanıyor.
- Ölçek: yalnız 6,5 bin ve 42 bin serbestlik derecesi koşuldu. Daha büyük ağda, 3B'de, dallanan/çoklu çatlakta ve
  çekme–bası ayrışmalı (doğrusal olmayan u-adımı) formülasyonlarda sonucun sürüp sürmediği ölçülmedi.
- B1'in CHOLMOD'lu hâli, GCRO-DR türü Krylov geri dönüşümü ve hiyerarşinin kısmi yenilenmesi (P sabit, Galerkin
  yeniden) denenmedi. Hepsi tabanı güçlendirir, G2'yi düşürür.
- Kehanet daha seyrek hiyerarşi yenilemesiyle eşleştirilmedi. Üst sınır [hesap]: AMG kurulumu tamamen bedava olsa
  bile çarpan en çok 1/(1 − 0,125) = 1,14; en lehte ideal/ideal sayı 1,27 × 1,14 = 1,45 < 1,5.
- Durma ölçütü rezidüye dayalı; çözüm hatası ayrıca sınırlandırılmadı. Anlık durumlarda LU çözümüne göre en büyük
  göreli fark 1,6e-6 (seçilen AMG ayarında); zayıf ayarlarda (θ = 0) 5e-4'e çıktı.

**Ham veri** (`~/SPINE-calisma/veri/t0/`)

- `butce.csv` — her koşunun duvar saati. `mesh_duzgun.npz`, `mesh_kucuk.npz`.
- `kosu_<etiket>.json/.npz` — süre dağılımı, eğri, iterasyon günlüğü (ana: `ana_b1_1`, `ana_b2_1/2`, `ana_b2evo_1`,
  `ana_b3m4_1/2`, `ana_b3m8_1`, `ana_b1p12_1`, `ana_keh`; ek: `kres4_*`; kalibrasyon: `kalib_kucuk_*`).
- `egri_ana_b3m4_1.csv` — kuvvet–yer değiştirme eğrisi.
- `anlik_ana_b1_1.npz`, `ayar_amg_ana_1/2.json` — AMG ayarı. `golge_kucuk_golge1.json` (+ `…_ilk_kosu_sinirsiz.txt`).
- `kehanet_ana_keh_{olcum,anlik}.csv`, `kehanet_ana_keh_spektrum.npz`; `kehanet_kres4_keh_*`.
- `analiz_ana.txt/.json`, `analiz_kres4.txt/.json` — bu rapordaki kapı sayılarının çıktısı.

**Yeniden üretim:** `cd prototip/t0_tavan` →
`python -m pytest -q test_t0.py`; `python kos.py mesh --mesh duzgun --h_uzak 0.0075`;
`python kos.py tam --mesh duzgun --yontem b3 --m 4 --strength sym08 --tau 0.2 --dcoz jacobi --etiket ana_b3m4_1`;
`python kos.py kehanet --mesh duzgun --yontem b3 --m 4 --strength sym08 --tau 0.2 --dcoz jacobi --etiket ana_keh --keh_adim 3,30,44,50,58 --keh_adim_it 0,1 --keh_it0 10 --keh_adimla 36 --tekrar 2`;
`python analiz.py --baz ana_b3m4_1,ana_b3m4_2 --b2 ana_b2_1,ana_b2_2 --b1 ana_b1_1 --keh ana_keh`
(python = `~/SPINE-calisma/env/bin/python`, `nice -n 10` ile).
