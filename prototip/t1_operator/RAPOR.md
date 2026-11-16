# T1 operatör testi — "anında cevap + güven etiketi" (RAPOR)

**Tarih:** 2026-11-16 · **Koşan:** ML uzmanı ajanı · **Ön kayıt:** `onkayit/T1_operator_testi.md` (3f84cfd), aynen uygulandı; sapmalar §6'da.
**İşaretler:** [ölçüm] bu koşuda ölçüldü · [hesap] ölçülen sayılardan türetildi · [tahmin] ölçülmedi.

## 1. Berke için sade özet

- **Anında cevap doğru değil.** Ağ, gördüğü türden panellerde cevabı ortanca **%14 enerji hatasıyla**
  veriyor (yer değiştirmede %6). Görmediği büyük delikte hata %38. Hatanın yarısı-üçte ikisi delik
  çevresinde: ağ gerilme yığılmasını öğrenemedi. **O1 kaldı** (eşik %2), **O2 kaldı** (%2'de kabul: %0).
- **Hızlı ama sınırda.** CPU'da ağ 0,08 s, en iyi klasik çözüm (AMG, montaj dahil) 0,86 s → **~11×**. Grafik
  hazırlığı eklenince 5×, float64'te ya da tek çekirdekte 6×. **O3 sınırda** (yalnız en elverişli okumada ≥ 10×).
- **Güven etiketi çok doğru ama pahalı.** 2 AMG-PCG adımıyla hata, referans görmeden **%1 içinde** kestiriliyor
  (etkinlik 1,007). Ama montaj + AMG kurulumu gerektiği için maliyeti klasik çözümün **%61'i**. **O4 kaldı**
  (maliyet; sıkılık geçti).
- **Geri dönüşte ağ yardım etmiyor.** Ağın cevabından başlayan çözücü 23 adımı 21'e indiriyor (1,1×).
  Sıfırdan başlayan AMG-PCG ağın doğruluğuna zaten 3 adımda varıyor. **O5 kaldı.**
- **Hüküm (ön kayıt dili):** "bu model sınıfı bu bütçede yetersiz". Etiketli iş akışı bu ağla klasik çözümden
  **%18–20 yavaş**. Başa baş: eşit doğrulukta ~10⁴ sorgu, etiketli akışta hiçbir zaman.
- **Hükmün sınırı:** yalnız bu ağ (MGN tipi, 0,71 M parametre), bu bütçe (400 örnek, 39 dk MPS eğitimi), bu
  panel ailesi ve bu klasik taban (scikit-fem + pyamg) için. Eğitim eğrisi hâlâ iniyordu. Daha çok eğitim
  hatayı düşürebilir; etiketin maliyet sorununu çözmez.

## 2. Veri

**Problem (ön kayıt §2, koşudan önce `ortak.py`'de sabitlendi):** 2B düzlem gerilme, doğrusal elastik, izotrop.
Tek dairesel delikli dikdörtgen panel `[0, W] × [0, H]`, W = 0,1 m, kalınlık 2 mm, E = 70 GPa, ν = 0,3.
Sol kenar tutulu (`fixed`), sağ kenarda düzgün çekme σ₀ = 100 MPa, yönü θ (normal + teğetsel bileşen),
alt/üst kenar ve delik serbest. Ağ boyutsuz u·E/(σ₀W) öğrenir (doğrusallık; birim testte E ×2, yük ×3 ile
u'nun tam 1,5 katına çıktığı doğrulandı).

| Parametre | Eğitim / doğrulama / ID test | OOD test |
|---|---|---|
| H/W (en-boy) | [0,8, 1,2] | aynı |
| **r/W (delik yarıçapı)** | **[0,05, 0,15]** | **[0,17, 0,22]** (eğitim aralığının üstünde) |
| cx/W | [0,35, 0,65] | aynı |
| cy/H | [0,40, 0,60] | aynı |
| θ (yük yönü) | [0°, 30°] | aynı |
| Tohum / adet | 1 / 400 · 2 / 50 · 3 / 100 | 4 / 50 |

Örnekleme düzgün dağılımlı, her küme kendi tohumuyla bağımsız.

**Mesh:** `spine_mesh.geometry.plate_with_hole` → `mesh.build_mesh(size = 0,012 W = 1,2 mm, order = 2)`
(eğri kenarlı P2 üçgen; delik çevresinde hattın varsayılan sıklaştırması, size/3). Her geometri kendi mesh'i;
`card.check_card` her örnekte geçti. Etiket: `spine_mesh.referees.skfem.solve` (float64, doğrudan çözüm).

**Mesh boyutunun seçimi (kalibrasyon, `kalibrasyon.py`, `amg_ayar.py`) [ölçüm]:** tipik geometri (H/W = 1,
r/W = 0,10, ortada, θ = 15°), 3 tekrar ortancası:

| size / W | DOF | montaj [s] | SuperLU COLAMD [s] | SA-AMG+PCG (kurulum dahil) [s] | en iyi, montaj hariç / dahil [s] |
|---|---|---|---|---|---|
| 0,020 | 32 522 | 0,135 | 0,257 | 0,368 | 0,26 / 0,39 |
| 0,014 | 65 956 | 0,228 | 0,756 | 0,523 | 0,52 / 0,75 |
| **0,012** | **89 170** | **0,376** | **1,486** | **0,68** (ayarlı; 0,21 kurulum + 0,48 PCG, 23 adım) | **0,68 / 1,06** |
| 0,010 | 127 270 | 0,638 | 2,210 | 1,109 | 1,11 / 1,75 |

"≥ 0,5 s" ölçütü montaj hariç okunursa 0,014'te ancak sınırda (0,52 s) tuttuğu için (CPU paylaşımlıydı) pay
bırakarak 0,012 seçildi; bu boyutta ölçüt iki okumada da tutuyor. AMG ayarı 5 seçenekten en hızlısı: Jacobi prolongasyon yumuşatıcısı, simetrik blok
Gauss–Seidel, güç eşiği 0,02, 2×2 blok, rijit cisim yakın-sıfır uzayı (x, y ötelemesi + dönme). LU'da
COLAMD, MMD_AT_PLUS_A (3,8 s) ve MMD_ATA'dan (1,7 s) hızlı. umfpack, CHOLMOD, PARDISO ortamda yok.

**Kümelerin boyutu [ölçüm]:**

| Küme | n | DOF ortanca (en az–en çok) |
|---|---|---|
| eğitim | 400 | 89 320 (62 704 – 127 884) |
| doğrulama | 50 | 86 773 (64 238 – 125 860) |
| ID test | 100 | 88 174 (61 434 – 124 142) |
| OOD test | 50 | 149 857 (129 374 – 179 568) |

OOD mesh'leri daha büyük: delik büyüdükçe sıklaştırılan bölge (2 yarıçap erim) büyüyor.

**Üretim süresi [ölçüm]:** 600 örnek, 6 işçi, **541,8 s duvar saati (9,0 dk; bütçe ≤ 20 dk)**; tek çekirdek
toplamı 3 182 s. Kendi montajımızın (`ortak.assemble`) hakem çözümüyle tutarlılığı: en kötü
‖f − K u_hakem‖/‖f‖ = 1,3·10⁻¹¹; hakemin denge rezidüsü en kötü 1,3·10⁻¹¹.

## 3. Model ve eğitim

**Mimari (`model.py`, saf PyTorch; torch_geometric yok):** MeshGraphNets tipi kodla–işle–çöz, çok ölçekli.

- **Grafik:** düğümler = P2 mesh'in köşeleri (~11 bin/örnek), kenarlar = eleman kenarları (~33 bin, iki yönlü).
  Düğüm özniteliği: konum (x/W, y/W) + sınır türü (iç, sol-tutulu, sağ-yüklü, alt/üst, delik). Kenar özniteliği:
  göreli konum (Δx, Δy, |Δ|) — MGN'nin göreli kodlaması.
- **Uzun menzil mekanizması (ön kayıt §3): çok ölçekli kaba seviyeler.** Düğümler iç içe üç ızgaraya
  kümelenir (hücre W/48, W/16, W/4); kaba kenarlar ince bağlantıdan türetilir (deliğin üstünden köprü
  kurmaz). V-döngüsü: ince 2 adım → W/48 2 adım → W/16 2 adım → W/4 3 adım → geri (her seviyede atlama
  bağlantısı + 2 adım) → ince 2 adım. Toplam 15 mesaj geçirme adımı; W/4 seviyesinde panelin tamamı
  birkaç sıçramada.
- **Çözücü:** köşede 4 kanal = birim normal yük alanı a ve birim teğetsel yük alanı b; kenar ortası düğümü =
  iki köşenin ortalaması + kenardan öğrenilen düzeltme. Yük yönü doğrusallıkla girer: **u = cos θ·a + sin θ·b**
  (birim testte u(θ) = cos θ·u(0°) + sin θ·u(90°) 1e-9'da doğrulandı). Sol kenar düğümlerinde çıktı tam sıfır.
- Gizli boyut 64, MLP'ler 2 gizli katman, ReLU, LayerNorm (MGN gibi). İlk sürüm SiLU'ydu; CPU'da çıkarım
  süresinin %25'i SiLU'ya gidiyordu (profil) → eğitimden ÖNCE ReLU'ya geçildi.
- **Parametre: 711 624** (kodlayıcılar 81 600; ince bloklar 150 016; kaba bloklar 412 544; birleştirme 50 112;
  çözücüler 17 352).

**Kayıp (etiketli, enerji normunda):** örnek başına ‖e‖²_K̃/‖u‖²_K̃ + ‖e‖²₂/‖u‖²₂, e = û − u_hakem. K̃:
skaler P2 gradyanlarıyla 3 noktalı kuadratür şekil değiştirme enerjisi (birim testte hakem enerjisiyle 1e-3
içinde; eğri delik kenarı yüzünden tam değil). Birinci terim O1'in ölçtüğü niceliğin karesi.

**Eğitim (`egit.py`):** MPS float32, AdamW, öğrenme hızı 1e-3 (100 adım ısınma) → kosinüsle 1e-5, toplu iş
4 grafik, gradyan kırpma 1, tohum 0. Normalizasyon (konum ort./std, seviye başına ortalama kenar boyu, çıktı
std) **yalnız eğitim kümesinden**. Doğrulama her 2 dönemde; en iyi doğrulama ortancası (enerji) kontrol
noktası seçildi; her 5 dönemde son kontrol noktası. Test kümeleri eğitim betiğinde hiç açılmıyor.

**MPS sabit biçim doldurması:** MPS her yeni tensör biçimi için işlem grafiği derleyip saklıyor. Değişken
boyutlu grafiklerle bellek adım başına ~0,19 GB büyüdü; ilk iki koşu 100–200 adımda "MPS backend out of
memory" ile düştü [ölçüm]. Çözüm: eğitim örnekleri köşe sayısına göre 4 kovaya ayrıldı, her örnek kendi
kovasının üst sınırına sahte düğümlerle dolduruldu (sahte düğümler yalnız kendi aralarında bağlı, çıktıları
maskeyle sıfır, enerji ağırlıkları sıfır). Birim test: doldurulmuş ve doldurulmamış örnekte gerçek düğüm
çıktısı, enerji ve L2 1e-10'da aynı. Sonuç: bellek ~4 GB'da sabit, dönem süresi 101 s → ~39 s.

**Süre ve öğrenme eğrisi [ölçüm]:** başarılı koşu **39,4 dk** (71 dönem, 7 100 adım, dönem ~29–42 s;
MPS belleği 4–9 GB). Çöken iki koşu ≤ 6,1 dk (14:59:03–15:02:06 ve ≤ 15:02:06–15:05:07). Toplam eğitim
duvar saati ≤ 45,5 dk (bütçe ≤ 60 dk).

| Dönem | Eğitim kaybı (E² + L2²) | Öğrenme hızı | Doğrulama E ortanca / %90 / en kötü | Doğrulama L2 ortanca |
|---|---|---|---|---|
| 2 | 0,295 | 1,0e-3 | 0,356 / 0,458 / 0,543 | 0,145 |
| 10 | 0,133 | 9,5e-4 | 0,271 / 0,395 / 0,468 | 0,155 |
| 20 | 0,097 | 8,2e-4 | 0,277 / 0,369 / 0,472 | 0,166 |
| 40 | 0,066 | 4,1e-4 | 0,196 / 0,254 / 0,286 | 0,099 |
| 60 | 0,039 | 6,8e-5 | 0,155 / 0,212 / 0,251 | 0,079 |
| **70 (seçilen)** | 0,034 | 1,0e-5 | **0,143 / 0,217 / 0,261** | 0,062 |

(Doğrulama E burada 3 noktalı kuadratürlü vekil enerjiyle. Aynı kontrol noktasında doğrulama kümesi tam K ile
de ölçüldü: ortanca 0,1434 ↔ 0,1434 — vekil, ölçütü kaydırmıyor.)

**Eğri nasıl okunur:** eğitim kaybı ve doğrulama hatası birlikte iniyor, aralarında belirgin açılma yok →
aşırı uyum (overfit) değil, **yetersiz uyum / yetersiz eğitim**: model bu adım sayısında veriyi bile
öğrenemedi. Eğri son dönemlerde hâlâ iniyordu (öğrenme hızı tabana inince yavaşladı); daha uzun eğitim hatayı
düşürürdü, ne kadar düşüreceği ölçülmedi. Kıyas için MeshGraphNets 10 milyon adım eğitiliyor; burada 7 100
adım (oran ~1/1400) [hesap].

## 4. Sonuçlar

Doğruluk, kabul, sınır ve geri dönüş: bütün test kümesi (100 ID, 50 OOD) ve doğrulama (50), CPU float64,
gerçek K ile [ölçüm] (`sonuc_A_*.json`). Süre: ilk 15 ID ve 8 OOD örnek, 3 tekrar ortancası
(`sonuc_B_*.json`; ID ölçümü daha düşük CPU yükünde tekrarlandı, `sonuc_B_test_id_tekrar.json`).

### 4.1 O1 — Doğruluk (göreli enerji normu hatası ‖û − u_h‖_K / ‖u_h‖_K ve göreli L2)

| Küme | n | E ortanca | E %90 | E en kötü | E en iyi | L2 ortanca | L2 %90 | L2 en kötü |
|---|---|---|---|---|---|---|---|---|
| **ID test** | 100 | **%14,2** | %21,2 | %29,4 | %10,1 | %6,2 | %14,2 | %26,7 |
| OOD test (r/W 0,17–0,22) | 50 | %37,9 | %44,4 | %51,7 | %23,2 | %27,1 | %37,7 | %39,9 |
| doğrulama | 50 | %14,3 | %21,7 | %26,1 | %10,0 | — | — | — |

- **O1 KALDI** (eşik ≤ %2; ölçülen %14,2). Ön kayıt §5: "ID ortanca hata > %10 → **bu model sınıfı bu bütçede
  yetersiz**". 100 ID örneğinin hiçbiri %10'un altına inmedi.
- float32 ile float64 çıkarımın hatası aynı (en çok 1,4·10⁻⁶ göreli fark) → süre kıyasında float32 cevap
  aynı cevaptır.
- **Hata nerede:** hata enerjisinin ortanca **%48'i (ID) / %66'sı (OOD) delik merkezinden 2r içinde**; sol
  kenarın iki köşesinde %1,3, sol kenar şeridinde %2,0. Hata delik yarıçapıyla güçlü ilişkili (ID'de
  korelasyon 0,72) → OOD'de (daha büyük delik) hata 2,7 katına çıkıyor. Ağ gerilme yığılmasını öğrenemiyor.
- **Öğrenmesiz taban** (parametre uzayında en yakın eğitim örneğinin çözümü, yeni mesh'e interpolasyon):
  E ortanca %31,0 (ID), %38,7 (OOD). Ağ ID'de tabanın yarısı kadar hata yapıyor; **OOD'de tabandan ancak
  marjinal iyi** (%37,9'a %38,7).

### 4.2 O2 — Kabul oranı (gerçek hatayla)

| Tolerans (göreli enerji) | %10 | %3 | **%2 (O2)** | %1 | %0,1 |
|---|---|---|---|---|---|
| ID test — gerçek hatayla kabul | %0 | %0 | **%0** | %0 | %0 |
| OOD test — gerçek hatayla kabul | %0 | %0 | %0 | %0 | %0 |
| ID/OOD — kestirimle kabul (§4.3) | %0 | %0 | %0 | %0 | %0 |
| Yanlış kabul (kestirim kabul, gerçek hata > tol) | 0 | 0 | 0 | 0 | 0 |

**O2 KALDI** (eşik ≥ %50; ölçülen %0).

### 4.3 O4 — Hesaplanabilir hata kestirimi (referans KULLANMADAN)

Yöntem (`degerlendir.py`): r = f − K û; K δ = r için SA-AMG ön koşullu CG, δ₀ = 0, k adım;
η_k² = Σ_{j<k} α_j ρ_j + ρ_k / θ_min(T_k) (CG'nin Hestenes–Stiefel kimliği + kalan terim için Lanczos
θ_min). k koşudan önce sabit kuralla **yalnız doğrulamada** seçildi: en küçük etkinliği ≥ 1 olan en küçük k
→ **k = 2** (doğrulama en küçük etkinlik 1,0028).

| Küme | Etkinlik η/‖e‖_K ortanca | en küçük | en büyük | ≥ 1 olan |
|---|---|---|---|---|
| ID test (k = 2) | **1,007** | 1,002 | 1,010 | %100 |
| OOD test (k = 2) | 1,007 | 1,005 | 1,010 | %100 |
| ID, k = 1 (kıyas) | 0,958 | 0,940 | — | (alt kestirim) |
| ID, k ≥ 4 (kıyas) | 1,000 | 1,000 | — | — |

| Maliyet (ortanca) | ID | OOD |
|---|---|---|
| montaj (K, f) | 0,30 s | 0,54 s |
| rezidü K·û | 0,001 s | 0,002 s |
| AMG kurulumu | 0,18 s | 0,31 s |
| k = 2 PCG adımı | 0,043 s | 0,079 s |
| **toplam ÷ en iyi klasik çözüm (montaj dahil)** | **%61** (aralık %59–62) | **%59** |
| montaj hariç tutulursa | %26 | %25 |

**O4 KALDI** — iki koşuldan biri tuttu, öbürü tutmadı: etkinlik ortancası 1,007 ∈ [1, 10] (çok sıkı), ama
maliyet çözümün %61'i (eşik ≤ %10). Kestirimin sıkılığı tesadüf değil: ağın hatası düzgün (uzun dalga)
bileşenlerden oluşuyor ve AMG bunları birkaç adımda yakalıyor — ama aynı nedenle kestirim için gereken
şeyler (K'nın montajı + AMG hiyerarşisi) klasik çözümün pahalı yarısının ta kendisi.
Ayrıca: rezidünün kendisi kullanışsız: ‖f − K û‖/‖f‖ ortanca 1,29 (ID) — ağın cevabının rezidüsü yükün
kendisinden büyük (yüksek frekanslı gürültü); ham rezidüye eşik koymak hiçbir şey söylemez.

### 4.4 O5 — Geri dönüş: PCG (SA-AMG) 1e-8 göreli rezidüye, üç başlangıç

| Küme | Sıfırdan | Ağdan | En yakın eğitim örneğinden | Sıfır ÷ ağ (ortanca) | Ağ tabandan iyi |
|---|---|---|---|---|---|
| ID test (100; hepsi %2'de reddedildi) | 23 | 21 | 22 | **1,10×** | örneklerin %53'ünde |
| OOD test (50) | 23 | 22 | 23 | 1,05× | %20'sinde |

Süre (yalnız PCG, kurulum hariç, ortanca): sıfırdan ÷ ağdan 1,09× (ID), 1,04× (OOD).
**O5 KALDI** (eşik ≥ 2× ve tabandan iyi). Hüküm dili: **"geri dönüşte ağ çözücüye yardım etmiyor."**
Neden: %14 hatalı başlangıç, sıfıra (hata %100) göre ~1 mertebe kazandırır; AMG-PCG bir mertebeyi ~2 adımda
indiriyor. 23 adımın 2'si.

**Eşit doğrulukta kıyas (kapı değil, bağlam):** sıfırdan başlayan AMG-PCG ağın hata düzeyine (%14) ortanca
**3 adımda** (ID) / 2 adımda (OOD) iniyor. Yani bu ağın cevabı ≈ montaj + AMG kurulumu + 3 PCG adımı
değerinde: klasik tarafta eşit doğruluk ortanca 0,52 s (ID), 0,90 s (OOD).

### 4.5 O3 — Süre (CPU–CPU ana kıyas; 15 ID / 8 OOD örnek; ortanca)

| Kalem | ID (85 bin DOF) | OOD (146 bin DOF) |
|---|---|---|
| mesh üretimi (iki tarafta da ortak, sayılmadı) | 0,30 s | 0,54 s |
| montaj (scikit-fem K, f, yoğunlaştırma) | 0,30 s | 0,54 s |
| SuperLU (COLAMD) | 1,02 s | 2,29 s |
| **SA-AMG + PCG (kurulum dahil) = en iyi klasik** (LU hiç kazanmadı) | **0,57 s** (23 adım) | **1,00 s** |
| **en iyi klasik, montaj dahil** | **0,86 s** | **1,53 s** |
| ağ: mesh → grafik hazırlığı (scikit-fem çevirisi + kümeleme) | 0,092 s | 0,162 s |
| ağ çıkarımı CPU float32, 10 iş parçacığı | **0,078 s** | 0,115 s |
| ağ çıkarımı CPU float32, 1 iş parçacığı | 0,139 s | 0,228 s |
| ağ çıkarımı CPU float64, 10 iş parçacığı | 0,138 s | 0,202 s |
| ağ çıkarımı CPU float64, 1 iş parçacığı | 0,252 s | 0,393 s |
| ağ çıkarımı MPS float32 (GPU; ana kıyas değil) | 0,026 s | 0,037 s |

| Hızlanma = en iyi klasik ÷ ağ (örnek başına oranların ortancası) | ID | OOD |
|---|---|---|
| **CPU float32, 10 iş parçacığı, montaj dahil (O3'ün en elverişli okuması)** | **10,9×** (aralık 9,3–15,3; örneklerin %60'ı ≥ 10×) | 13,4× |
| aynı, montaj hariç | 7,0× | 8,8× |
| aynı, montaj dahil + grafik hazırlığı ağa eklenince | 5,0× | 5,5× |
| CPU float32, 1 iş parçacığı (çekirdek başına adil), montaj dahil | 6,1× | 6,7× |
| CPU float64, 10 iş parçacığı, montaj dahil | 6,3× | 7,9× |
| CPU float64, 1 iş parçacığı, montaj dahil | 3,4× | 3,9× |
| MPS float32 (GPU ÷ CPU), montaj dahil | 33× | 43× |

**Tekrar ölçüm (ID, aynı 15 örnek, CPU yükü ~3–4 iken):** en iyi klasik montaj dahil 0,80 s; ağ CPU float32
10 iş parçacığı 0,078 s → **10,7×** (aralık 8,9–14,4; örneklerin %67'si ≥ 10×); hazırlık dahil 4,8×; float64
6,1×; tek iş parçacığı 6,3×; kestirim maliyeti %61. İlk ölçümle %2–7 içinde aynı.

**O3 SINIRDA — yalnız en elverişli okumada geçti.** CPU float32, çok çekirdek, montaj dahil, grafik hazırlığı
hariç: ortanca 10,9× (eşik ≥ 10×; ID örneklerinin %40'ı eşiğin altında). Grafik hazırlığı eklenince 5,0×;
çekirdek başına adil kıyasta 6,1×; float64'te 6,3×. Ön kayıt bu dört seçimi sabitlememişti; en elverişli
seçimle "geçti" demek dürüst olmaz → **O3: sınırda/kararsız**, ve bu hız %14 hatalı bir cevabın hızıdır.

### 4.6 Bütün iş akışı (ön kayıttaki tasarımın kendisi)

"Ağ cevap verir → hata kestirilir → geçmezse çözücü ağın cevabından düzeltir": bu ağla %2'de hiçbir cevap
geçmediği için her sorgu geri dönüşe gidiyor. Sorgu başına toplam (ortanca): ağ 0,078 + hazırlık 0,092 +
montaj 0,30 + AMG kurulumu 0,18 + kestirim 0,043 + PCG(ağdan) 0,31 = **0,99 s**, klasik **0,86 s** →
iş akışı klasik çözümden **%18 YAVAŞ** (ID; OOD'de de %17) [hesap, `sonuc_B_*.json`].

## 5. Başa baş N*

Maliyet = veri üretimi 541,8 s + başarılı eğitim 2 363,5 s + çöken koşular ≤ 366 s = **3 271 s (54,5 dk)**
[ölçüm]. (Veri üretiminin tek çekirdek toplamı 3 182 s; CPU-saati muhasebesiyle N* ~%90 daha büyük olur.)
Kazanç = örnek başına (en iyi klasik, montaj dahil) − (ağ yolu); ortanca. CPU float32, 10 iş parçacığı:

| Kazanç tanımı | ID: kazanç / sorgu | ID: **N*** | OOD: kazanç | OOD: N* |
|---|---|---|---|---|
| (a) yalnız ağ çıkarımı (%14 hatalı cevap ↔ 1e-8 çözüm — eşit olmayan doğruluk) | 0,78 s | 4 200 | 1,41 s | 2 300 |
| (b) + grafik hazırlığı | 0,68 s | 4 800 | 1,25 s | 2 600 |
| (c) + güven kestirimi (k = 2) | 0,16 s | 20 600 | 0,34 s | 9 500 |
| (d) **eşit doğruluk**: klasik taraf ağın hatasına inen PCG (montaj + kurulum + 3 adım = 0,52 s) | 0,34 s | 9 600 | 0,62 s | 5 300 |
| (e) **ön kayıttaki iş akışı** (%2 tolerans; hiçbir cevap geçmiyor → hep geri dönüş) | **−0,13 s** | **∞ (hiç ödemez)** | −0,30 s | ∞ |

Okuma: (a) literatürün raporladığı türden sayı ama elmayla armudu kıyaslıyor (SENTEZ §3 boşluk 4). Dürüst
olanlar (d) ve (e): eşit doğrulukta ~10⁴ sorgu, etiketli iş akışında hiçbir zaman.

## 6. SAPMALAR, doğrulayamadıklarım, ham veri

### SAPMALAR

- **SAPMA 1 — Eğitim iki kez çöktü ve yeniden başladı.** İlk iki koşu 100–200 adımda "MPS backend out of
  memory" ile düştü (değişken biçimli grafiklerde MPS işlem grafiği önbelleği büyüyor; §3). Düzeltme
  (sabit biçim doldurması) birim testle doğrulandıktan sonra eğitim sıfırdan başladı. Çöken koşuların duvar
  saati (≤ 6,1 dk) eğitim bütçesine ve N* hesabına eklendi. Mimari ve kayıp çökmeden sonra değişmedi.
- **SAPMA 2 — Eğitim 50 dk değil 39,4 dk sürdü.** Kosinüs takvimi ilk dönemin süresine göre 71 döneme
  kuruldu (ilk dönem MPS derleme ısınması ve CPU yükü yüzünden yavaştı: 38,7 s); sonraki dönemler hızlanınca takvim bütçeden önce bitti.
  Bütçe (≤ 60 dk) aşılmadı; kalan süre kullanılmadı.
- **SAPMA 3 — Süre ölçümü alt kümede.** Doğruluk, kabul, sınır ve geri dönüş iterasyonları bütün test
  kümelerinde (100 ID + 50 OOD) ölçüldü; duvar saati ölçümleri ilk 15 ID ve ilk 8 OOD örnekte, her ölçüm 3
  tekrarın ortancası (ön kayıt süre örneklemini belirtmiyor; bütçe yüzünden).
- **SAPMA 4 — "Hesaplanabilir sınır" kanıtlı sınır değil, kestirim.** Seçilen yöntem (k adım AMG-PCG +
  Lanczos θ_min ile kalan terim) λ_min yerine Ritz değerini kullanır; θ_min ≥ λ_min olduğundan kalan terim
  küçük çıkabilir. Ön kayıt "sınır/tahmin" diyor; burada açıkça "kestirim" diye raporlanır. k = 2'de
  etkinliği < 1 olan örnek: 200 örnekte (doğrulama + test) 0; k = 1'de hepsi < 1.
- **SAPMA 5 — Kabul tolerans kümesine %2 eklendi.** Ön kayıt §4 {%10, %3, %1, %0,1} diyor; O2 %2'de
  tanımlı olduğu için tabloya %2 de kondu. Eşik değişmedi.

### Ölçüm ortamı ve adalet notları

- **CPU paylaşımlıydı.** Koşu boyunca başka bir ajanın 6 süreci (her biri %100), başka projelerin pytest
  koşuları ve Spotlight dizinleyicisi çalışıyordu; yük ortalaması 8–34. Bütün süreler bu koşulda ölçüldü;
  klasik ve ağ süreleri aynı süreçte, örnek örnek art arda ölçüldüğü için oran adil, mutlak sayılar
  boş makineye göre büyük olabilir.
- **İş parçacığı:** SuperLU ve pyamg tek çekirdek çalışır; ağ PyTorch'ta çok çekirdekli. Ağ ayrıca tek
  iş parçacığıyla ölçüldü (çekirdek başına adil kıyas). Ortamda çok çekirdekli doğrudan çözücü (PARDISO,
  MUMPS, CHOLMOD) yok; olsaydı klasik taraf daha hızlı olurdu [tahmin].
- **Montaj tanımı:** "montaj" = scikit-fem K, f kurulumu + yoğunlaştırma. MeshModel → scikit-fem çevirisi
  (`to_skfem_mesh`, Python döngüsü) klasik tarafa EKLENMEDİ (klasik taraf lehine); ağ tarafında aynı çeviri
  grafik hazırlığının içinde sayıldı. scikit-fem montajı Python/NumPy'dir; derlenmiş bir FEM kodu daha hızlı
  monte eder [tahmin] → "montaj dahil" oran klasik taraf aleyhine şişkin olabilir.
- **Doğruluk CPU float64'te** ölçüldü (ağ float64'e çevrildi). float32 çıkarımın hatası ayrıca ölçüldü.

### Doğrulayamadıklarım

- **Tek hakem.** Etiketler yalnız scikit-fem; CalculiX teğetsel yük almadığı için ikinci hakemle
  karşılaştırılamadı. Kendi montajımızın hakemle tutarlılığı (1,3·10⁻¹¹) aynı kütüphaneyle — bağımsız değil.
- **Ayrıklaştırma hatası ölçülmedi.** Bütün hatalar FEM çözümüne u_h göredir (ön kayıt da böyle tanımlıyor),
  sürekli çözüme göre değil.
- **Kestirimin kanıtlı üst sınır olduğu gösterilmedi.** θ_min ≥ λ_min; gerçek λ_min hesaplanmadı.
  Etkinlik ≥ 1 yalnız ölçülen 200 örnekte (doğrulama + test) tuttu; k = 1'de tutmuyor (0,94–0,99).
- **Boş makinede süre ölçülmedi** (yük ortalaması 3–34). Tekrar ölçüm ilk ölçümü %2–7 içinde doğruladı.
- **Klasik taban daha hızlı olabilir:** çok çekirdekli doğrudan çözücü (PARDISO/CHOLMOD) ve derlenmiş montaj
  ortamda yok → O3 oranları ağ lehine iyimser olabilir [tahmin].
- **Daha uzun eğitim / daha büyük model / daha çok veri** hatayı ne kadar düşürür: ölçülmedi. Öğrenme
  eğrisi bitişte hâlâ iniyordu (§3); 2 kat eğitimle %2'ye ineceğine dair bir dayanak yok, inmeyeceğine
  dair de yok.
- **MPS süresi tek grafik içindir;** toplu sorguda farklı olur, ölçülmedi.
- **O3'ün okuması ön kayıtta sabit değildi** (float32/64, iş parçacığı, hazırlık); hepsi tabloda.

### Ham veri ve kod

- Kod: `prototip/t1_operator/` — `ortak.py` (sabitler, montaj, çözücüler, grafik), `veri_uret.py`,
  `model.py`, `egit.py`, `degerlendir.py` (Evre A/B), `analiz.py`, `kalibrasyon.py`, `amg_ayar.py`,
  `kos_degerlendirme.sh`, `test_ortak.py` (6 birim testi).
- Veri: `~/SPINE-calisma/veri/t1/` — `egitim/ dogrulama/ test_id/ test_ood/*.npz` (girdi, hedef, enerji
  dizileri), `*_params.npy`, `uretim_gunlugu.json`, `kalibrasyon.json`, `amg_ayar_konsol.txt`,
  `egitim_gunlugu.jsonl`, `egitim.log` (+ çöken koşular `egitim_kosu1_oom.log`, `egitim_kosu2_oom.log`),
  `ckpt_en_iyi.pt`, `ckpt_son.pt`, `sonuc_A_{dogrulama,test_id,test_ood}.json`,
  `sonuc_B_{test_id,test_ood}.json`, `sonuc_B_test_id_tekrar.json` (+ `.log`), `degerlendirme.log`,
  `ozet.json`, `ozet.log`, `nstar.json`.
