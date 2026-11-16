# Ön kayıt — T1 operatör testi ("anında cevap + güven etiketi")

**Tarih:** 2026-11-16 · **Kaydeden:** ana oturum (Berke onayıyla: "ikisini birleştiren tasarım… buradan devam
edelim") · **Durum:** KOŞUDAN ÖNCE commit'lendi.
**Dayanak:** `literatur/yenilik/YENILIK_SENTEZ.md` (ürünler sertifikasız vekil model; öğrenme belleği
küçültmüyor), `literatur/SENTEZ.md` §2 (MeshGraphNets, Geo-FNO hata düzeyleri), `onkayit/T0_tavan_testi.md`.

Kurallar: eşikler koşudan sonra gevşetilmez; değişiklik = yeni ön kayıt + gerekçe. Sapmalar raporda "SAPMA".
Tutmayan sonuç gizlenmez.

## 1. Soru

Berke'nin asıl hayali: soru sorulunca cevap anında gelsin (nöral operatör). Birleşik tasarım:
**ağ cevabı anında verir → cevabın hatası FEM ile ucuzca denetlenir → geçerse anında cevap + hata etiketi,
geçmezse çözücü ağın cevabından başlayıp düzeltir.**

T1 dört şeyi ölçer: (1) anında cevabın doğruluğu (görülmüş ve görülmemiş geometride), (2) sorgu başına süre
(ağ ÷ en iyi klasik çözücü), (3) hangi toleransta cevapların yüzde kaçı kabul edilir ve hesaplanabilir bir hata
sınırının ne kadar sıkı olduğu, (4) kabul edilmeyenlerde ağın cevabından başlamanın çözücüyü ne kadar
hızlandırdığı. Hüküm yalnız **sınanan model sınıfı ve bütçe** içindir.

## 2. Problem ailesi (sabit)

- 2B düzlem gerilme, doğrusal elastik, izotrop; tek dairesel delikli dikdörtgen panel. Parametreler: delik
  yarıçapı r/W, delik merkezi (x, y), panel en-boy oranı; yük: sağ kenarda düzgün çekme, yönü θ ∈ [0°, 30°]
  (normal + teğetsel bileşen; çözücü scikit-fem — CalculiX teğetsel yük almıyor); sol kenar tutulu.
- Doğrusallık gereği E ve yük büyüklüğü ölçeklenir: ağ boyutsuz u·E/(σ₀W) öğrenir; E, ν sabit (ν = 0,3).
- Mesh: spine_mesh hattı (gmsh), geometri başına kendi mesh'i (görülmemiş geometri = görülmemiş mesh).
  Etiket: scikit-fem (spine_mesh.referees.skfem), float64.
- Boyut: tek çözümün en iyi klasik yöntemle ≥ 0,5 s sürdüğü mesh büyüklüğü (DOF raporlanır).
- Veri: eğitim 400, doğrulama 50, görülmüş dağılım testi 100; görülmemiş dağılım (OOD) testi 50:
  r/W eğitim aralığının dışında (aralıklar raporda sabitlenir, testten önce).

## 3. Model (sınıf sabit, ayrıntı raporda)

- Mesh üzerinde grafik ağı (MeshGraphNets tipi kodla–işle–çöz; göreli kenar kodlaması). Statik dengede uzak
  etki için en az bir uzun menzil mekanizması (çok ölçekli kaba seviye ya da küresel özellik) — seçim raporda.
- Bütçe: veri üretimi ≤ 20 dk, eğitim ≤ 60 dk (M4 Max; eğitim MPS float32 olabilir), değerlendirme CPU float64.
- Kayıp: etiketli (L2 yer değiştirme) ve/veya enerji tabanlı; seçim raporda.

## 4. Ölçümler

- **Doğruluk:** göreli enerji normu hatası ‖û − u_h‖_K / ‖u_h‖_K ve göreli L2; ortanca, %90'lık ve en kötü;
  görülmüş ve OOD ayrı.
- **Süre:** sorgu başına ağ çıkarımı (CPU ve MPS ayrı; ilk çağrı ısınması hariç) ÷ en iyi klasik çözüm
  (scipy LU ve PCG+pyamg SA'dan hızlısı; montaj dahil ve hariç iki sayı). Ana kıyas CPU–CPU.
- **Kabul oranı:** toleranslar {%10, %3, %1, %0,1} (göreli enerji normu) — gerçek hatayla (referans
  biliniyor) kabul edilen sorgu yüzdesi.
- **Hesaplanabilir sınır:** referans çözüm kullanmadan, rezidü r = f − K·û'dan hata sınırı/tahmini (yöntem
  raporda; örn. ‖r‖_{M⁻¹} ile λ_min kestirimi ya da birkaç PCG adımı). Etkinlik indeksi = sınır ÷ gerçek hata;
  sınırın maliyeti (çözüm süresine oranı).
- **Geri dönüş:** kabul edilmeyenlerde PCG (AMG) ağın cevabından başlayınca 1e-8 göreli rezidüye iterasyon ve
  süre ÷ sıfırdan (ve ÷ en yakın eğitim örneğinin çözümünden başlama — öğrenmesiz taban).
- **Başa baş:** N* = (veri üretimi + eğitim süresi) ÷ (sorgu başına kazanç).

## 5. Eşikler (geçici; uzman okuması bekliyor)

| Kapı | Ölçüt | Olumlu sayılır |
|---|---|---|
| O1 Doğruluk | Görülmüş dağılım, göreli enerji hatası ortancası | ≤ %2 |
| O2 Kabul | %2 toleransta kabul edilen görülmüş-dağılım sorgusu | ≥ %50 |
| O3 Hız | Ağ çıkarımı (CPU) ÷ en iyi klasik çözüm (montaj dahil) | ≥ 10× hızlı |
| O4 Sınır | Hesaplanabilir sınırın etkinlik indeksi ortancası | [1, 10] aralığında ve maliyeti çözümün ≤ %10'u |
| O5 Geri dönüş | Ağdan başlayınca iterasyon azalması (1e-8'e) | ≥ 2× ve öğrenmesiz tabandan iyi |

Hüküm dili: O1–O3 olumlu → "anında cevap bu sınıfta mühendislik toleransında mümkün"; O4 olumsuz →
"güven etiketi ayrı araştırma ister"; O5 olumsuz → "geri dönüşte ağ çözücüye yardım etmiyor". OOD sonuçları
hüküm değil, sınır bilgisi olarak raporlanır. ID ortanca hata > %10 → "bu model sınıfı bu bütçede yetersiz".

## 6. Ortam ve çıktılar

`~/SPINE-calisma/env`; ağır koşular `nice -n 10`; toplam duvar saati ≤ 2 saat. Kod `prototip/t1_operator/`
(atılacak prototip); ham veri `~/SPINE-calisma/veri/t1/`; rapor `prototip/t1_operator/RAPOR.md`.
