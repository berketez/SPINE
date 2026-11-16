# Ön kayıt — T0 tavan testi (öğrenilmiş deflasyon ailesi)

**Tarih:** 2026-11-16 · **Kaydeden:** ana oturum (Berke onayıyla) · **Durum:** KOŞUDAN ÖNCE commit'lendi.
**Dayanak:** `denetim/MESH_PLANI.md` §4, §7.5; `denetim/ONUNCU_ADAM_MESH.md` §3 (kapı tasarımı);
`literatur/yenilik/YENILIK_SENTEZ.md` §4.

Kurallar (MESH_PLANI §7.5): bu dosyadaki eşikler koşudan sonra gevşetilmez. Değişiklik = yeni ön kayıt +
yazılı gerekçe; bu dosya silinmez. Tutmayan sonuç gizlenmez. Plandan sapmalar raporda "SAPMA" başlığıyla yazılır.

## 1. Soru ve hükmün sınırı

Soru: Faz-alanı kırılmanın **u-adımında** (hasarla yüksek kontrastlı doğrusal elastisite), **yoğun bir
deflasyon alt uzayı Z** ile hızlandırma, en iyi klasik yönteme karşı, ağ hiç eğitilmeden önce ölçülebilecek
en iyi koşulda bile değer mi?

Hükmün sınırı: Düşük sonuç yalnız **bu aileyi** kapatır ("u-adımında yoğun Z ile deflasyon"). Seyrek/yerel
Z, öğrenilmiş AMG, dış iterasyonun öğrenilmiş hızlandırılması ve başlangıç tahmini bu testle ölmez.
Yüksek sonuç "öğrenilebilir" demek değildir; yalnız kapıyı açar.

## 2. Problem (sabit)

- Formülasyon: **AT2, hibrit** (u-adımında bütün rijitlik g(d) = (1−d)² + k_res ile; sürücü enerji ψ⁺
  Miehe spektral ayrışımından; tarihçe H = max ψ⁺, yalnız kabul edilen adımda güncellenir), kademeli
  (staggered) çözüm. u-adımı ve d-adımı doğrusal SPD. Künye: Ambati–Gerasimov–De Lorenzis 2015 (ezberden).
- Vaka: **SENT çekme** (tek kenar çentikli kare; Miehe ve ark. 2010 kıyas vakası — değerler ezberden):
  1 mm × 1 mm, çentik sol kenardan ortaya, E = 210 GPa, ν = 0,3, G_c = 2,7 N/mm.
  Maliyet sınırı için ℓ = 0,015 mm; çatlak bandında h ≤ ℓ/2. Üst kenara monoton düşey yer değiştirme;
  adım sayısı tepe yükü ve yumuşamayı yakalayacak, toplam koşu bütçesine sığacak biçimde seçilir
  (seçim raporda gerekçelendirilir).
- 2B, düzlem şekil değiştirme, P1 üçgen (scikit-fem). Mesh gmsh ile (spine_mesh hattı kullanılabilir).

## 3. Tarama değişkenleri (ön kayıtlı)

- Ana vaka: h/ℓ = 0,5; k_res = 1e-6.
- Bütçe kalırsa ek: k_res = 1e-4 (kontrast etkisi). Başka değişken eklenirse SAPMA olarak yazılır.

## 4. En iyi klasik yığın B* (taban)

Aşağıdakilerin her biri aynı problemde ölçülür; uçtan uca en hızlısı B*'dır:
- **B1** doğrudan: scipy seyrek LU (SuperLU); mümkünse sembolik çarpanlamanın adımlar arasında yeniden
  kullanımı.
- **B2** PCG + pyamg düzgünleştirilmiş kümeleme (SA) AMG: rijit cisim modu yakın-sıfır uzayı (2B'de 3
  mod), bağlantı gücü süzgeci (symmetric ya da evolution — ikisi denenir), önceki kademeli iterasyondan
  sıcak başlangıç, hiyerarşinin hasar değişimi eşiğine kadar yeniden kullanımı.
- **B3** B2 + klasik deflasyon: önceki adımların çözümlerinden kurulan küçük Z (öğrenmesiz geri dönüşüm).

## 5. Kehanet ailesi (öğrenilmiş Z'nin üst sınırı)

- Z_k: u-adımı operatörünün (AMG ön koşulluyla simetrikleştirilmiş ya da ham K'nın; hangisi kullanıldıysa
  yazılır) en küçük k özdeğerine ait özvektörleri (scipy eigsh). Çözümü içeren Z (Z = [u*]) YASAK.
- k ∈ {4, 8, 16, 32}; en iyi k raporlanır.
- Bozulmuş kehanet: Z̃ = orth(Z + ε·R), R rastgele (tohumlu), açısal hata %10 ve %30.
- Maliyet iki ayrı sayı: (i) ideal — Z üretimi bedava, (ii) gerçekçi — Z üretimi hariç ama ortogonalleştirme,
  AZ, kaba matris ZᵀKZ ve izdüşüm maliyeti dahil. G2 (ii) ile hesaplanır.
- Kehaneti her dış iterasyonda üretmek bütçeyi aşarsa: temsilci adımlarda (tepe öncesi, tepe, tepe sonrası
  en az 5 adım) ölçülen u-çözüm hızlanması G1 profiliyle uçtan uca tahmine çevrilir [hesap] — SAPMA olarak
  yazılır.

## 6. Tolerans ve fiziksel çıktı eşdeğerliği

- u-adımı doğrusal çözüm: göreli rezidü (ön koşullu norm) ≤ 1e-8; d-adımı aynı.
- Kademeli dış döngü: ardışık d değişiminin sonsuz normu ≤ 1e-4.
- Bütün yöntemler aynı kuvvet–yer değiştirme eğrisini üretmeli: tepe yükü farkı ≤ %0,5. Üretmeyen koşu
  kıyas dışıdır.

## 7. Kapılar ve öldürme ölçütleri (geçici eşikler; uzman okuması bekliyor)

| Kapı | Ölçüm | Öldürme ölçütü |
|---|---|---|
| **G1** Profil | B* ile uçtan uca koşuda süre dağılımı: montaj, AMG kurulumu, u-çözümü, d-çözümü, dış iterasyon sayısı. f_u = u-doğrusal-çözüm süresi / toplam | f_u < 0,5 → aile ölür (Amdahl tavanı < 2×) |
| **G2** Öğrenilebilir pay | Uçtan uca süre: B* ÷ bozulmuş kehanet (%30 açı, en iyi k, gerçekçi maliyet) | < 1,5× → aile ölür. %10 açı ve ideal sayılar ayrıca, yalnız bilgi olarak |
| **G3** Başa baş | N* = (veri + eğitim süresi) ÷ (sorgu başına kazanç); eğitim süresi bilinmediği için 1, 10 ve 42 GPU-saat varsayımlarıyla [hesap] | 10 GPU-saatte N* > 10³ → aile ölür |

Ayrıca raporlanır (ölçüt değil): "kehanet ÷ B2" (yalnız AMG'ye karşı tavan), spektrum (ham K ve ön koşullu
operatörün en küçük özdeğerleri; d > 0,9 bölgelerinin bağlı bileşen sayısıyla karşılaştırma — "küçük
özdeğerler çatlakla ayrılan parçaların rijit cisim modları mı?" yön gösterici sorusu).

## 8. Bütçe ve ortam

- `~/SPINE-calisma/env`; `nice -n 10`. Tek koşu ≤ 15 dk, toplam ≤ 45 dk duvar saati. Bütçe yetmezse vaka
  küçültülür (ℓ büyütülür, adım azaltılır) ve SAPMA olarak yazılır.
- Kod `prototip/t0_tavan/` (atılacak prototip, SPINE kütüphanesine girmez); ham çıktılar
  `~/SPINE-calisma/veri/t0/`; rapor `prototip/t0_tavan/RAPOR.md`.
- Donanım: Apple M4 Max, CPU; GPU kullanılmaz (bu test CPU–CPU kıyasıdır).
