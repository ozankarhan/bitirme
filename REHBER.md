# Proje Rehberi: Baştan Sona Bütün Süreç

*Uzun Dönem Rüzgar Enerjisi Üretim Belirsizliğinin Stokastik Modellenmesi*
*GTÜ Endüstri Mühendisliği Bitirme Projesi, 2026–2027 · Danışman: Dr. Öğr. Üyesi Kemal Dinçer Dingeç*
*Rehberin durumu: 22 Aralık 2026. Sayıların hangi çalıştırmadan geldiği için bkz. [Bölüm 9](#9-sayıların-durumu-ve-açık-işler).*

---

## 0. Bu rehber nasıl kullanılır?

Bu dosya projeye yeni katılan birinin **her adımı neden ve nasıl yaptığımızı** öğrenebilmesi için yazıldı. İki şekilde kullanabilirsin.

**Kendin okuyarak:** Sırayla git. Bölüm 1–3 büyük resmi ve kavramları veriyor, Bölüm 5 her adımı tek tek anlatıyor. Her adımın sonundaki "Kendini test et" sorularını cevaplayamıyorsan o adımı tekrar oku.

**Bir yapay zekaya vererek (önerilen):** Bu dosyanın tamamını ChatGPT, Claude veya Gemini'ye yapıştır (ya da dosya olarak yükle), ardından aşağıdaki mesajı gönder:

```
Ekteki REHBER.md bir bitirme projesini baştan sona anlatıyor. Ben bu projeye yeni
katıldım; istatistik, zaman serisi ve rüzgar enerjisi konularında yeniyim.

Sen benim öğretmenimsin. Lütfen:
1. Bölüm 1'den başla ve beni Bölüm 5'teki adımlar boyunca sırayla götür.
   Her mesajda yalnızca BİR adımı (ya da bir kavramı) anlat.
2. Her adımda önce gündelik bir benzetme ver, sonra ne yapıldığını ve NEDEN
   yapıldığını anlat, sonra rehberdeki sayılarla küçük bir hesap örneği göster.
3. Her adımın sonunda bana 2-3 soru sor (rehberdeki "Kendini test et" soruları
   gibi). Cevaplarımı kontrol et; yanlışsa farklı bir yoldan tekrar anlat.
   Ben "anladım, devam" demeden bir sonraki adıma geçme.
4. Rehberde olmayan bir sayı ya da bilgi uydurma. Emin değilsen "rehberde yok" de.
5. Bir terimi ilk kez kullandığında basitçe tanımla (Bölüm 10'daki sözlüğe bak).
```

Bir script'in kodunu satır satır anlamak için o `.py` dosyasını da yapıştırıp şunu sorabilirsin: *"Bu script rehberin hangi adımına karşılık geliyor? Kodu bölüm bölüm, rehberdeki açıklamalarla eşleştirerek anlat."*

> **Yapay zeka için not:** Bu rehberdeki sayılar projenin gerçek çalıştırmalarından alındı. Kesin değil, temsili olan örnekler metinde "(temsili)" diye işaretli. Sayıların hangi ayarlarla üretildiği Bölüm 9'da yazıyor. Kullanıcıya bir sayıyı rehberde yazdığından daha kesinmiş gibi sunma.

---

## 1. Proje bir bakışta

### 1.1 Tek cümlelik soru

**"Bir yere rüzgar santrali kursak 20 yıl boyunca ne kadar elektrik üretir, ve kötü giden bir senaryoda bile yatırım kendini kurtarır mı?"**

Rüzgar önceden bilinemediği için "üretim şu kadar olur" diyemeyiz. Bunun yerine "şu olasılıkla en az şu kadar olur" deriz. Bu bir **belirsizlik altında karar verme** problemi; projenin endüstri mühendisliği tarafı da bu.

### 1.2 Karar kuralı

**P90 senaryosunda NPV ≥ 0 ise saha–türbin ikilisi ön fizibiliteyi geçer.** P90, "10 yılda bir gelen kötü yıl" demek (Bölüm 2.6). P50 de raporlanır. Ekonomi modeli (NPV/LCOE) henüz yapılmadı; kapsamı danışmanla netleşecek.

### 1.3 Hesap zinciri

```
ERA5 rüzgarı (100 m, saatlik)
   → göbek yüksekliğine taşı (α) + ölçüme göre düzelt (×0,91)
   → A2 modeli: 1000 sahte ama gerçekçi yıl üret (saatlik)
   → güç eğrisi: hız → kW → yıllık brüt üretim (MWh)
   → kalibrasyon (×0,948) + kayıplar → net üretim
   → belirsizlik kaynaklarını ekle → P50, P90 (1, 10, 20 yıllık ufuk)
   → (sırada) NPV / LCOE → karar
```

Kelmarsh'ın gerçek ölçümü (SCADA) zinciri üç yerden düzeltiyor: ERA5 düzeltmesi, güç eğrisi ve kalibrasyon.

### 1.4 Neden İngiltere ve İskoçya? İki aşamalı plan

Türkiye'de **açık SCADA verisi yok**. Bir modelin doğru olup olmadığını kontrol edebilmek için gerçek üretimini bildiğimiz santraller gerekiyor. Plan bu yüzden iki aşamalı:

1. **1. aşama: yöntemi kur ve doğrula** (bitti)
   - **Kelmarsh (İngiltere):** 6 × Senvion MM92 (2.050 kW, rotor 92 m, göbek 78,5 m ve 68,5 m), toplam 12,3 MW, düz arazi, 2016–2024 SCADA'sı açık (Zenodo, CC BY 4.0).
   - **Hill of Towie / HoT (İskoçya):** 21 × Siemens SWT-2.3-VS-82 (2.300 kW, rotor 82 m, göbek 59 m), engebeli arazi. SCADA'sı açık (12,6 GB) ama henüz indirilmedi.
2. **2. aşama: Türkiye'de karar** (sırada)
   - Aday sahalar: Karaburun, Gelibolu, Ezine, Soma, Sivas; bunlardan 2'si seçilecek (biri güçlü, biri zayıf rüzgarlı).
   - Türbinler: Vestas V112-3.45 (güçlü rüzgar, IEC I) ve V136-3.45 (zayıf rüzgar, IEC III).

Kapsam sadece **kara (onshore)**. Türkiye'de işletmede denizüstü santral yok.

### 1.5 Üç yöntem

| Kod | Yöntem | Durum |
|---|---|---|
| **A1** | Analitik: rüzgarı Weibull dağılımıyla özetle, güç eğrisiyle çarp, belirsizliği formülle birleştir | Bitti (`a1_model.py`) |
| **A2** | Stokastik zaman serisi + Monte Carlo: saatlik rüzgar simülatörü kur, 1000 yıl üret, P90'ı sıralamayla oku | Bitti (`a2_model.py`), projenin kalbi |
| **A3** | Modern yapay zekâ modelleri (N-HiTS, Chronos vb.) | 2. dönem |

---

## 2. Temel kavramlar (önce bunları otur)

### 2.1 AEP ve kapasite faktörü (CF)

- **AEP (Annual Energy Production):** Yıllık enerji üretimi, MWh/yıl. Bir yılın 8.760 saatinin her birindeki güç (kW) toplanıp 1.000'e bölünerek bulunur.
- **CF (kapasite faktörü):** Gerçek üretim ÷ türbin bütün yıl tam güçte çalışsaydı yapacağı üretim.

**Örnek (Kelmarsh 2017):** Net üretim 32.557 MWh. Teorik en çok üretim: 6 × 2,05 MW = 12,3 MW; 12,3 × 8.760 = 107.748 MWh. CF = 32.557 ÷ 107.748 = **%30,2**.

### 2.2 Küp kuralı (projedeki her şeyin anahtarı)

Rüzgarın taşıdığı güç: **P = ½ · ρ · A · v³**. Burada ρ hava yoğunluğu, A rotor alanı, v hız.

Hız **küp** olarak giriyor. Hız %10 artarsa güç 1,10³ = 1,331 katına çıkar, yani %33 artar. **Küçük bir hız hatası büyük bir üretim hatasına dönüşür.**

### 2.3 Güç eğrisi

Türbinin "kimlik kartı": hız (m/s) → güç (kW). Gerçek türbin:
- ~3 m/s altında hiç dönmez (devreye girme hızı),
- ~12–13 m/s'de nominal güce (MM92 için 2.050 kW) ulaşır ve oradan sonra sabit kalır,
- çok yüksek hızda durur (kesme hızı; MM92 için 24 m/s).

Biz eğriyi formülle değil **SCADA'dan ölçerek** çıkardık (ampirik güç eğrisi). Normal çalışma kayıtlarını 0,5 m/s'lik hız kutularına ayırıp her kutunun ortalama gücünü aldık.

**Enerji duyarlılığı:** Teoride hız %1 artınca üretim %3 artar. Ama eğri 12 m/s'de tavana vurduğu ve 3 m/s altında sıfır olduğu için gerçek etki daha az: Kelmarsh'ta **~%2,04–2,1**, HoT'ta **~%2,17–2,2**. Bu "**~2 katı**" kuralı belirsizlik hesabında kullanılıyor.

### 2.4 Göbek yüksekliği ve α (rüzgar kayması)

ERA5 rüzgarı 100 m için veriyor, türbin göbeği daha alçakta. Yere yaklaştıkça rüzgar sürtünmeyle yavaşlar:

**v₂ = v₁ · (h₂ / h₁)^α**

- **α nasıl bulunur?** ERA5 hem 10 m hem 100 m hızı veriyor: α = ln(v₁₀₀ / v₁₀) ÷ ln(10). Kelmarsh ortalamasında v₁₀₀ = 7,35, v₁₀ ≈ 4,49 → α ≈ **0,214**. (Kodda α **her saat için ayrı** hesaplanıyor ve −0,2…0,8 aralığına kırpılıyor; 0,214 ortalama değer.)
- **75,2 m nereden?** Kelmarsh'ta 4 türbinin göbeği 78,5 m, 2'sininki 68,5 m: (4×78,5 + 2×68,5) ÷ 6 = **75,17 m**.
- **Örnek:** 0,752^0,214 = 0,941 → 7,35 × 0,941 = 6,91 m/s → ERA5 düzeltmesiyle 6,91 × 0,91 = **6,29 m/s** (v1 modelinin ortalama hızı tam bu).

### 2.5 Weibull dağılımı

Rüzgar hızlarının dağılımı genelde Weibull'a uyuyor. İki parametresi var:
- **c (ölçek):** "Tipik" hız. Büyüdükçe dağılım sağa kayar.
- **k (şekil):** Sivrilik. Büyük k, hızın hep ortalamaya yakın olduğu anlamına gelir.

Ortalama = c × Γ(1 + 1/k). Kelmarsh 100 m'de k = 2,45, c = 8,29 → 8,29 × Γ(1,408) = 8,29 × 0,887 = **7,35 m/s** (ERA5 ortalamasıyla aynı).

**Önemli gözlem:** Rüzgar zamanın yarısına yakınında 2–6 m/s arasında esiyor, ama bu saatler enerjinin sadece ~%12'sini getiriyor. Enerjinin ~%80'i 6–12 m/s'den geliyor (küp kuralının sonucu).

### 2.6 P50, P90 ve kantil

1000 olası yılı küçükten büyüğe sırala:
- **P50** = ortadaki değer (500. sıra): "normal yıl".
- **P90** = **100. sıradaki** değer: yılların %90'ı bundan iyi. "10 yılda bir gelen kötü yıl."

Bu sıralama işine **kantil** deniyor. Danışmanın "P90 kantilden hesaplanır" dediği şey bu. Bankalar krediyi P90'a bakarak verir: "kötü yılda bile borç ödenebilir mi?"

### 2.7 CV (değişim katsayısı) ve P90 kısayolu

**CV = standart sapma ÷ ortalama.** "Yıllar birbirinden ne kadar farklı?" sorusunun cevabı.

**Basit örnek (temsili):** 5 yıllık üretim 90, 110, 95, 105, 100 (ortalama 100).
1. Farklar: −10, +10, −5, +5, 0
2. Kareler: 100, 100, 25, 25, 0 → toplam 250
3. (n − 1)'e böl: 250 ÷ 4 = 62,5
4. Karekök: √62,5 = 7,9 → CV = 7,9 ÷ 100 = **%7,9**

**P90 kısayolu** (dağılım normale yakınsa):

**P90 ≈ P50 × (1 − 1,2816 × CV)**

1,2816, standart normal dağılımda alttaki %10'u ayıran nokta. **Örnek (v2.1 modeli):** P50 = 34.722, CV = 0,075 → 34.722 × (1 − 0,0961) = **31.385 MWh**. Modelin sıralamayla bulduğu değer 31.376.

**Sonuç:** P90'ı belirleyen şey CV. CV'yi yanlış tahmin eden model P90'ı da yanlış verir. A2'nin bütün sürüm hikâyesi CV'yi doğru tutturma uğraşı.

### 2.8 Brüt ve net

- **Brüt:** Kayıpsız teorik üretim (türbin hiç arızalanmasa, kablolarda kayıp olmasa).
- **Net:** Kalibrasyon, kullanılabilirlik kaybı (arıza/bakım) ve elektrik kaybı düşülmüş üretim. Karar net üretime göre verilir.

### 2.9 Veri kaynakları

| Kaynak | Ne | Neden kullanıyoruz |
|---|---|---|
| **ERA5** (Copernicus) | Dünyanın her noktası için 1940'tan bugüne saatlik rüzgar (yeniden analiz) | Her yerde var, ücretsiz, uzun. Ama tahmini; gerçek ölçümden sapabiliyor |
| **NASA POWER** (MERRA-2) | Aylık/günlük rüzgar, 10 m ve 50 m | ERA5'e çapraz kontrol. Desen aynı (aylık korelasyon 0,98–0,99), seviye farklı |
| **Kelmarsh SCADA** | Türbinlerin kendi 10 dakikalık kayıtları (hız, güç, enerji, kayıp) | "Cevap anahtarı": modelin gerçeğe ne kadar yakın olduğunu ölçmek için |
| **HoT metadata** | Türbin bilgileri (Zenodo) | HoT'un türbin parametreleri |

Bütün zamanlar **UTC**.

---

## 3. Kurulum ve veri

### 3.1 Ortam (bir kez)

```bash
cd ~/bitirme
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt     # cdsapi, pandas, numpy, scipy, statsmodels, matplotlib
```

Her oturumda: `cd ~/bitirme && source .venv/bin/activate`, sonra `python3 <script>.py`.

### 3.2 Repoda OLMAYAN iki şey

`.gitignore` bunları bilerek dışarıda bırakıyor:

| Eksik | Neden | Ne yapmalı |
|---|---|---|
| `data/` | Çok büyük (GB'lar) | Ekipten paylaşılan klasörü `~/bitirme/data/` altına koy. Ya da ERA5 ve Zenodo'dan kendin indir |
| `.cdsapirc` | Kişisel API anahtarı | Kendi Copernicus CDS hesabını aç, "ERA5 hourly time-series data on single levels" lisansını kabul et, anahtarı `~/.cdsapirc` dosyasına yaz. **Asla repoya koyma, kimseyle paylaşma** |

Sadece `data/processed/` elindeyse indirme script'leri dışındaki çoğu script çalışır.

### 3.3 `data/` klasörünün yapısı

```
data/
  raw/                     ham ERA5 zip'leri
  kelmarsh/                Kelmarsh SCADA (Zenodo'dan; yıllık klasörler + Kelmarsh_WT_static.csv)
  g1_fizibilite_ozet.csv   saha özet tablosu
  processed/
    era5_<saha>_2005_2024.csv          temiz ERA5 (ws100, alpha, yoğunluk...)
    nasa_<saha>_2005_2024.csv          NASA POWER aylık
    kelmarsh_ampirik_guc_egrisi.csv    referans güç eğrisi (2017–2024)
    kelmarsh_ampirik_guc_egrisi_2016.csv   eski eğri (yedek)
    kelmarsh_scada_saatlik_2016_2024.csv   gerçek üretim, saatlik
    kelmarsh_scada_yillik_2016_2024.csv    gerçek üretim, yıllık özet
    kelmarsh_scada_ara/<yil>.csv       yıl yıl ara sonuçlar
    a2/  a2_v2/  a2_sarima/  a2_kuyruk/  a2_model/  a2_backtest/  a2_belirsizlik/  a1/
```

---

## 4. Dosya haritası

| Script | Ne yapar | Girdi → Çıktı | Adım |
|---|---|---|---|
| `era5_deneme_indirme.py` | 1 nokta × 1 yıl ERA5 indirir; hız, yön, α, yoğunluk hesaplar | CDS → `data/raw`, `data/processed` | 1 |
| `g1_veri_fizibilite.py` | Aday sahalar için 20 yıllık ERA5 + NASA POWER, özet tablo | CDS, NASA → `g1_fizibilite_ozet.csv` | 2 |
| `kelmarsh_scada_analiz.py` | 2016 SCADA: üretim, CF, ilk güç eğrisi, ERA5 karşılaştırması | `data/kelmarsh` → `kelmarsh_*.csv` | 3 |
| `a2_arma_deneme.py` | **v1:** karekök + sin/cos + saatlik ARIMA + Monte Carlo | ERA5 → `a2/` | 5 |
| `a2_aylik_katman.py` | **v2 / v2.1:** aylık katman + kantil eşleme | ERA5 → `a2_v2/` | 6 |
| `a2_sarima.py` | SARIMA ile sin/cos karşılaştırması | ERA5 → `a2_sarima/` | 7 |
| `a2_kuyruk.py` | Şok tipi: normal / bootstrap / blok bootstrap | ERA5 → `a2_kuyruk/` | 8 |
| `a2_model.py` | **Referans A2 modeli**, iki saha | ERA5 → `a2_model/` | 9 |
| `kelmarsh_scada_birlestir.py` | 2016–2024 SCADA'yı temizleyip saatlik/yıllık birleştirir | `data/kelmarsh` → `kelmarsh_scada_*` | 10 |
| `guc_egrisi_guncelle.py` | Güç eğrisini 2017–2024 verisiyle yeniler | `kelmarsh_scada_ara` → güç eğrisi CSV'leri | 10 |
| `a2_backtest.py` | Model görmediği yılları tahmin edebiliyor mu? | `a2_model` + SCADA → `a2_backtest/` | 11 |
| `a2_belirsizlik.py` | Kalibrasyon, kayıp, ERA5 hatası → net P50/P90 (1, 10, 20 yıl) | `a2_model` + `a2_backtest` → `a2_belirsizlik/` | 12 |
| `a1_model.py` | **A1:** aylık Weibull + formül; A2 ile karşılaştırma | aynı → `a1/` | 13 |
| `docs/proje-gezgini/` | Sonuçları gösteren 14 sayfalık site | `data/processed` → `veri.json` | 14 |

---

## 5. Adım adım süreç

Her adım aynı düzende: **Amaç → Neden → Nasıl → Script → Sonuç → Ders → Kendini test et.**

---

### Adım 1 — Kurulum ve ilk ERA5 denemesi (23 Kasım)

**Amaç:** ERA5'ten veri çekebildiğimizi göstermek.

**Neden:** Bütün zincir ERA5 üzerine kurulu. İndirme çalışmıyorsa hiçbir şey çalışmaz.

**Nasıl:**
1. Copernicus CDS hesabı açıldı, veri setinin lisansı kabul edildi, API anahtarı `~/.cdsapirc`'ye yazıldı.
2. `reanalysis-era5-single-levels-timeseries` veri setinden tek bir nokta için u10, v10, u100, v100, 2 m sıcaklık ve yüzey basıncı indirildi.
3. Hız u/v bileşenlerinden bulundu: **hız = √(u² + v²)**. Ardından yön, α ve hava yoğunluğu (ρ = basınç ÷ (287,05 × sıcaklık)) hesaplandı.

**Script:** `python3 era5_deneme_indirme.py --lat 40.15 --lon 26.40 --yil 2023 --ad canakkale`

**Sonuç:** Çanakkale 2023 denemesi: 100 m'de ortalama 6,66 m/s, α 0,165.

**Ders:** u/v bileşeni "rüzgar ne yöne ve ne hızla esiyor" bilgisini iki sayıyla taşıyor; hızı ikisinden hesaplıyoruz.

**Kendini test et:**
- u = 3, v = 4 m/s ise hız kaçtır? (Cevap: 5 m/s)
- `.cdsapirc` neden repoya girmiyor?

---

### Adım 2 — G1 veri fizibilitesi (23 Kasım)

**Amaç:** Aday sahalar için 20 yıllık (2005–2024) rüzgar verisini toplamak ve sahaları karşılaştırmak.

**Neden:** Saha ve türbin seçmeden önce "bu sahalarda veri tam mı, rüzgar ne kadar, yıldan yıla ne kadar oynuyor?" sorularına cevap lazım.

**Nasıl:** Her saha için ERA5 saatlik + NASA POWER aylık veri çekilip ortalama hız, Weibull k/c, α, CV, en zayıf/güçlü yıl hesaplandı.

**Script:** `python3 g1_veri_fizibilite.py --sahalar kelmarsh hill_of_towie` (`--sadece-isle`: indirmeden var olan dosyalarla)

**Sonuç:**
- Veri tam: 175.320 saat.
- Kelmarsh 100 m: 7,35 m/s, k 2,45 / c 8,29, α 0,214, yıllık hız CV %3,6, en zayıf yıl 2010 (6,83).
- HoT 100 m: 7,22 m/s, k 2,28 / c 8,15, α 0,206, CV %4,1, en zayıf yıl 2021 (6,71).
- NASA, 10 m'de %10–22 daha yüksek ama aylık desen aynı (korelasyon 0,98–0,99).
- Kaba üretim CV %8,3–8,5 → tek yıllık P90 ≈ P50'nin ~%11 altı.

**Ders:** Hız CV'si %3,6 ama üretim CV'si ~%8. Küp kuralı yüzünden **üretim hızdan ~2 kat daha fazla oynuyor.**

**Kendini test et:**
- Hız CV'si %3,6 iken üretim CV'si neden ~2 katı?
- NASA ile ERA5'in seviyesi farklı ama korelasyonu 0,98. Bu ne anlama gelir?

---

### Adım 3 — Kelmarsh SCADA ilk analiz (23 Kasım)

**Amaç:** Gerçek bir santralin üretimini görmek, güç eğrisini çıkarmak, ERA5'in ne kadar doğru olduğunu ölçmek.

**Neden:** ERA5'e güvenebilir miyiz? Bunu ancak gerçek ölçümle karşılaştırarak bilebiliriz.

**Nasıl:**
1. 6 türbinin 10 dakikalık SCADA verisi okundu (Mayıs–Aralık 2016).
2. Normal çalışma kayıtlarından ampirik güç eğrisi çıkarıldı.
3. Nasel anemometresinin (türbinin üstündeki ölçüm aleti) hızı, göbek yüksekliğine taşınmış ERA5 ile karşılaştırıldı.

**Script:** `python3 kelmarsh_scada_analiz.py`

**Sonuç:**
- CF %23,7 (2016 ortalamanın ~%3 altında, zayıf bir yıldı), kayıp %1,5.
- Nasel ortalama **5,73 m/s**, ERA5 **6,30 m/s** → oran 5,73 ÷ 6,30 = **0,91**. ERA5 rüzgarı ~%10 fazla gösteriyor.
- Korelasyon saatlik 0,91, günlük 0,98. Desen çok iyi tutuyor, sadece seviye yüksek.
- **Düzeltmesiz ERA5 üretimi %35 fazla tahmin ediyor** (küp kuralı: 1,10³ ≈ 1,33). Oranla düzeltince hata %8,5'e iniyor.

**Ders:** Bütün projenin ilk büyük dersi: **ERA5'e körü körüne güvenilmez.** Koddaki `OLCUM_ORANI = 0.91` buradan geliyor.

**Kendini test et:**
- ERA5 hızı %10 fazla gösterirse üretim neden %10 değil de ~%33–35 fazla çıkar?
- Korelasyon yüksek ama seviye yanlışsa hangi düzeltme yeterli olur?

---

### Adım 4 — Danışman görüşmesi (25 Kasım): yöntemin çerçevesi

Danışmanın mesajı:
- P90, üretilen çok sayıda senaryonun **kantilinden** hesaplanır. Asıl iş bu senaryoları üretmek.
- Bunun için verinin arkasındaki **veri üreten süreci** (data generating process) bulmak gerekir.
- "Bugünkü değer neyse gelecek de odur" demek düz bir çizgi verir. Risk analizinde gelecek **stokastik** olarak, yani rastgelelik içeren patikalar hâlinde üretilmeli.
- Taban yöntemler: ARIMA, SARIMA ve sinüs/kosinüs gibi deterministik terimler.

**Dört adım** (A2'nin bütün yapısı buradan çıktı):
1. Geçmiş veriye bak, hangi modele uyduğunu tespit et.
2. Parametreleri geçmiş veriden tahmin et.
3. Modelin geçmişi açıklayıp açıklamadığını kontrol et.
4. Açıklıyorsa geleceği simüle et.

**Neden 20 gerçek yıl yetmiyor?** 20 sayıdan bir P90 çıkarmak, 20 kere zar atıp "6 gelme olasılığı" tahmin etmek gibi; çok gürültülü. Bir **rüzgar simülatörü** kurup 1000 yıl üretirsek P90 çok daha sağlam çıkar. Simülatörün iyi olup olmadığının ölçüsü: ürettiği yılların gerçek yıllardan ayırt edilemeyecek kadar onlara benzemesi.

---

### Adım 5 — A2 v1: saatlik ARIMA (4 Aralık)

**Amaç:** İlk rüzgar simülatörünü kurmak.

**Fikir: rüzgarı parçalara ayırmak.** Hava sıcaklığını düşün: bugünkü sıcaklık = mevsim normali + bugünkü rastgele sapma. Rüzgar için de:

**x = √v = m(t) + s(t) · z_t**

| Sembol | Ne | Benzetme |
|---|---|---|
| √v | Hızın karekökü | — |
| m(t) | Takvim kısmı: bu mevsimin bu saatinde normalde ne eser | mevsim normali |
| s(t) | O mevsimde rüzgarın ne kadar oynak olduğu | kışın hava daha değişken |
| z_t | O saatin saf rastgele kısmı | "bugün biraz serin" |

**5a. Karekök neden?** Rüzgar dağılımı **sağa çarpık**: çoğu saat 3–8 m/s, arada bir 20 m/s'lik fırtına. ARIMA simetrik verilerle iyi çalışıyor. Karekök büyük değerleri daha çok küçültür:

| Hız | 2 | 5 | 8 | 12 | 20 |
|---|---|---|---|---|---|
| √hız | 1,41 | 2,24 | 2,83 | 3,46 | 4,47 |

Çarpıklık 0,55'ten −0,19'a indi. (Box-Cox testi en iyi kuvvet için λ = 0,62 dedi; 0,5'e yakın, karekök sade olduğu için seçildi.)

**5b. m(t): takvim kısmı (sin/cos).** Mevsimler bir dalga gibi: kışın tepe, yazın dip. Kosinüs de tekrar eden düzgün bir dalga. Basit hâli (temsili):

m = 2,45 + 0,17 × cos(2π × (gün − 15) / 365)

- 15 Ocak: m = 2,62 → 2,62² = 6,86 m/s
- 15 Temmuz: m = 2,28 → 2,28² = 5,20 m/s

Kodda (`fourier_tasarim`) 13 terim var: sabit + yıllık 2 harmonik (4 terim) + günlük 2 harmonik (4) + yıllık × günlük etkileşim (4). "2 harmonik", yılda 1 tur ve 2 tur atan iki dalga demek; ikincisi şeklin simetrik olmayan kısımlarını yakalıyor. Etkileşim terimi "kışın gün içi döngü yazdakinden farklı" diyebilmek için var. Katsayılar en küçük kareler yöntemiyle bulunuyor.

**Bulgu:** Takvim kısmı √hız oynamasının sadece **%7,3**'ünü açıklıyor. Rüzgarın büyük kısmı takvimle bilinemiyor; asıl iş rastgele kısımda.

**5c. z: standartlaştırma.** z = (√v − m) ÷ s. s'ye bölmek, "normalden kaç birim saptı" sorusunu her mevsimde aynı anlama getiriyor (sınav notunu sınıf ortalamasına göre standartlaştırmak gibi). Örnek (temsili): √v = 2,40, m = 2,72, s = 0,21 → z = −0,32 ÷ 0,21 = −1,52.

**5d. z'nin hafızası: ACF.** Şu an 10 m/s esiyorsa bir saat sonra 2 m/s esmesi olası değil. **ACF** "seri k saat kaydırılınca kendisine ne kadar benziyor?" diye soruyor (1 = aynı, 0 = ilgisiz).
- ACF(1 saat) = 0,975, ACF(24 saat) = 0,34, ACF(72 saat) ≈ 0,1. Hafıza ~2–3 gün.

**5e. PACF: kaç saat geriye bakmalı?** PACF "aradaki saatleri zaten biliyorken, k saat öncesi **ek** bilgi veriyor mu?" diye soruyor.
- Benzetme: Ali → Veli → Ayşe dedikodu zinciri. Ayşe'nin anlattığı Ali'ninkine benzer (ACF yüksek), ama Veli'yi zaten biliyorsan Ali'ye sormak yeni bir şey öğretmez (PACF ≈ 0).
- PACF(1) = 0,97, PACF(2) = −0,36, sonrası ≈ 0. **"Son 2 saate bakmak yeterli" → AR(2).**
- 2 saat önceki değer **eğilimi** veriyor. İki durum karşılaştırması (aynı son saat 0,5): 2 saat önce 0,3 ise (artıyor) tahmin 0,54; 2 saat önce 0,7 ise (azalıyor) tahmin 0,43.

| Model tipi | ACF | PACF |
|---|---|---|
| AR(p) | Yavaş azalır | p'den sonra aniden kesilir |
| MA(q) | q'dan sonra kesilir | Yavaş azalır |

**5f. ARIMA(p, d, q).**
- **AR(p):** Bu saat, son p saatin ağırlıklı toplamı ("geçmişe bak").
- **I(d):** Seri durağan değilse kaç kez fark alınacağı.
- **MA(q):** Son q saatin sürprizinin (şokun) kalıntısı.
- **e (şok / inovasyon):** Her saatin tahmin edilemeyen yeni sürprizi; rastgeleliğin kaynağı.

**5g. d = 0: durağanlık.** Durağan seri bir ortalamanın etrafında dolanır, kaçıp gitmez (tasmalı köpek). Durağan olmayan seri kaçıp gidebilir (kaçmış köpek).
- **ADF testi** "seri durağan değil" varsayımıyla başlar: −20,82 (p ≈ 0) → **reddedildi**.
- **KPSS testi** "seri durağan" varsayımıyla başlar: 0,335 (p ≥ 0,10) → **reddedilemedi**.
- İkisi de "durağan" diyor → **d = 0.** ARIMA(p,0,q) = ARMA(p,q).

**5h. BIC ile model seçimi.** BIC = −2 × (uyum) + (parametre sayısı) × ln(n). Küçük olan kazanır. Gereksiz parametreyi cezalandırıyor (ezberci model geleceği kötü üretir). v1'de son 5 yıl üzerinde p = 1–4, q = 0–2 denendi → **ARIMA(3,0,2)**.

**5i. Kontroller.** Artıklarda ACF(1) ≈ 0 (hafıza yakalanmış). Ljung-Box testi küçük ilişkiler buldu (175 bin gözlemde beklenir). Artıklar **kalın kuyruklu** (fazla basıklık 11,2); bu Adım 8'in konusu.

**5j. Simülasyon.** 1000 yıl × 8.760 saat z üret → √v = m + s·z → kare al → güç eğrisi → 6 türbin → yıllık AEP → sırala → P50/P90.

**Script:** `python3 a2_arma_deneme.py` (`--yil 200` hızlı deneme; `--oran 1` düzeltmesiz)

**Sonuç:**
- Geçmiş ve simülasyon ortalama hızı 6,29 / 6,29; Weibull k 2,40 / 2,35. Saatlik davranış iyi.
- **P50 34.504, P90 32.040 MWh (−%7,1).**
- **Sorun:** Yıllık üretim CV'si simülasyonda **%5,8**, gerçekte **%7,5**. P90 iyimser.

**Neden?** Saatlik modelin hafızası 2–3 gün. Bir yıl ~120 bağımsız parçadan oluşuyor gibi davranıyor ve bunların ortalaması hep ortalamaya yakın çıkıyor (120 zarın ortalaması hep 3,5'e yakındır). Gerçekte ise "bütün ay rüzgarsız geçti" gibi haftalar süren durumlar var.

**Kendini test et:**
- Neden karekök alıyoruz?
- ACF ile PACF'nin farkı nedir? PACF'nin 2'den sonra kesilmesi ne söyler?
- ADF ve KPSS neden ters varsayımlarla başlıyor?
- v1'in P90'ı neden iyimser?

---

### Adım 6 — A2 v2 ve v2.1: aylık katman + kantil eşleme (4 Aralık)

**Amaç:** Yıllar arası oynamayı (CV %7,5) yakalamak ve ortalamayı düzeltmek.

#### v2: aylık katman

**Model:** **√v = m(t) + a_ay + s(t) · z_t**

**a_ay** "bu ay normalden ne kadar rüzgarlı?" sapması; ay boyunca sabit.

**Nasıl hesaplandı?**
1. 240 ayın (20 yıl × 12) her biri için: ay ortalaması − o takvim ayının 20 yıllık ortalaması. Örnek (temsili): Ocak 2015 = 2,85, Ocak ortalaması 2,62 → a = +0,23.
2. Takvim ayının kendi std'sine bölündü (kış ayları daha oynak).
3. Ardışık ayların benzerliği ACF(1 ay) = −0,01, yani yok. BIC de **ARIMA(0,0,0)** seçti: aylar bağımsız (beyaz gürültü).
4. **Sağlama:** Aylık std 0,159 → 12 bağımsız ayın ortalamasının std'si 0,159 ÷ √12 = **0,046**. Gerçek yıllık std **0,045**. Tutuyor; yıllar arası farkın tamamı aylardan geliyor, ayrıca yıllık bir katman gerekmedi.

**Çift sayma düzeltmesi:** Saatlik ARIMA zaten biraz aylık oynama üretiyor. Gerçek aylık sapmanın tamamını eklersek o kısım iki kere sayılır. **Varyanslar** (karelerden) çıkarılıyor:
√(0,159² − 0,11²) = √(0,0253 − 0,0121) = **0,115** (temsili). Kodda bu her takvim ayı için yapılıp tek yıllık sin/cos ile yumuşatılıyor → net aylık std Temmuz 0,07, Ocak 0,14.

**Yan etki:** Saatlik model ARIMA(3,0,2)'den **ARIMA(2,0,1)**'e sadeleşti; v1'deki fazla terimler aylık oynamayı yakalamaya çalışıyormuş.

**Sonuç (v2):** CV **%7,5** (gerçekle aynı), P90 31.042 MWh (**−%9,6**). KS p = 0,58. v1, P90'ı ~%3 iyimser gösteriyormuş.

#### v2.1: kantil eşleme

**Problem:** Ortalama üretim gerçekten %1,5 düşük çıktı. Karekök sağa çarpıklığı biraz fazla düzeltmiş, z hafif **sola** çarpık kalmış (−0,33). ARIMA'nın normal varsayımı bunu kaybettirip üretimi aşağı çekiyordu.

**Çözüm:** İki cetvel benzetmesi. ARIMA, z'nin **normal skoru** g üzerinde kurulur (g = Φ⁻¹(sıra / (n+1))). Simülasyonda üretilen g'nin **sırası** alınır ve gerçek z'lerin **aynı sıradaki değerine** çevrilir. Sırayı modelden, değeri gerçekten alıyoruz.

| Yüzdelik | %1 | %10 | %50 | %90 | %99 |
|---|---|---|---|---|---|
| Normal (model) | −2,33 | −1,28 | 0 | +1,28 | +2,33 |
| Gerçek z (temsili) | −2,60 | −1,35 | +0,05 | +1,22 | +2,10 |

Model −1,28 üretirse (%10'luk nokta) gerçek cetvelde %10'luk nokta olan −1,35 kullanılır.

**Denenen alternatifler:** Box-Cox λ 0,62 (%−0,6), λ 0,7 (iyi sonuç ama λ elle ayarlanmış). Kantil eşleme ayarsız çalıştığı için seçildi.

**Sonuç (v2.1):** Ortalama hatası %−1,51 → **%−0,37**. **P50 34.722, P90 31.376 MWh (−%9,6)**, CV 0,075, KS p = 0,80.

**Script:** `python3 a2_aylik_katman.py`

**Kendini test et:**
- Aylık katman olmadan P90 neden iyimser çıkıyor?
- 0,159 ÷ √12 hesabı neyi kanıtlıyor?
- Çift sayma düzeltmesinde neden std'ler değil varyanslar çıkarılıyor?
- Kantil eşlemede "sırayı modelden, değeri gerçekten almak" ne demek?

---

### Adım 7 — SARIMA karşılaştırması (4 Aralık)

**Amaç:** Günlük döngü için sin/cos mu, SARIMA'nın 24 saatlik mevsimsel terimi mi daha iyi?

**Neden:** Danışman SARIMA'yı taban yöntemler arasında saymıştı. SARIMA günlük döngüyü sabit bir kalıp vermek yerine "dün aynı saatte ne oldu?" diye veriden öğreniyor.

**Nasıl:** Üç model (hepsinde karekök, yıllık sin/cos, aylık katman, kantil eşleme; son 2 yıl verisiyle):
- **A:** günlük sin/cos + ARIMA(2,0,1)
- **B:** günlük terim yok + SARIMA(2,0,1)(P,0,Q)₂₄
- **C:** günlük sin/cos + SARIMA(2,0,1)(1,0,1)₂₄

**Script:** `python3 a2_sarima.py` (birkaç dakika sürer)

**Sonuç:**
- BIC SARIMA(2,0,1)(1,0,1)₂₄ seçti. Mevsimsel katsayılar **Φ ≈ 1,00** ve **Θ ≈ −0,99**.
- Geçmişe uyum daha iyi (artık ACF(24) 0,089 → 0,045).
- **Ama simülasyon patladı:** Φ ≈ 1, "bugünkü 14:00 = dünkü 14:00 + şok" demek. Şoklar sönmüyor, birikiyor; bu bir **rastgele yürüyüş** (kaçmış köpek). B ve C'de CV **%19**, P90 **−%23–24**. A ise −%8,9.
- B günlük profili hiç üretemiyor.
- Kurulum süresi: sin/cos 0,8 sn, SARIMA 26–34 sn.

**Yorum:** Φ → 1 ve Θ → −1 birbirini götürüyor; geriye "her gün aynı sabit kalıp" kalıyor. Bu, mevsimselliğin **rastgele değil deterministik** olduğunun klasik işareti. Yani sin/cos zaten doğru seçimmiş.

**Yan not:** Geçmiş günlük profilde 10 UTC'de keskin düşüş ve 21–22 UTC'de sıçrama var. Büyük olasılıkla ERA5'in 12 saatlik veri asimilasyonu pencerelerinden kaynaklanan yapay bir süreksizlik; AEP'ye etkisi önemsiz.

**Ders (projenin en önemli dersi):** **Geçmişe iyi uyan model, iyi veri üreten model olmak zorunda değil.** Danışmanın 3. adımı (simülasyonu geçmişle karşılaştırmak) bu yüzden şart.

**Kendini test et:**
- Φ ≈ 1 neden simülasyonu patlatır?
- BIC SARIMA'yı tercih etti ama biz neden sin/cos'u seçtik?

---

### Adım 8 — Kalın kuyruk denemesi (4 Aralık)

**Amaç:** ARIMA'nın şokları (her saatin "zar atışı") normal dağılımdan mı gelmeli?

**Neden:** Şoklar kalın kuyruklu (fazla basıklık ~8) ve **kümeli**: fırtınalı haftada şoklar hep büyük, sakin haftada hep küçük (|e| ACF 1 saat 0,32, 1 hafta 0,09).

**Basıklık** kuyruk kalınlığını, yani aşırı olayların ne sıklıkla görüldüğünü ölçüyor. Normal dağılımda fazla basıklık 0.

**Üç seçenek:**
- **Normal:** e ~ N(0, σ²).
- **Bootstrap:** Gerçek şoklardan tek tek rastgele çekim. Kuyruk doğru gelir ama kümeleme kaybolur.
- **Blok bootstrap:** Gerçek şoklardan **1 haftalık (168 saat) bloklar** kesip rastgele sırayla yapıştırmak. Kuyruk da kümeleme de korunur. Benzetme: şarkıları tek tek karıştırmak yerine albüm albüm karıştırmak.

**Script:** `python3 a2_kuyruk.py`

**Sonuç** (saatlik hız değişimi, yani rampa; sırasıyla geçmiş / normal / bootstrap / blok):
- Fazla basıklık: 4,68 / 0,44 / 6,78 / **4,92**
- |Δv| ACF 1 saat (kümeleme): 0,347 / 0,152 / 0,174 / **0,345**
- P90: — / 31.481 / 31.395 / 31.194 MWh

Blok bootstrap rampaları birebir tutturuyor. P90 farkları ise Monte Carlo gürültüsü içinde (normal ile blok arasındaki fark 287 MWh, %95 aralık −140…+615).

**Kaç senaryo yeterli?** 1000 yılda P90'ın kendi hatası ±%0,4–0,5. Hata 1/√n ile küçüldüğü için ±%0,15 için ~10.000 yıl gerekir. Ön fizibilite için 1000 yeterli.

**Ders:** Şok tipi P90'ı %1'den az etkiliyor (model sağlam). Ama saatlik senaryoların gerçekçi olması ileride saatlik fiyat ve kısıntı hesabı için önemli. **Varsayılan: blok bootstrap.**

**Kendini test et:**
- Neden tek tek değil de haftalık bloklarla karıştırıyoruz?
- P90 değişmiyorsa blok bootstrap'a neden gerek var?

---

### Adım 9 — Referans model: `a2_model.py` (4 Aralık)

**Amaç:** Bütün parçaları tek, bağımsız bir script'te toplamak ve ikinci sahada da denemek.

**Bileşenler:** karekök + yıllık/günlük sin/cos + aylık katman (ARIMA, BIC ile) + çift sayma düzeltmesi + saatlik ARIMA (normal skor üzerinde, p 1–3, q 0–2, BIC, son 5 yıl) + ADF/KPSS + kantil eşleme + 1 haftalık blok bootstrap.

**Bir sahte yıl nasıl üretiliyor?**
1. 12 ay için rastgele aylık sapma çek (a_ay).
2. 8.760 saat için şok çek (geçmişten haftalık bloklar).
3. Şokları ARIMA'dan geçir (hafıza ekle) → g.
4. Kantil eşleme: g → z.
5. √v = m + a + s·z, karesini al → saatlik hız.
6. Güç eğrisi → topla → × türbin sayısı → yıllık üretim (MWh).

Bu 1000 kez tekrarlanıyor → 1000 sayı → sırala → P50, P90. 1–4 her yıl farklı (rastgele), 5–6 her yıl aynı (sabit kural).

**HoT'un güç eğrisi:** HoT SCADA'sı henüz yok, bu yüzden Kelmarsh eğrisi **özgül güce** göre ölçeklendi. Özgül güç = nominal güç ÷ rotor alanı:
- MM92: 2.050.000 W ÷ (π × 46²) = 2.050.000 ÷ 6.648 = 308 W/m²
- SWT-2.3-82: 2.300.000 ÷ (π × 41²) = 2.300.000 ÷ 5.281 = 436 W/m²
- Hız ölçeği: (436 / 308)^(1/3) = **1,122**; güç ölçeği: 2.300 / 2.050.

HoT'ta ERA5 düzeltmesi yok (oran 1,0). Bu yüzden HoT'un **mutlak** üretimi kaba, ama **göreli** sonuçları (CV, P90/P50) geçerli.

**Script:** `python3 a2_model.py` (iki saha, ~1–2 dk/saha) · `--saha kelmarsh` · `--yil 5000`

**Sonuç (1000 yıl, brüt):**

| | Kelmarsh | Hill of Towie |
|---|---|---|
| Aylık / saatlik katman | ARIMA(0,0,0) / ARIMA(2,0,1) | ARIMA(0,0,0) / ARIMA(2,0,2) |
| ADF / KPSS | −22,66 / 0,007 | −22,67 / 0,006 |
| AEP CV geçmiş / sim | 0,075 / 0,075 | 0,084 / 0,079 |
| Ortalama AEP farkı | %−0,6 | %−1,3 |
| KS p | 0,84 | 0,70 |
| **P50** | **34.796 MWh** | **115.936 MWh** |
| **P90** | **31.404 MWh** (%95: 31.233–31.576) | **104.941 MWh** |
| P90 / P50 − 1 | **−%9,7** | **−%9,5** |
| CF | %32,2 | %27,5 (kaba) |

**Kontrol (simülasyon ÷ gerçek; 1,00 = aynı):** ortalama hız 0,994; Weibull k 1,02; aylık CV 0,98; yıllık CV 1,09; rampa büyüklüğü 1,02; rampa kümelenmesi 0,99. **Tek zayıf nokta: ACF 48 saat 0,77** (2–4 günlük hafıza biraz eksik).

**KS testi** "gerçek 20 yıl ile 1000 sahte yıl aynı dağılımdan mı?" diye soruyor. p = 0,84: fark olduğuna dair işaret yok (p < 0,05 olsaydı "farklı" derdik).

**Ders:** Aynı yapı ikinci sahada ayar gerektirmeden çalıştı (BIC sadece saatlik q'yu 1'den 2'ye çıkardı). İki sahada da sadece hava şansından gelen P90 ≈ P50'nin %9,5–10 altında.

**Kendini test et:**
- Bir sahte yılın üretimindeki 6 adımı sırayla say.
- HoT'un P50'si neden "kaba" ama P90/P50'si güvenilir?
- 1,122 sayısı nereden geliyor?

---

### Adım 10 — Gerçek üretim 2016–2024 ve güç eğrisi güncellemesi (4 Aralık)

**Amaç:** Modeli Kelmarsh'ın gerçek üretimiyle kalibre etmek.

**Nasıl:** 2016–2024 SCADA yıl yıl okunup temizlendi ve saatlik/yıllık özetlere indirildi.

**Karşılaşılan veri sorunları (gerçek hayatta veri hep kirli):**
1. 2023 ve 2024 dosyaları (~2,9 GB/türbin) aynı yılı **~41 kez tekrar ediyor**. Her zaman damgası için kolon başına ilk dolu değer alındı.
2. Kolon adlarında virgül var ("Wind speed, Minimum (m/s)"); düz `split(",")` kolonları kaydırıyor. Başlık `csv` modülüyle ayrıştırıldı; satır ve başlık kolon sayısı tutmazsa script hata veriyor.
3. Bellek sınırlı olduğu için 477 kolonlu dosyadan sadece gereken kolonlar okunuyor. Script yıl yıl çalışabiliyor (`--yil`) ve ara sonuçları saklıyor.

**Script:** `python3 kelmarsh_scada_birlestir.py` (`--yil 2023` tek yıl, `--yeniden` ara sonuçları yok say)

**Yıllık net üretim (MWh) / CF / kayıp oranı:**

| 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 |
|---|---|---|---|---|---|---|---|
| 32.557 / %30,2 / %0,9 | 30.192 / %28,0 / %6,2 | 30.897 / %28,7 / %0,0 | 36.500 / %33,8 / %2,0 | 27.909 / %25,9 / %4,9 | 29.325 / %27,2 / %6,0 | 31.517 / %29,3 / %3,9 | 30.415 / %28,2 / %3,5 |

Ortalama: 249.312 ÷ 8 = **31.164 MWh/yıl.** En iyi yıl 2020, en kötü 2021; aradaki fark ~%30.

**Güç eğrisi güncellemesi (`guc_egrisi_guncelle.py`):**
- 2016 (ilk işletme yılı) eğrisi bütün yıllardan düşük: 12–16 m/s'de ~1.960 kW'ta kalıyor (nominal 2.050'ye ulaşmıyor), 9–11 m/s'de %3–6 düşük. Muhtemelen devreye alma döneminde güç sınırlandı.
- Yeni referans eğri 2017–2024 normal çalışmadan (1.403.373 kayıt, 0,5 m/s kutular, kutu başına en az 20 kayıt). 2016'ya göre %4–10 yüksek. Örnekler: 8,25 m/s'de 1.164 → 1.229 kW; 11,25 m/s'de 1.892 → 2.027 kW.
- Eski eğri `kelmarsh_ampirik_guc_egrisi_2016.csv` olarak saklandı. `kelmarsh_ampirik_guc_egrisi.csv` artık yeni eğriyi içeriyor.
- Nominal gücün yarısına ulaşılan hız 2016'da 7,84, 2021–22'de 7,67 m/s. Anemometrenin yıllar içinde kaydığıyla tutarlı.

**Hava yoğunluğu da test edildi:** ERA5 yoğunluğuyla eşdeğer hız kullanmak AEP'yi Kelmarsh'ta %−0,01, HoT'ta %−0,10 değiştiriyor. Önemsiz olduğu için uygulanmadı.

**Kendini test et:**
- Neden 2016 eğrisini değil 2017–2024 eğrisini kullanıyoruz?
- En iyi ve en kötü yıl arasındaki %30'luk fark P90 kavramı açısından ne anlatıyor?

---

### Adım 11 — Backtest: model görmediği yılları tahmin edebiliyor mu? (4 Aralık)

**Amaç:** Modeli **sadece eski verilerle** kurup saklanan yıllarda ne kadar isabet ettiğine bakmak. Cevap anahtarını görmeden girilen sınav.

**İyi bir modelden beklentiler:** Test yıllarının ~%80'i P10–P90 aralığına düşmeli, ~%10'u P90 altında kalmalı. Daha fazlası P90 altında kalıyorsa model iyimser, daha azı kalıyorsa kötümser.

**A) Zaman çapraz doğrulaması** (2005–14 ile kur → 2015–24'ü test et, sonra tersini; saha başına 20 test yılı):

| | Aralık içinde | P90 altında | Beklenen |
|---|---|---|---|
| Kelmarsh | 0,75 (15/20) | 0,10 (2/20) | 0,80 / 0,10 ✓ |
| HoT | 0,60 (12/20) | 0,20 (4/20) | 0,80 / 0,10 ? |

**HoT'taki 4/20 kötü mü?** Binom olasılığıyla kontrol: model doğruysa her yılın P90 altında kalma olasılığı p = 0,1. 20 yılda ≥ 4 böyle yıl görme olasılığı = 1 − (0,122 + 0,270 + 0,285 + 0,190) = **0,133**. %5 eşiğinin üstünde, yani **istatistiksel olarak anlamlı değil.**

- **PIT** (gerçekleşen değerin tahmin dağılımındaki yüzdeliği), 40 yıl için KS p = 0,65: kalibrasyon reddedilmiyor.
- **CRPS** (olasılıksal tahmin hatası; küçük olan iyi): Kelmarsh'ta A2 1.460 = basit normal dağılım 1.460 < eğitim yıllarının kendisi 1.673.

**B) Gerçek üretim testi:** Sadece 2005–14 rüzgarı + 2016 kalibrasyonuyla 2017–24'ün gerçek net üretimi tahmin edildi.
- 8 yılın **6'sı** aralık içinde (beklenen 6,4); **1'i** P90 altında (2021; beklenen 0,8). ✓
- P50 ortalamada %+2,3 iyimser. Sebep o zamanki kayıp varsayımı (%1,5); gerçek %3,4.
- **Hindcast** (o yılın gerçek ERA5'i biliniyorsa): hata ortalama %+0,6, std %2,3. **Fizik kısmı sağlam.**

**Yıllık kalibrasyon katsayısı** k = gerçek brüt ÷ tahmin: 2016 0,934 · 2017 0,942 · 2018 0,997 · 2019 0,933 · 2020 0,940 · 2021 0,949 · 2022 0,933 · 2023 0,952 · 2024 0,935.

**Script:** `python3 a2_backtest.py` (önce `kelmarsh_scada_birlestir.py` çalışmış olmalı)

**Dürüst bulgu:** Sadece **yıllık toplam** söz konusuysa A2, 10 yılın ortalaması ve std'siyle kurulan basit bir normal dağılımdan daha iyi değil, aynı düzeyde. A2'nin katkısı başka yerde: saatlik tutarlı senaryolar, doğrusal olmayan zincirden doğru yayılım, varyansın katmanlara ayrılması ve basit varsayımların doğrulanması.

**Kendini test et:**
- Neden %80 ve %10 bekliyoruz?
- 4/20'nin anlamlı olmadığını nasıl gösterdik?
- Backtest B'de kalibrasyon için 2016 kullanılıyor, 2017–24 kullanılmıyor. Neden?

---

### Adım 12 — Toplam belirsizlik: `a2_belirsizlik.py` (4–6 Aralık)

**Amaç:** Hava şansının yanına diğer belirsizlikleri de ekleyip **net** P50/P90'ı 1, 10 ve 20 yıllık ufuk için bulmak.

**İki tür belirsizlik:**
- **Yıldan yıla değişen** (hava şansı, o yılın arıza sayısı): N yılın ortalamasında iyi ve kötü yıllar dengelenir, ~1/√N ile küçülür.
- **Sistematik** (ERA5'in sabit hatası, k'yi yanlış ölçmüş olmamız, uzun dönem temsil): her yıl aynı yönde etki eder, **küçülmez.** Hileli zar gibi: ne kadar çok atarsan at düzelmez.

**Brütten nete (Kelmarsh):**
1. Kalibrasyon: **k = 0,948** (2017–2024 ortalaması; 7,581 ÷ 8). Yıllık std 0,021 (%2,1); ortalamanın kendi belirsizliği 2,1 ÷ √8 = %0,7.
2. Kullanılabilirlik kaybı: **%3,4** (Kelmarsh ölçümü; literatürdeki ~%3 ile uyumlu).
3. Elektrik kaybı: **%2 ± 0,5** (literatürdeki tipik EYA değeri).

34.796 × 0,948 × 0,966 × 0,98 ≈ **31.200 MWh/yıl**. Gerçekleşen ortalama 31.164.

**Belirsizlik kaynakları (Kelmarsh, 1σ):**
- Yıllık oynayanlar: hava %7,5, k'nin yıllık oynaması %2,1, kaybın yıllık oynaması %2,3 → σ_yıllık = √(7,5² + 2,1² + 2,3²) = **%8,12**
- Sistematikler: uzun dönem temsil 7,5 ÷ √20 = %1,7 (elimizdeki 20 yıl da iklimin bir örneklemi); k %0,7; kayıp %0,8; elektrik %0,5 → Σσ² = **4,27**

**Birleştirme** (bağımsız hataların kareleri toplanır):

**P90_N = P50 × (1 − 1,2816 × √(σ_yıllık² / N + Σσ_sistematik²))**

| Ufuk | İçerideki hesap | σ | Formül | Monte Carlo |
|---|---|---|---|---|
| 1 yıl | 65,95 + 4,27 = 70,22 | %8,38 | −%10,7 | **−%10,4** |
| 10 yıl | 6,60 + 4,27 = 10,87 | %3,30 | −%4,2 | **−%4,2** |
| 20 yıl | 3,30 + 4,27 = 7,57 | %2,75 | −%3,5 | **−%3,5** |

Monte Carlo: 20.000 "proje ömrü"; her ömürde N yıl simülasyondan çekiliyor, yıllık etkiler her yıl, sistematik etkiler ömür başına bir kez çekiliyor. Formül ile Monte Carlo'nun örtüşmesi iki yöntemin birbirini doğruladığını gösteriyor.

**"20 yıllık P90" ne demek?** "20 yılın **ortalama** üretimi, %90 olasılıkla P50'nin en fazla %3,5 altında olur." Tek tek yıllar daha kötü olabilir (2021 gibi), ama 20 yılın ortalaması dengelenir.

**Ölçümsüz saha (HoT):** ERA5 hız hatası için literatürden σ_v alındı: düz arazide %7, **engebelide %10** (HoT engebeli). Enerjiye etkisi: %10 × 2,17 ≈ **%21,7**, sistematik. Sonuç: **20 yıllık P90 ≈ −%28.** Yıllar geçse de küçülmüyor.

**σ_v duyarlılığı (HoT, 20 yıllık P90/P50):**

| σ_v | %3 | %5 | %7 | %10 | %14 |
|---|---|---|---|---|---|
| P90/P50 | −%9,1 | −%14,3 | −%19,7 | −%28,0 | −%38,3 |

**Literatür kaynakları (kodda da yazıyor):** Gualtieri 2021 (Energies 14:4169): düz Cabauw'da sapma %7 içinde, kıyıdaki Humansdorp'ta %14, dağlık sahalarda çok daha büyük. Wang vd. (arXiv 2511.04781; 319 UK santrali): en büyük düşük tahmin İskoç dağlık bölgesinde. Elektrik kaybı için Sudenai RES EYA (EMD 2007).

**Script:** `python3 a2_belirsizlik.py` (önce `a2_model.py` ve `a2_backtest.py`)

**Ders (projenin ana bulgusu):** **Uzun vadede riski hava şansı değil, bilgi eksikliği belirliyor.** Ölçümlü Kelmarsh'ta 20 yıllık P90 −%3,5, ölçümsüz HoT'ta −%28. Hız hatasını %3'e indirmek (örneğin sahaya bir yıl ölçüm direği kurmak) HoT'ta P90'ı −%28'den −%9'a çekerdi. 2. aşamadaki Türkiye sahalarında da ölçüm olmayacak; Global Wind Atlas veya yakın santral verisiyle düzeltme kritik.

**Kendini test et:**
- Sistematik hata neden yıllar geçtikçe küçülmüyor?
- Kelmarsh'ın 10 yıllık P90'ını tablodaki sayılarla elle hesapla.
- HoT'ta P90'ı en çok hangi kaynak belirliyor ve bunu nasıl küçültebiliriz?

---

### Adım 13 — A1: analitik yöntem ve A2 ile karşılaştırma (4 Aralık)

**Amaç:** Sektörün klasik basit yöntemiyle A2'yi karşılaştırmak.

**Nasıl:**
1. Göbek yüksekliğindeki hıza **her ay için ayrı Weibull** uyduruldu (12 tane).
2. Brüt AEP = Σ_ay (o aydaki saat sayısı) × ∫ P(v) · f_ay(v) dv (sayısal integral, aynı güç eğrisi).
3. Hava şansı: σ_IAV = yıllık hız CV'si × enerji duyarlılığı. Duyarlılık, c %1 artırılarak hesaplanıyor.
   - Kelmarsh: %3,63 × 2,04 = **%7,4** (geçmişteki AEP CV'si %7,5)
   - HoT: %4,07 × 2,17 = %8,9 (geçmiş %8,4)
4. Diğer kaynaklar **A2 ile aynı tanımlardan** (`a2_belirsizlik.kaynaklari_kur`), yani karşılaştırma adil. Birleştirme Adım 12'deki formülle.

**Script:** `python3 a1_model.py` (ARIMA gerektirmez; önce a2_model, a2_backtest, a2_belirsizlik çalışmış olmalı)

**Sonuç (4 Aralık ayarlarıyla, net):**

| | A1 | A2 |
|---|---|---|
| Kelmarsh P50 | 31.814 | 31.260 |
| P90/P50, 1 yıl | −%10,7 | −%10,4 |
| P90/P50, 10 yıl | −%4,2 | −%4,2 |
| P90/P50, 20 yıl | −%3,5 | −%3,5 |
| HoT P90/P50, 20 yıl (σ_v %7) | −%20,2 | −%20,2 |

P50'deki ~%1,7'lik fark Weibull'un Kelmarsh'ta ortalamayı ~%1 fazla tahmin etmesinden geliyor. Backtest'te de A1 ve A2 aynı düzeyde.

**Ders (raporun ana mesajı olabilir):** Yıllık P50/P90 için A1 ve A2 **aynı sonucu** veriyor. **20 yıllık P90'ı yöntem değil, bilgi belirliyor.** A2'nin değeri: saatlik tutarlı senaryolar (ileride saatlik fiyat ve kısıntı için), A1'in normal/Weibull varsayımlarını doğrulaması ve varyansın katmanlara ayrılması. A1'in avantajı: hızlı, şeffaf, ARIMA gerektirmiyor.

**Kendini test et:**
- A1 ile A2 aynı sonucu veriyorsa A2'yi neden yaptık?
- σ_IAV = %3,63 × 2,04 hesabındaki iki sayı ne anlatıyor?

---

### Adım 14 — Proje gezgini (5–6 Aralık)

**Ne:** Bütün sonuçları gösteren tek sayfalık site, 14 sayfa:
- Başlangıç: Genel bakış, Sürümleri karşılaştır
- Veri: ERA5 ve NASA, Kelmarsh SCADA, Güç eğrisi
- Model: A1, v1, v2, Kalın kuyruk, SARIMA, Son model
- Doğrulama: Backtest, Toplam belirsizlik
- Sırada: NPV, LCOE ve eksikler

**Açma** (dosyaya çift tıklayınca "Veri yüklenemedi" hatası verir; sunucu şart):
```bash
cd ~/bitirme/docs/proje-gezgini
python3 -m http.server 8000
# tarayıcıda: http://localhost:8000
```

**Güncelleme:** Script'ler yeniden çalıştırıldıktan sonra `python3 docs/proje-gezgini/veri_cikar.py` ile `veri.json` yenilenir. `index.html`'e elle yazılmış bazı sayılar (başlıklar, özetler, referans çizgileri) ayrıca elle güncellenmeli.

**Bilinen sorunlar:** Bazı tablolarda "null" hücreler ve ham ondalıklar var. A1 sayfasındaki tablo aslında A1'in sonucu değil, A2'nin Monte Carlo ile analitik birleştirmesinin sağlaması. Sayılar 4 Aralık çalıştırmalarından.

---

## 6. Sürüm özeti

| Sürüm | Script | Ne ekledi | Hangi sorunu çözdü | Yıllık CV | P90/P50 (1 yıl, brüt) |
|---|---|---|---|---|---|
| Geçmiş (hedef) | — | — | — | %7,5 | — |
| v1 | `a2_arma_deneme.py` | Karekök + sin/cos + saatlik ARIMA(3,0,2) | Temel simülatör | %5,8 ❌ | −%7,1 (iyimser) |
| v2 | `a2_aylik_katman.py` | Aylık katman + çift sayma düzeltmesi | Yıllar birbirine fazla benziyordu | %7,5 ✓ | −%9,6 |
| v2.1 | `a2_aylik_katman.py` | Kantil eşleme | Ortalama %1,5 düşüktü | %7,5 ✓ | −%9,6 |
| SARIMA | `a2_sarima.py` | 24 saatlik mevsimsel terim | — (patladı, elendi) | %19 ❌ | −%23 |
| Kalın kuyruk | `a2_kuyruk.py` | Blok bootstrap | Fırtınalar çok yumuşaktı | %7,4–7,7 ✓ | −%9,2…−9,8 |
| **Referans** | `a2_model.py` | Hepsi bir arada, iki saha | — | %7,5 ✓ | **−%9,7** |
| A1 | `a1_model.py` | 12 aylık Weibull + formül | Karşılaştırma | %7,4 | −%10,7 (net) |

**Okuma ipucu:** CV satırında "büyük iyi" ya da "küçük iyi" yok; doğru olan gerçek değere (%7,5) yakın olmak. P90/P50 ≈ −1,28 × CV olduğu için yanlış CV yanlış P90 demek. İyimser model (v1) tehlikeli, çünkü kötü yılı hafife alıyor. Kötümser model (SARIMA) de yanlış, çünkü iyi projeleri boşuna reddettirir.

---

## 7. Ana bulgular (raporun mesajları)

1. **ERA5 yerel olarak sapıyor;** küp kuralı yüzünden küçük hız hatası büyük üretim hatasına dönüşüyor (Kelmarsh'ta hız +%10 → üretim +%35).
2. **Saatlik model tek başına yıllar arası oynamayı eksik veriyor;** aylık katman olmadan P90 ~%3 iyimser.
3. **Geçmişe iyi uyan model iyi simülasyon yapmayabilir** (SARIMA: Φ ≈ 1 → patlama). Simülasyonu geçmişle karşılaştırmak şart.
4. **Mevsimsellik deterministik;** sin/cos doğru seçim.
5. **Şok dağılımı P90'ı %1'den az etkiliyor;** model sağlam.
6. **Backtest'te model kalibre:** Kelmarsh'ta yılların %10'u P90 altında (beklenen %10). Gerçek üretim testinde 8 yılın 6'sı aralıkta.
7. **A1 ve A2 yıllık P90'da aynı.** A2'nin değeri saatlik ayrıntıda ve varsayımları doğrulamasında.
8. **Uzun vadede riski bilgi belirliyor:** Ölçümlü sahada 20 yıllık P90 −%3,5, ölçümsüz engebeli sahada −%28. Türkiye sahaları için ERA5 düzeltme kaynağı (Global Wind Atlas, yakın santral) kritik.
9. **Hangi P90'ın kullanılacağı** (1 yıllık mı, 20 yıllık ortalama mı) karar için açıkça seçilmeli. Bankalar genelde 1 ve 10 yıllığa bakar; danışmanla teyit edilecek.

---

## 8. Sınırlılıklar

- **48 saatlik hafıza biraz eksik** (ACF 48 saat oranı 0,77). Saatlik ARIMA'ya günlük bir katman denenebilir.
- **Ay sınırlarında basamak etkisi:** Aylık sapma ay içinde sabit olduğu için ay geçişlerinde ani sıçrama olabiliyor.
- **HoT'un mutlak üretimi kaba:** Güç eğrisi ölçeklendi, ERA5 düzeltmesi yok. HoT SCADA'sı (12,6 GB) indirilince düzelecek.
- **HoT backtest'inde aralık içi oranı 0,60;** şans dahilinde ama izlenmeli.
- **Kalibrasyon tek saha (Kelmarsh) ile yapıldı;** HoT'a ve Türkiye'ye aktarılıyor.
- **İklim değişikliği** dikkate alınmadı (isteğe bağlı).
- **ERA5'in 09/21 UTC asimilasyon süreksizliği:** Günlük profilde yapay sıçrama var; AEP'ye etkisi önemsiz.

---

## 9. Sayıların durumu ve açık işler

### 9.1 Sayılar hangi çalıştırmadan?

- **Bölüm 5'teki model sonuçları** (v1–referans, backtest, A1): 4 Aralık 11:01–11:50 çalıştırmaları. Bu çalıştırmalarda **eski 2016 güç eğrisi**, elektrik kaybı %1,5 ± 0,5 ve HoT için σ_v %7 kullanıldı.
- **Güncel kodda üç şey farklı:** (1) 2017–2024 referans güç eğrisi; (2) elektrik kaybı %2 ± 0,5; (3) σ_v arazi tipine göre (düz %7, engebeli %10).
- Adım 12'deki belirsizlik sayıları (Kelmarsh net P50 ≈ 31.100; 1/10/20 yıl −%10,4 / −%4,2 / −%3,5; HoT 20 yıl −%28) 6 Aralık ayarlarıyla hesaplandı, ama simülasyonlar hâlâ eski eğriden.
- **Zincir yeni güç eğrisiyle henüz yeniden çalıştırılmadı.** Sayılar biraz değişecek (yeni eğri %4–10 yüksek; Kelmarsh'ta k bunu kısmen dengeleyecek).

### 9.2 Sıradaki işler

1. **Gezgindeki biçim hatalarını düzelt** ("null" hücreler, ham ondalıklar, yuvarlanan eksen etiketleri; bkz. Adım 14).
2. **ERA5 1980–2024'ü yeniden indir** (iki saha). `data/raw/era5_kelmarsh_1980_2024.zip` 10 MB'ta kesik ve bozuk; HoT hiç başlamadı. İndirme sırasında Terminal açık kalmalı, Mac uyumamalı. Sonra trend ve homojenlik testi; uygunsa model 45 yıla geçer (uzun dönem temsil σ %1,7 → ~%1,1).
3. **Zinciri yeni güç eğrisiyle yeniden çalıştır** (Bölüm 11'deki sıra) ve gezgini güncelle.
4. **Danışmana sorulacaklar:** Ekonomi (NPV/LCOE) kapsamda mı? Ana sonuç hangi P90? A3'ün kapsamı? İki aşamalı plan onaylanıyor mu?
5. Bütün hikâyeyi sunuma dök.
6. **2. aşama:** Türkiye sahaları (ERA5, V112/V136 güç eğrileri, Global Wind Atlas ile düzeltme).
7. İsteğe bağlı: HoT SCADA, 48 saatlik hafıza, ay sınırı etkisi.

---

## 10. Sözlük

| Terim | Bir cümlede |
|---|---|
| **AEP** | Yıllık enerji üretimi (MWh/yıl) |
| **CF** | Kapasite faktörü: gerçek üretim ÷ hep tam güçte çalışsaydı yapacağı üretim |
| **Güç eğrisi** | Hız → güç (kW) ilişkisi |
| **Nominal güç** | Türbinin en yüksek gücü (MM92: 2.050 kW) |
| **Özgül güç** | Nominal güç ÷ rotor alanı (W/m²) |
| **α (rüzgar kayması)** | Rüzgarın yükseklikle artış katsayısı |
| **ERA5** | Copernicus'un saatlik, küresel yeniden analiz verisi |
| **SCADA** | Türbinin kendi ölçüm kayıtları |
| **Nasel** | Türbinin tepesindeki gövde; anemometre orada |
| **Weibull (k, c)** | Rüzgar hızı dağılımı; k şekil, c ölçek |
| **P50 / P90** | Yılların %50'si / %90'ı tarafından aşılan üretim |
| **Kantil** | Sıralanmış verinin belirli bir yüzdelik noktası |
| **CV** | Standart sapma ÷ ortalama; göreli oynama |
| **σ (sigma)** | Standart sapma |
| **Varyans** | σ²; bağımsız belirsizlikler varyans olarak toplanır |
| **Deterministik** | Önceden belirli, takvimden bilinen (sin/cos kısmı) |
| **Stokastik** | Rastgelelik içeren |
| **Monte Carlo** | Çok sayıda rastgele senaryo üretip sonuçların dağılımına bakma |
| **Fourier / harmonik** | Mevsimselliği sin/cos dalgalarıyla temsil etme; 2 harmonik = 1 ve 2 turlu dalgalar |
| **ACF** | Serinin k adım önceki hâliyle benzerliği |
| **PACF** | Aradaki adımlar bilinirken k adım öncesinin verdiği ek bilgi; AR derecesini gösterir |
| **AR(p)** | Son p değerin ağırlıklı toplamı |
| **MA(q)** | Son q şokun kalıntısı |
| **ARIMA(p,d,q)** | AR + fark (d) + MA modeli |
| **SARIMA** | Mevsimsel terimli ARIMA (bizde 24 saatlik) |
| **Şok / inovasyon / artık** | Modelin tahmin edemediği yeni sürpriz |
| **Beyaz gürültü** | Hafızasız, birbirinden bağımsız rastgele sayılar; ARIMA(0,0,0) |
| **Durağanlık** | Ortalamanın zamanla kaymaması; ortalamaya dönen seri |
| **Rastgele yürüyüş** | Şokların birikip sönmediği, kaçıp giden seri (Φ = 1) |
| **ADF / KPSS** | Durağanlık testleri; zıt varsayımlardan başlarlar |
| **BIC** | Model seçme ölçütü; uyum iyi, parametre az olsun. Küçük olan kazanır |
| **Ljung-Box** | Artıklarda yakalanmamış ilişki kalmış mı testi |
| **Box-Cox** | Veriyi simetrikleştiren kuvvet dönüşümü (λ) |
| **Çarpıklık** | Dağılımın asimetrisi (0 = simetrik) |
| **Basıklık (fazla)** | Kuyruk kalınlığı; aşırı olayların sıklığı (normalde 0) |
| **Kantil eşleme / normal skor** | Simüle değerin sırasını koruyup gerçek dağılımın aynı sıradaki değerine çevirme |
| **Bootstrap** | Geçmişteki gerçek değerlerden yeniden örnekleme |
| **Blok bootstrap** | Bootstrap'ı ardışık bloklarla yapma (bizde 1 hafta); kümelenmeyi korur |
| **Rampa** | Saatlik hız değişimi |
| **Çift sayma düzeltmesi** | Saatlik modelin ürettiği aylık oynamayı aylık katmandan düşme |
| **KS testi** | İki dağılım aynı mı? p büyükse fark yok |
| **p-değeri** | "Fark yoksa bu sonucu görme olasılığı"; < 0,05 ise genelde "anlamlı" |
| **Binom testi** | n denemede k başarı görmenin olasılığı |
| **Backtest** | Modeli eski veriyle kurup saklanan yılları tahmin ettirme |
| **Çapraz doğrulama** | Veriyi parçalara bölüp sırayla eğitim/test yapma |
| **Hindcast** | Gerçek girdi biliniyorken geçmişi yeniden hesaplama |
| **PIT** | Gerçekleşen değerin tahmin dağılımındaki yüzdeliği |
| **CRPS** | Olasılıksal tahmin hata puanı; küçük olan iyi |
| **Kalibrasyon (k)** | Zincirin tahmini ile gerçeği eşleştiren çarpan (0,948) |
| **Kullanılabilirlik kaybı** | Arıza ve bakım yüzünden kaybedilen üretim |
| **Sistematik belirsizlik** | Her yıl aynı yönde etki eden, ortalamayla küçülmeyen hata |
| **Uzun dönem temsil** | Elimizdeki 20 yılın iklimi ne kadar iyi temsil ettiği belirsizliği |
| **σ_v** | ERA5 hız hatasının belirsizliği |
| **MCP** | Measure–Correlate–Predict: kısa ölçümü uzun veriyle ilişkilendirip düzeltme |
| **NPV / LCOE** | Net bugünkü değer / seviyelendirilmiş enerji maliyeti (sırada) |
| **EYA** | Energy Yield Assessment: sektörün enerji verimi raporu |

---

## 11. Komut kartı

```bash
# her oturumda
cd ~/bitirme && source .venv/bin/activate

# veri (internet + .cdsapirc gerekir)
python3 era5_deneme_indirme.py --lat 40.15 --lon 26.40 --yil 2023 --ad canakkale
python3 g1_veri_fizibilite.py --sahalar kelmarsh hill_of_towie

# SCADA (data/kelmarsh gerekir)
python3 kelmarsh_scada_analiz.py
python3 kelmarsh_scada_birlestir.py
python3 guc_egrisi_guncelle.py

# A2 zinciri (bu sırayla; statsmodels gerekir)
python3 a2_arma_deneme.py      # v1
python3 a2_aylik_katman.py     # v2 / v2.1
python3 a2_kuyruk.py           # şok tipi
python3 a2_sarima.py           # SARIMA (birkaç dakika)
python3 a2_model.py            # referans model
python3 a2_backtest.py         # doğrulama
python3 a2_belirsizlik.py      # net P50/P90
python3 a1_model.py            # A1 ve karşılaştırma

# gezgin
python3 docs/proje-gezgini/veri_cikar.py
cd docs/proje-gezgini && python3 -m http.server 8000    # http://localhost:8000
```

**Neden bu sıra?** v1, v2, kuyruk ve SARIMA güç eğrisini `a2_arma_deneme.guc_egrisi()` üzerinden okuyor; backtest ve belirsizlik `a2_model.py`'nin çıktılarını, A1 de belirsizliğin çıktılarını kullanıyor.

---

## 12. Commit geçmişi = projenin günlüğü

GitHub Desktop'ta **History** sekmesinde bir commit'e tıklayınca o adımda hangi satırların değiştiğini görebilirsin.

| Commit | Ne eklendi | Adım |
|---|---|---|
| `afd3600` | İlk commit (README, era5_deneme_indirme) | 1 |
| `c1fa917`, `aaeae6c` | G1 veri fizibilitesi | 2 |
| `5636be0` | Kelmarsh SCADA ilk analiz | 3 |
| `88e9244` | requirements.txt (scipy, statsmodels, matplotlib) | — |
| `153c738` | A2 v1: saatlik ARIMA + Monte Carlo (aynı commit'te v2'nin ilk hâli `a2_aylik_katman.py` de var) | 5, 6 |
| `2c28ec0` | ADF/KPSS durağanlık testi (d = 0) | 5 |
| `097f630` | Kantil eşleme (v2.1) + SARIMA karşılaştırması | 6, 7 |
| `d6b1b32` | Kalın kuyruk denemesi | 8 |
| `6e1dbbb` | Referans model, iki saha | 9 |
| `6ecc5ef` | Toplam belirsizlik, 1/10/20 yıl | 12 |
| `c24b36f` | Kelmarsh SCADA 2016–2024 + backtest + SCADA tabanlı belirsizlik | 10, 11, 12 |
| `3ba723e` | A1 + A1–A2 karşılaştırması | 13 |

---

## 13. Sık sorulabilecek sorular (hoca / jüri)

**Neden ARIMA? Daha modern yöntemler yok mu?**
Danışmanın önerdiği taban yöntem bu. Yorumlanabilir ve veri üreten süreci açıkça modelliyor. Modern yöntemler (A3) 2. dönemde karşılaştırılacak.

**Neden d = 0?**
Takvim etkisi çıkarıldıktan sonra ADF (−20,8) ve KPSS (0,335) ikisi de durağan diyor. Fiziksel olarak da rüzgar on yıllar boyunca kaçıp gitmiyor.

**SARIMA neden kullanılmadı?**
Mevsimsel katsayılar Φ ≈ 1, Θ ≈ −1 çıktı. Bu mevsimselliğin deterministik olduğunu gösteriyor. SARIMA ile simülasyon rastgele yürüyüşe dönüp CV'yi %19'a çıkardı.

**1000 senaryo yeterli mi?**
P90'ın Monte Carlo hatası ±%0,5. Ön fizibilite için yeterli; ±%0,15 için ~10.000 yıl gerekir.

**Model doğru mu, nereden biliyoruz?**
Üç kontrol var: (1) simülasyon ile geçmişin istatistikleri (ortalama, Weibull, CV, rampalar, KS p = 0,84); (2) zaman çapraz doğrulaması (Kelmarsh'ta %10 P90 altında); (3) gerçek üretim testi (8 yılın 6'sı aralıkta, hindcast hatası %0,6 ± 2,3).

**A1 ile A2 aynıysa A2 neden var?**
Saatlik senaryolar (ileride saatlik fiyat ve kısıntı için), A1'in varsayımlarını doğrulama ve varyansın katmanlara ayrılması.

**Türkiye'de ölçüm yoksa ne olacak?**
HoT örneğinin gösterdiği gibi ERA5 hız belirsizliği baskın olacak. Global Wind Atlas, yakın santral verisi veya MCP ile düzeltme yapılmalı; bu belirsizlik raporda açıkça gösterilmeli.

**Hangi P90'ı kullanacaksınız?**
Henüz karar verilmedi: 1 yıllık (tek kötü yıl, borç servisi için), 10 yıllık (banka), 20 yıllık ortalama (proje ömrü). Danışmanla netleşecek.
