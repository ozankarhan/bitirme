# Uzun Dönem Rüzgar Enerjisi Üretim Belirsizliğinin Stokastik Modellenmesi

**Stochastic Modelling of Long-Term Wind Energy Production Uncertainty: A Decision Support Framework for Site–Turbine Pre-Feasibility Assessment**

GTÜ Endüstri Mühendisliği Bitirme Projesi, 2026–2027
Danışman: Dr. Öğr. Üyesi Kemal Dinçer Dingeç
Ekip: Ozan Karhan · İrem Gökyokuş · Muhammet Emir Mor

> **Projeye yeni mi katıldın? Buradan başla: [REHBER.md](REHBER.md)**. Bütün süreç adım adım, neden ve nasıl yapıldığıyla anlatılıyor. Rehberi bir yapay zekaya verip seni adım adım öğretmesini de isteyebilirsin (talimat rehberin başında).

## Amaç
Açık verilerle (ERA5) 20–25 yıllık üretim senaryoları üretip "P90 senaryosunda NPV ≥ 0 mı?" sorusuyla saha–türbin ön fizibilite kararı vermek.

Zincir: veri → rüzgar istatistikleri → stokastik senaryolar → güç eğrisi → AEP ve P10/P50/P90 → NPV/LCOE → karar

## Klasör yapısı
```
era5_deneme_indirme.py   ERA5 nokta verisi indirme ve ön işleme
notebooks/               Keşifsel analiz ve deneme notebook'ları
docs/                    Notlar, şemalar, rapor parçaları
data/                    Veri (repoda YOK, herkes kendisi indirir)
```

## Kurulum (bir kez)
1. Python 3.10+ kur. Mac'te python.org kurulumundan sonra "Install Certificates.command" dosyasını çalıştır.
2. Copernicus CDS hesabı aç: https://cds.climate.copernicus.eu
   - "ERA5 hourly time-series data on single levels from 1940 to present" veri setinin lisansını kabul et.
   - https://cds.climate.copernicus.eu/how-to-api sayfasındaki iki satırı ana klasöründe `.cdsapirc` dosyasına kaydet
     (Mac/Linux: `~/.cdsapirc`, Windows: `C:\Users\<kullanıcı>\.cdsapirc`). **Bu dosyayı asla repoya koyma.**
3. Ortamı kur:
   ```
   python3 -m venv .venv
   source .venv/bin/activate        # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```

## Kullanım
Her oturumda önce ortamı etkinleştir (`source .venv/bin/activate`), sonra:
```
python3 era5_deneme_indirme.py                                  # varsayılan: Çanakkale civarı, 2023
python3 era5_deneme_indirme.py --lat 38.5 --lon 26.9 --yil 2022 --ad izmir
```
Çıktılar: `data/raw/` (ham zip) ve `data/processed/` (hız, yön, α, hava yoğunluğu içeren temiz CSV).

## Çalışma kuralları
- Her görev bir GitHub issue.
- Büyük veri dosyaları repoya girmez; API anahtarı ve şifreler asla girmez.
