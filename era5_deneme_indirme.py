"""
ERA5 deneme indirmesi (F2 veri fizibilitesi): 1 nokta x 1 yil, saatlik.

Ne yapar:
  1. CDS'den "ERA5 hourly time-series data on single levels" veri setinden
     tek bir nokta icin u10, v10, u100, v100, 2 m sicaklik ve yuzey basincini indirir (CSV).
  2. 10 m ve 100 m ruzgar hizini, yonu, ruzgar kaymasi katsayisini (alpha)
     ve hava yogunlugunu hesaplar.
  3. Kisa bir ozet basar ve temiz veriyi data/ klasorune kaydeder.

Calistirmadan once:
  - ~/.cdsapirc dosyasinda CDS kisisel erisim anahtarin olmali
  - CDS sitesinde veri setinin lisansini kabul etmis olmalisin
  - pip install cdsapi pandas numpy

Kullanim:
  python era5_deneme_indirme.py
  python era5_deneme_indirme.py --lat 40.15 --lon 26.40 --yil 2023 --ad canakkale
"""

import argparse
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

DATASET = "reanalysis-era5-single-levels-timeseries"
DEGISKENLER = [
    "10m_u_component_of_wind",
    "10m_v_component_of_wind",
    "100m_u_component_of_wind",
    "100m_v_component_of_wind",
    "2m_temperature",
    "surface_pressure",
]

# CSV'deki sutun adlari kisa (u10) ya da uzun (10m_u_component_of_wind) olabilir;
# ikisini de taniyalim.
SUTUN_ESLEME = {
    "u10": ["u10", "10m_u_component_of_wind"],
    "v10": ["v10", "10m_v_component_of_wind"],
    "u100": ["u100", "100m_u_component_of_wind"],
    "v100": ["v100", "100m_v_component_of_wind"],
    "t2m": ["t2m", "2m_temperature"],
    "sp": ["sp", "surface_pressure"],
    "time": ["valid_time", "time", "date"],
}

R_KURU_HAVA = 287.05  # J/(kg*K)


def indir(lat: float, lon: float, yil: int, hedef: Path) -> Path:
    import cdsapi

    istek = {
        "variable": DEGISKENLER,
        "location": {"latitude": lat, "longitude": lon},
        "date": [f"{yil}-01-01/{yil}-12-31"],
        "data_format": "csv",
    }
    print(f"CDS'ye istek gonderiliyor: ({lat}, {lon}), {yil} ...")
    cdsapi.Client().retrieve(DATASET, istek, str(hedef))
    print(f"Indirildi: {hedef}")
    return hedef


def csv_oku(dosya: Path) -> pd.DataFrame:
    """Indirilen dosya zip ya da duz CSV olabilir; ikisini de oku."""
    if zipfile.is_zipfile(dosya):
        with zipfile.ZipFile(dosya) as z:
            csvler = [n for n in z.namelist() if n.lower().endswith(".csv")]
            if not csvler:
                raise ValueError(f"Zip icinde CSV yok: {z.namelist()}")
            parcalar = []
            for ad in csvler:
                with z.open(ad) as f:
                    parcalar.append(pd.read_csv(f))
            # Degiskenler ayri dosyalarda gelirse zamana gore birlestir
            df = parcalar[0]
            for p in parcalar[1:]:
                ortak = [c for c in df.columns if c in p.columns]
                df = df.merge(p, on=ortak, how="outer")
            return df
    return pd.read_csv(dosya)


def sutunlari_esle(df: pd.DataFrame) -> pd.DataFrame:
    kucuk = {c.lower(): c for c in df.columns}
    yeni = {}
    for hedef, adaylar in SUTUN_ESLEME.items():
        for a in adaylar:
            if a in kucuk:
                yeni[kucuk[a]] = hedef
                break
    eksik = set(SUTUN_ESLEME) - set(yeni.values())
    if eksik:
        raise KeyError(
            f"Bu sutunlar bulunamadi: {eksik}. CSV'deki sutunlar: {list(df.columns)}"
        )
    df = df.rename(columns=yeni)[list(SUTUN_ESLEME)]
    df["time"] = pd.to_datetime(df["time"], utc=True)
    return df.set_index("time").sort_index()


def turet(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for h in ("10", "100"):
        u, v = out[f"u{h}"], out[f"v{h}"]
        out[f"ws{h}"] = np.sqrt(u**2 + v**2)  # hiz = sqrt(u^2 + v^2)
        # Meteorolojik yon: ruzgarin GELDIGI yon, kuzeyden saat yonunde (derece)
        out[f"wd{h}"] = (270 - np.degrees(np.arctan2(v, u))) % 360
    # Ruzgar kaymasi katsayisi: alpha = ln(v100/v10) / ln(100/10)
    gecerli = (out["ws10"] > 0.5) & (out["ws100"] > 0.5)
    out["alpha"] = np.where(
        gecerli, np.log(out["ws100"] / out["ws10"]) / np.log(10), np.nan
    )
    # Hava yogunlugu: rho = p / (R * T)  (nem ihmal; yaklasik)
    out["rho"] = out["sp"] / (R_KURU_HAVA * out["t2m"])
    return out


def ozet(df: pd.DataFrame) -> None:
    beklenen = pd.date_range(df.index.min(), df.index.max(), freq="h")
    print("\n--- Ozet ---")
    print(f"Donem          : {df.index.min()} -> {df.index.max()} (UTC)")
    print(f"Satir sayisi   : {len(df)} (beklenen saatlik: {len(beklenen)})")
    print(f"Eksik deger    : {int(df[['u10','v10','u100','v100','t2m','sp']].isna().sum().sum())}")
    print(f"Ort. hiz 10 m  : {df['ws10'].mean():.2f} m/s")
    print(f"Ort. hiz 100 m : {df['ws100'].mean():.2f} m/s")
    print(f"Medyan alpha   : {df['alpha'].median():.3f}")
    print(f"Ort. yogunluk  : {df['rho'].mean():.3f} kg/m^3 (standart: 1.225)")
    aylik = df["ws100"].resample("MS").mean().round(2)
    aylik.index = aylik.index.strftime("%Y-%m")
    print("\nAylik ortalama 100 m hiz (m/s):")
    print(aylik.to_string())


def main():
    p = argparse.ArgumentParser(description="ERA5 1 nokta x 1 yil deneme indirmesi")
    p.add_argument("--lat", type=float, default=40.15, help="Enlem (varsayilan: Canakkale civari)")
    p.add_argument("--lon", type=float, default=26.40, help="Boylam")
    p.add_argument("--yil", type=int, default=2023)
    p.add_argument("--ad", default="deneme", help="Dosya adlarinda kullanilacak saha adi")
    p.add_argument("--indirme", action="store_true",
                   help="Indirmeyi atla, var olan dosyayi isle")
    a = p.parse_args()

    veri = Path("data")
    (veri / "raw").mkdir(parents=True, exist_ok=True)
    (veri / "processed").mkdir(parents=True, exist_ok=True)
    ham = veri / "raw" / f"era5_{a.ad}_{a.yil}.zip"

    if not a.indirme:
        indir(a.lat, a.lon, a.yil, ham)

    df = turet(sutunlari_esle(csv_oku(ham)))
    ozet(df)

    cikti = veri / "processed" / f"era5_{a.ad}_{a.yil}.csv"
    df.to_csv(cikti)
    print(f"\nTemiz veri kaydedildi: {cikti}")


if __name__ == "__main__":
    main()
