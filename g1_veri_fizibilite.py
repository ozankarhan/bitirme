"""
G1 veri fizibilitesi: aday sahalar icin ERA5 (20 yil) + NASA POWER karsilastirmasi.

Ne yapar (her aday saha icin):
  1. ERA5 saatlik nokta verisini indirir (varsayilan 2005-2024, 20 yil) ve isler
     (era5_deneme_indirme.py'deki fonksiyonlari kullanir).
  2. NASA POWER'dan (MERRA-2) ayni donem icin aylik 50 m ruzgar hizini ceker (anahtar gerekmez).
  3. Ozet tablo uretir: ort. hiz (100 m, 50 m), Weibull k/c, alpha, hava yogunlugu,
     yillik ortalamalarin degiskenligi (CV), en zayif/en guclu yil, ERA5-NASA farki.
  4. --turbinler ile windpowerlib'de guc egrisi olan turbinleri listeler.

Kullanim (Mac'te, ortam acikken):
  python3 g1_veri_fizibilite.py --sahalar kelmarsh hill_of_towie   # 1. asama
  python3 g1_veri_fizibilite.py                 # tum sahalar, 2005-2024
  python3 g1_veri_fizibilite.py --sahalar bandirma karaburun
  python3 g1_veri_fizibilite.py --baslangic 2015 --bitis 2024   # hizli deneme
  python3 g1_veri_fizibilite.py --sadece-isle   # indirmeden, var olan dosyalarla
  python3 g1_veri_fizibilite.py --turbinler     # windpowerlib turbin listesi (pip install windpowerlib)

Ciktilar: data/raw/, data/processed/, data/g1_fizibilite_ozet.csv
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from era5_deneme_indirme import csv_oku, indir, sutunlari_esle, turet

# Aday sahalar: koordinatlar YAKLASIK; ERA5 en yakin 0.25 derecelik izgara noktasini kullanir.
# tip: "gelistirme" = yontemin kuruldugu/dogrulandigi saha, "aday" = Turkiye'de karar sahasi,
#      "dogrulama" = Turkiye'de gercek uretimle ek karsilastirma (istege bagli)
SAHALAR = {
    # --- 1. asama: yontem gelistirme ve dogrulama (acik SCADA verisi olan yurt disi santralleri) ---
    # Koordinatlar yaklasik; kesin degerler veri setlerindeki turbin metadata dosyalarindan alinacak.
    "kelmarsh":      {"ad": "Ingiltere - Kelmarsh RES (6 x Senvion MM92)", "lat": 52.40, "lon": -0.95, "tip": "gelistirme"},
    "hill_of_towie": {"ad": "Iskocya - Hill of Towie RES (21 x Siemens SWT-2.3-82)", "lat": 57.50, "lon": -3.05, "tip": "gelistirme"},
    # --- 2. asama: Turkiye'de karar (yontem tamamlaninca) ---
    "karaburun": {"ad": "Izmir - Karaburun/Cesme", "lat": 38.60, "lon": 26.45, "tip": "aday"},
    "gelibolu":  {"ad": "Canakkale - Gelibolu", "lat": 40.35, "lon": 26.60, "tip": "aday"},
    "ezine":     {"ad": "Canakkale - Ezine/Geyikli", "lat": 39.80, "lon": 26.30, "tip": "aday"},
    "soma":      {"ad": "Manisa - Soma", "lat": 39.15, "lon": 27.55, "tip": "aday"},
    "sivas":     {"ad": "Sivas - ic bolge (dusuk/orta ruzgar)", "lat": 39.60, "lon": 37.20, "tip": "aday"},
    "bandirma":  {"ad": "Balikesir - Bandirma (Bandirma RES)", "lat": 40.30, "lon": 27.95, "tip": "dogrulama"},
}

NASA_URL = (
    "https://power.larc.nasa.gov/api/temporal/monthly/point"
    "?parameters=WS50M,WS10M&community=RE&longitude={lon}&latitude={lat}"
    "&start={bas}&end={bit}&format=JSON"
)


def weibull_moment(hiz: pd.Series) -> tuple[float, float]:
    """Momentler yontemi (Justus): k = (sigma/mu)^-1.086, c = mu / Gamma(1 + 1/k)."""
    h = hiz.dropna()
    h = h[h > 0]
    mu, sigma = h.mean(), h.std()
    k = (sigma / mu) ** -1.086
    c = mu / math.gamma(1 + 1 / k)
    return k, c


def nasa_power(lat, lon, bas, bit) -> pd.DataFrame | None:
    url = NASA_URL.format(lat=lat, lon=lon, bas=bas, bit=bit)
    try:
        # Mac'te python.org kurulumu sistem sertifikalarini gormeyebilir;
        # requests ile gelen certifi paketinin sertifikalarini kullan.
        ctx = None
        try:
            import certifi
            import ssl
            ctx = ssl.create_default_context(cafile=certifi.where())
        except ImportError:
            pass
        with urllib.request.urlopen(url, timeout=120, context=ctx) as r:
            veri = json.load(r)
    except Exception as e:  # ag hatasi vb.
        print(f"   NASA POWER alinamadi: {e}")
        return None
    try:
        p = veri["properties"]["parameter"]
    except (KeyError, TypeError):
        print(f"   NASA POWER beklenmeyen yanit: {str(veri)[:200]}")
        return None
    satirlar = []
    for anahtar, ws50 in p["WS50M"].items():
        ay = int(anahtar[4:])
        if ay == 13:  # yillik ozet satirini atla
            continue
        satirlar.append({
            "ay": pd.Timestamp(year=int(anahtar[:4]), month=ay, day=1),
            "ws50_nasa": np.nan if ws50 == -999 else ws50,
            "ws10_nasa": np.nan if p["WS10M"][anahtar] == -999 else p["WS10M"][anahtar],
        })
    return pd.DataFrame(satirlar).set_index("ay")


def saha_ozeti(anahtar, bilgi, df, nasa) -> dict:
    yillik = df["ws100"].groupby(df.index.year).mean()
    alpha = df["alpha"].median()
    ws50_era5 = (df["ws100"] * (50 / 100) ** alpha).mean()  # 100 m'den 50 m'ye alpha ile
    k, c = weibull_moment(df["ws100"])
    ozet = {
        "saha": anahtar,
        "aciklama": bilgi["ad"],
        "tip": bilgi["tip"],
        "lat": bilgi["lat"],
        "lon": bilgi["lon"],
        "donem": f"{df.index.min().year}-{df.index.max().year}",
        "saat_sayisi": len(df),
        "eksik_deger": int(df[["u10", "v10", "u100", "v100"]].isna().sum().sum()),
        "ort_hiz_10m": round(df["ws10"].mean(), 2),
        "ort_hiz_100m": round(df["ws100"].mean(), 2),
        "weibull_k_100m": round(k, 2),
        "weibull_c_100m": round(c, 2),
        "medyan_alpha": round(alpha, 3),
        "ort_yogunluk": round(df["rho"].mean(), 3),
        "yillik_cv_%": round(100 * yillik.std() / yillik.mean(), 1),
        "en_zayif_yil": f"{yillik.idxmin()} ({yillik.min():.2f})",
        "en_guclu_yil": f"{yillik.idxmax()} ({yillik.max():.2f})",
        "era5_hiz_50m": round(ws50_era5, 2),
    }
    if nasa is not None and nasa["ws50_nasa"].notna().any():
        ozet["nasa_hiz_50m"] = round(nasa["ws50_nasa"].mean(), 2)
        ozet["fark_era5_eksi_nasa_50m"] = round(ws50_era5 - nasa["ws50_nasa"].mean(), 2)
    return ozet


def turbinleri_listele():
    try:
        from windpowerlib import get_turbine_types
    except ImportError:
        sys.exit("windpowerlib kurulu degil: pip install windpowerlib")
    df = get_turbine_types(print_out=False)
    yol = Path("data") / "windpowerlib_turbinler.csv"
    yol.parent.mkdir(exist_ok=True)
    df.to_csv(yol, index=False)
    print(f"{len(df)} turbin tipinde guc egrisi var. Tam liste: {yol}\n")
    aranan = ["V112", "V117", "V126", "V136", "V150", "V90", "E-126", "E-138", "E-141", "N131", "N149", "SWT"]
    secili = df[df["turbine_type"].str.contains("|".join(aranan), regex=True)]
    print("Aday olabilecekler:")
    print(secili.to_string(index=False))


def main():
    p = argparse.ArgumentParser(description="G1 veri fizibilitesi")
    p.add_argument("--sahalar", nargs="*", default=list(SAHALAR), choices=list(SAHALAR))
    p.add_argument("--baslangic", type=int, default=2005)
    p.add_argument("--bitis", type=int, default=2024)
    p.add_argument("--sadece-isle", action="store_true", help="ERA5 indirmeyi atla (var olan dosyalari isle; NASA POWER yine cekilir)")
    p.add_argument("--turbinler", action="store_true", help="windpowerlib turbin listesi")
    a = p.parse_args()

    if a.turbinler:
        turbinleri_listele()
        return

    veri = Path("data")
    (veri / "raw").mkdir(parents=True, exist_ok=True)
    (veri / "processed").mkdir(parents=True, exist_ok=True)

    ozetler = []
    for anahtar in a.sahalar:
        b = SAHALAR[anahtar]
        etiket = f"{anahtar}_{a.baslangic}_{a.bitis}"
        print(f"\n=== {b['ad']} ({b['lat']}, {b['lon']}) ===")
        ham = veri / "raw" / f"era5_{etiket}.zip"
        try:
            if not a.sadece_isle:
                import cdsapi
                cdsapi.Client().retrieve(
                    "reanalysis-era5-single-levels-timeseries",
                    {
                        "variable": [
                            "10m_u_component_of_wind", "10m_v_component_of_wind",
                            "100m_u_component_of_wind", "100m_v_component_of_wind",
                            "2m_temperature", "surface_pressure",
                        ],
                        "location": {"latitude": b["lat"], "longitude": b["lon"]},
                        "date": [f"{a.baslangic}-01-01/{a.bitis}-12-31"],
                        "data_format": "csv",
                    },
                    str(ham),
                )
            df = turet(sutunlari_esle(csv_oku(ham)))
        except Exception as e:
            print(f"   ERA5 hatasi, saha atlandi: {e}")
            continue
        df.to_csv(veri / "processed" / f"era5_{etiket}.csv")
        print("   NASA POWER aliniyor...")
        nasa = nasa_power(b["lat"], b["lon"], a.baslangic, a.bitis)
        if nasa is not None:
            nasa.to_csv(veri / "processed" / f"nasa_{etiket}.csv")
        ozetler.append(saha_ozeti(anahtar, b, df, nasa))
        print(f"   tamam: ort. 100 m hiz {ozetler[-1]['ort_hiz_100m']} m/s")

    if not ozetler:
        sys.exit("Hic saha islenemedi.")
    tablo = pd.DataFrame(ozetler).set_index("saha")
    cikti = veri / "g1_fizibilite_ozet.csv"
    tablo.to_csv(cikti)
    pd.set_option("display.width", 200)
    print("\n================ G1 VERI FIZIBILITE OZETI ================")
    print(tablo.T.to_string())
    print(f"\nKaydedildi: {cikti}")


if __name__ == "__main__":
    main()
