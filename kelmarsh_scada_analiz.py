"""
Kelmarsh SCADA analizi (1. asama, F3/F4/F7 on calismasi).

Ne yapar:
  1. data/kelmarsh/ altindaki yillik SCADA klasorlerinden 6 turbinin 10 dakikalik
     ruzgar hizi, guc, enerji ve kayip verilerini okur.
  2. Gercek uretim, kapasite faktoru, kullanilabilirlik ve kayiplari ozetler.
  3. Normal calisma kayitlarindan ampirik guc egrisini cikarir.
  4. Nasel ruzgar hizini ERA5 ile (gobek yuksekligine tasinmis) karsilastirir:
     sapma, oran, korelasyon.
  5. ERA5 + ampirik guc egrisi ile tahmini uretimi gercekle karsilastirir.

Kullanim:
  python3 kelmarsh_scada_analiz.py
Ciktilar: data/processed/kelmarsh_*.csv
"""

from pathlib import Path

import numpy as np
import pandas as pd

VERI = Path("data")
KLASOR = VERI / "kelmarsh"
ERA5 = VERI / "processed" / "era5_kelmarsh_2005_2024.csv"
NOMINAL_KW = 2050

SUTUNLAR = {
    "# Date and time": "zaman",
    "Wind speed (m/s)": "hiz",
    "Power (kW)": "guc",
    "Energy Export (kWh)": "enerji",
    "Lost Production Total (kWh)": "kayip_toplam",
    "Lost Production to Downtime (kWh)": "kayip_durus",
    "Lost Production to Curtailment (Total) (kWh)": "kayip_kisinti",
}


def scada_oku() -> pd.DataFrame:
    statik = pd.read_csv(KLASOR / "Kelmarsh_WT_static.csv", encoding="utf-8-sig")
    parcalar = []
    for dosya in sorted(KLASOR.glob("Kelmarsh_SCADA_*/Turbine_Data_Kelmarsh_*.csv")):
        no = int(dosya.name.split("_")[3])
        df = pd.read_csv(dosya, skiprows=9, usecols=lambda c: c in SUTUNLAR, low_memory=False)
        df = df.rename(columns=SUTUNLAR)
        df["zaman"] = pd.to_datetime(df["zaman"], utc=True)
        df["turbin"] = no
        df["gobek_m"] = statik.loc[statik["Title"] == f"Kelmarsh {no}", "Hub Height (m)"].iloc[0]
        parcalar.append(df)
        print(f"  okundu: {dosya.name} ({len(df)} satir)")
    return pd.concat(parcalar, ignore_index=True), statik


def main():
    scada, statik = scada_oku()
    cod = pd.Timestamp("2016-04-15", tz="UTC")  # ticari isletme baslangici
    scada = scada[scada["zaman"] >= cod + pd.Timedelta(days=16)]  # 1 Mayis'tan itibaren

    # --- 1. Uretim ozeti ---
    print("\n=== 1. GERCEK URETIM (Mayis 2016 sonrasi, 6 turbin) ===")
    sure_saat = (scada["zaman"].max() - scada["zaman"].min()).total_seconds() / 3600
    toplam = scada.groupby("turbin").agg(
        enerji_MWh=("enerji", lambda x: x.sum() / 1000),
        kayip_MWh=("kayip_toplam", lambda x: x.sum() / 1000),
        kisinti_MWh=("kayip_kisinti", lambda x: x.sum() / 1000),
        durus_MWh=("kayip_durus", lambda x: x.sum() / 1000),
        hiz_veri_orani=("hiz", lambda x: x.notna().mean()),
        ort_hiz=("hiz", "mean"),
    )
    toplam["kapasite_faktoru"] = toplam["enerji_MWh"] * 1000 / (NOMINAL_KW * sure_saat)
    toplam["kayip_orani"] = toplam["kayip_MWh"] / (toplam["enerji_MWh"] + toplam["kayip_MWh"])
    toplam["gobek_m"] = statik.set_index(statik["Title"].str.split().str[-1].astype(int))["Hub Height (m)"]
    print(f"Donem: {scada['zaman'].min():%Y-%m-%d} -> {scada['zaman'].max():%Y-%m-%d} ({sure_saat/24:.0f} gun)")
    print(toplam.round(3).to_string())
    cf_santral = toplam["enerji_MWh"].sum() * 1000 / (6 * NOMINAL_KW * sure_saat)
    kayip_santral = toplam["kayip_MWh"].sum() / (toplam["enerji_MWh"].sum() + toplam["kayip_MWh"].sum())
    print(f"Santral kapasite faktoru: {cf_santral:.3f} | toplam kayip orani: {kayip_santral:.3%}")
    toplam.to_csv(VERI / "processed" / "kelmarsh_uretim_ozeti.csv")

    # --- 2. Ampirik guc egrisi (normal calisma: kayip yok, veri tam) ---
    print("\n=== 2. AMPIRIK GUC EGRISI (normal calisma kayitlari) ===")
    normal = scada.dropna(subset=["hiz", "guc"])
    normal = normal[(normal["kayip_toplam"].fillna(0) <= 0.5) & (normal["guc"] > -50)]
    kutular = np.arange(0, 25.5, 0.5)
    normal = normal.assign(kutu=pd.cut(normal["hiz"], kutular, labels=kutular[:-1] + 0.25))
    egri = normal.groupby("kutu", observed=True)["guc"].agg(["mean", "count"])
    egri = egri[egri["count"] >= 20]
    egri.index = egri.index.astype(float)
    egri.to_csv(VERI / "processed" / "kelmarsh_ampirik_guc_egrisi.csv")
    print(f"Kullanilan 10-dk kayit: {len(normal)} / {len(scada)} ({len(normal)/len(scada):.1%})")
    for v in [3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]:
        k = v + 0.25
        if k in egri.index:
            print(f"  {v:>4.1f}-{v+0.5:<4.1f} m/s : {egri.loc[k, 'mean']:7.0f} kW  ({egri.loc[k, 'mean']/NOMINAL_KW:.0%})")

    # --- 3. ERA5 ile karsilastirma (saatlik) ---
    print("\n=== 3. NASEL RUZGAR HIZI vs ERA5 (gobek yuksekligi, saatlik) ===")
    era5 = pd.read_csv(ERA5, index_col=0, parse_dates=True)
    # 10-dk kayitlari, ERA5'in anlik saat degerine ortalanmis saatlere topla
    s = scada.copy()
    s["saat"] = (s["zaman"] + pd.Timedelta(minutes=35)).dt.floor("h")
    farm = s.groupby("saat").agg(hiz=("hiz", "mean"), n=("hiz", "count"), gobek=("gobek_m", "mean"),
                                 enerji=("enerji", "sum"), kayip=("kayip_toplam", "sum"))
    farm = farm[farm["n"] >= 30]  # en az ~5 turbin x 6 kayit
    alfa = era5["alpha"].clip(-0.2, 0.8).fillna(era5["alpha"].median())
    era5["hiz_gobek"] = era5["ws100"] * (75.2 / 100) ** alfa  # turbin ortalamasi gobek ~75.2 m
    j = farm.join(era5[["hiz_gobek", "ws100"]], how="inner").dropna()
    sapma = j["hiz"].mean() - j["hiz_gobek"].mean()
    print(f"Ortak saat: {len(j)}")
    print(f"Ort. nasel hizi: {j['hiz'].mean():.2f} m/s | ERA5 (gobek): {j['hiz_gobek'].mean():.2f} m/s")
    print(f"Sapma (olcum - ERA5): {sapma:+.2f} m/s | oran olcum/ERA5: {j['hiz'].mean()/j['hiz_gobek'].mean():.3f}")
    print(f"Saatlik korelasyon: {j['hiz'].corr(j['hiz_gobek']):.3f} | gunluk: "
          f"{j[['hiz','hiz_gobek']].resample('D').mean().corr().iloc[0,1]:.3f} | aylik: "
          f"{j[['hiz','hiz_gobek']].resample('MS').mean().corr().iloc[0,1]:.3f}")
    ay = j[["hiz", "hiz_gobek"]].resample("MS").mean()
    ay["oran"] = ay["hiz"] / ay["hiz_gobek"]
    print("Aylik (olcum, ERA5, oran):")
    print(ay.round(2).to_string())
    j.to_csv(VERI / "processed" / "kelmarsh_era5_karsilastirma_saatlik.csv")

    # --- 4. ERA5 + ampirik egri ile uretim tahmini ---
    print("\n=== 4. ERA5'TEN URETIM TAHMINI vs GERCEK (ayni saatler) ===")
    def egriden(v):
        return np.interp(v, egri.index.values, egri["mean"].values, left=0, right=0)
    for ad, carpan in [("ERA5 duzeltmesiz", 1.0), ("ERA5 x olcum/ERA5 orani", j["hiz"].mean() / j["hiz_gobek"].mean())]:
        tahmin = egriden(j["hiz_gobek"] * carpan) * 6 / 1000  # MWh/saat, 6 turbin
        gercek_brut = (j["enerji"] + j["kayip"]) / 1000      # kayiplar geri eklenmis (brut)
        print(f"  {ad:<26}: tahmin {tahmin.sum():8.0f} MWh | gercek brut {gercek_brut.sum():8.0f} MWh | "
              f"hata {100*(tahmin.sum()/gercek_brut.sum()-1):+.1f}%")
    print("\nNot: nasel anemometresi rotorun arkasinda olctugu icin serbest akis hizini tam vermez;\n"
          "sapma degeri on bulgudur. Tum yillar indirilince tekrarlanacak.")


if __name__ == "__main__":
    main()
