"""
Kelmarsh SCADA 2016-2024: tum yillari okur, temizler, saatlik tek dosyaya indirir.

Bilinen sorun: 2023 ve 2024 Turbine_Data dosyalari (~2,9 GB/turbin) tum yili ~41 kez tekrar ediyor;
her zaman damgasinin yalnizca bir kopyasi dolu, digerleri tamamen NaN (Greenbyte disa aktarma hatasi).
Cozum: tamamen NaN olan satirlar pandas'a verilmeden elenir; kalan tekrarlar icin her kolonun ilk dolu
degeri alinir.

Cikti:
  data/processed/kelmarsh_scada_saatlik_2016_2024.csv   santral, saatlik (ERA5 saatine ortalanmis)
  data/processed/kelmarsh_scada_yillik_2016_2024.csv    yillik ozet (CF, kayip orani, veri orani)
Kullanim:
  python3 kelmarsh_scada_birlestir.py              (tum yillar; ~birkac dakika)
  python3 kelmarsh_scada_birlestir.py --yil 2023   (tek yil; ara sonuc data/processed/kelmarsh_scada_ara/)
Her yilin ara sonucu kaydedilir; tekrar calistirinca hazir olan yillar yeniden okunmaz.
"""

import argparse
import csv
import io
import time
from pathlib import Path

import pandas as pd

VERI = Path("data")
KLASOR = VERI / "kelmarsh"
NOMINAL_KW, N_TURBIN = 2050, 6
BASLANGIC = pd.Timestamp("2016-05-01", tz="UTC")   # ticari isletme 15/04/2016; ilk tam ay

SUTUNLAR = {
    "# Date and time": "zaman",
    "Wind speed (m/s)": "hiz",
    "Power (kW)": "guc",
    "Energy Export (kWh)": "enerji",
    "Lost Production Total (kWh)": "kayip",
    "Lost Production to Downtime (kWh)": "kayip_durus",
    "Lost Production to Curtailment (Total) (kWh)": "kayip_kisinti",
}


def oku(dosya: Path) -> pd.DataFrame:
    """Greenbyte CSV: 9 yorum satiri + baslik. Tamamen NaN satirlari hizlica eler."""
    with open(dosya, "rb") as f:
        bas = [f.readline() for _ in range(10)]
        # baslikta virgul iceren tirnakli adlar var ("Wind speed, Minimum (m/s)") -> csv modulu ile ayristir
        baslik = next(csv.reader([bas[9].decode("utf-8-sig")]))
        baslik = [c.strip() for c in baslik]
        idx = [baslik.index(c) for c in SUTUNLAR]          # yalnizca gereken 7 kolon
        tamamen_nan = len(baslik) - 1
        satirlar = []
        for s in f:
            if s.count(b"NaN") < tamamen_nan:
                p = s.rstrip(b"\r\n").split(b",")
                if len(p) != len(baslik):
                    raise ValueError(f"{dosya.name}: satirda {len(p)} kolon, baslikta {len(baslik)}")
                satirlar.append(b",".join(p[i] for i in idx))
    metin = ",".join(SUTUNLAR).encode() + b"\n" + b"\n".join(satirlar)
    df = pd.read_csv(io.BytesIO(metin)).rename(columns=SUTUNLAR)
    df["zaman"] = pd.to_datetime(df["zaman"], utc=True)
    n_ham = len(satirlar)
    df = df.groupby("zaman", as_index=False).first()   # tekrar varsa her kolonun ilk dolu degeri
    return df, n_ham


ARA = VERI / "processed" / "kelmarsh_scada_ara"


def yil_isle(klasor: Path, yeniden=False) -> Path:
    """Bir yil klasorundeki 6 turbini okur, 10 dk kayitlarini ara dosyaya yazar (onbellek)."""
    yil = klasor.name.split("_")[2]
    hedef = ARA / f"{yil}.csv"
    if hedef.exists() and not yeniden:
        print(f"  {yil}: hazir ({hedef.name})")
        return hedef
    parcalar = []
    for dosya in sorted(klasor.glob("Turbine_Data_Kelmarsh_*.csv")):
        no = int(dosya.name.split("_")[3])
        t1 = time.time()
        df, n_ham = oku(dosya)
        df["turbin"] = no
        parcalar.append(df)
        print(f"  {yil}/T{no}: {len(df):6d} kayit (dolu ham satir {n_ham}) [{time.time()-t1:4.1f} sn]")
    ARA.mkdir(parents=True, exist_ok=True)
    pd.concat(parcalar, ignore_index=True).to_csv(hedef, index=False)
    return hedef


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--yil", nargs="*", help="yalnizca bu yillari isle (birlestirme yapilmaz)")
    ap.add_argument("--yeniden", action="store_true", help="ara sonuclari yok sayip yeniden oku")
    a = ap.parse_args()
    t0 = time.time()
    klasorler = sorted(KLASOR.glob("Kelmarsh_SCADA_*"))
    if a.yil:
        for k in klasorler:
            if k.name.split("_")[2] in a.yil:
                yil_isle(k, a.yeniden)
        print(f"Sure {time.time()-t0:.0f} sn")
        return
    dosyalar = [yil_isle(k, a.yeniden) for k in klasorler]
    s = pd.concat([pd.read_csv(d, parse_dates=["zaman"]) for d in dosyalar], ignore_index=True)
    s["zaman"] = pd.to_datetime(s["zaman"], utc=True)
    s = s[s["zaman"] >= BASLANGIC].sort_values(["zaman", "turbin"])
    tekrar = s.duplicated(["zaman", "turbin"]).sum()
    print(f"Toplam {len(s)} turbin-10dk kaydi, {s['zaman'].min():%Y-%m-%d} - {s['zaman'].max():%Y-%m-%d}, "
          f"yillar arasi tekrar {tekrar}")
    s = s.drop_duplicates(["zaman", "turbin"])

    # ERA5 anlik saat degerine ortalanmis saat: hh:30 ... hh+1:20 kayitlari -> hh+1
    s["saat"] = (s["zaman"] + pd.Timedelta(minutes=35)).dt.floor("h")
    farm = s.groupby("saat").agg(hiz=("hiz", "mean"), n=("hiz", "count"), n_kayit=("turbin", "size"),
                                 guc_kW=("guc", "sum"), enerji=("enerji", "sum"), kayip=("kayip", "sum"),
                                 kayip_durus=("kayip_durus", "sum"), kayip_kisinti=("kayip_kisinti", "sum"))
    farm.to_csv(VERI / "processed" / "kelmarsh_scada_saatlik_2016_2024.csv")

    yil = s.groupby(s["zaman"].dt.year).agg(enerji_MWh=("enerji", lambda x: x.sum() / 1000),
                                            kayip_MWh=("kayip", lambda x: x.sum() / 1000),
                                            kisinti_MWh=("kayip_kisinti", lambda x: x.sum() / 1000),
                                            hiz_veri_orani=("hiz", lambda x: x.notna().mean()),
                                            kayit=("turbin", "size"), ort_hiz=("hiz", "mean"))
    saat_yil = s.groupby(s["zaman"].dt.year)["zaman"].agg(lambda z: (z.max() - z.min()).total_seconds() / 3600)
    yil["kayit_orani"] = yil["kayit"] / (saat_yil * 6 * N_TURBIN)
    yil["CF_net"] = yil["enerji_MWh"] * 1000 / (NOMINAL_KW * N_TURBIN * saat_yil)
    yil["CF_brut"] = (yil["enerji_MWh"] + yil["kayip_MWh"]) * 1000 / (NOMINAL_KW * N_TURBIN * saat_yil)
    yil["kayip_orani"] = yil["kayip_MWh"] / (yil["enerji_MWh"] + yil["kayip_MWh"])
    yil.to_csv(VERI / "processed" / "kelmarsh_scada_yillik_2016_2024.csv")
    print("\nYillik ozet (2016: Mayis-Aralik):")
    print(yil.round(3).to_string())
    print(f"\nToplam sure {time.time()-t0:.0f} sn")


if __name__ == "__main__":
    main()
