"""
Kelmarsh ampirik guc egrisini olgun isletme yillarindan (2017-2024) yeniden kurar.

Neden: 2016 (ilk isletme yili) egrisi diger tum yillardan dusuk; turbinler 12-16 m/s'de nominal
guce (2050 kW) ulasmiyor (~1960 kW), 9-11 m/s'de %3-6 dusuk (devreye alma / guc sinirlamasi).
Ayrica yildan yila egride ~%2'lik sola kayma var (nasel anemometresi kaymasi ile tutarli).

Girdi : data/processed/kelmarsh_scada_ara/<yil>.csv (kelmarsh_scada_birlestir.py)
Cikti : data/processed/kelmarsh_ampirik_guc_egrisi.csv      (yeni referans, 2017-2024)
        data/processed/kelmarsh_ampirik_guc_egrisi_2016.csv (eski egri, karsilastirma icin)
        data/processed/kelmarsh_guc_egrisi_yillara_gore.csv
Normal calisma: hiz ve guc dolu, kayip <= 0,5 kWh, guc > -50 kW. 0,5 m/s kutular, en az 20 kayit.
Kullanim:  python3 guc_egrisi_guncelle.py
"""

import shutil
from pathlib import Path

import numpy as np
import pandas as pd

P = Path("data") / "processed"
YILLAR = range(2017, 2025)


def main():
    parca = []
    for y in range(2016, 2025):
        d = pd.read_csv(P / "kelmarsh_scada_ara" / f"{y}.csv", usecols=["hiz", "guc", "kayip"])
        d["yil"] = y
        parca.append(d)
    s = pd.concat(parca)
    s = s.dropna(subset=["hiz", "guc"])
    s = s[(s["kayip"].fillna(0) <= 0.5) & (s["guc"] > -50)]
    kutu = np.arange(0, 26, 0.5)
    s["kutu"] = pd.cut(s["hiz"], kutu, labels=kutu[:-1] + 0.25).astype(float)

    s.groupby(["kutu", "yil"])["guc"].mean().unstack().to_csv(P / "kelmarsh_guc_egrisi_yillara_gore.csv")
    eski = P / "kelmarsh_ampirik_guc_egrisi.csv"
    yedek = P / "kelmarsh_ampirik_guc_egrisi_2016.csv"
    if not yedek.exists():
        shutil.copy(eski, yedek)

    yeni = s[s["yil"].isin(YILLAR)].groupby("kutu")["guc"].agg(["mean", "count"])
    yeni = yeni[yeni["count"] >= 20]
    yeni.index.name = "kutu"
    yeni.to_csv(eski)

    e16 = pd.read_csv(yedek, index_col=0)["mean"]
    print(f"Normal calisma kaydi (2017-2024): {int(yeni['count'].sum())}")
    print(f"Yeni egri {yeni.index.min()}-{yeni.index.max()} m/s, {len(yeni)} kutu")
    print("hiz  2016 egrisi  yeni egri  fark")
    for v in (4.25, 6.25, 8.25, 9.25, 10.25, 11.25, 12.25, 14.25):
        a, b = e16.get(v, np.nan), yeni["mean"].get(v, np.nan)
        print(f"{v:5.2f} {a:10.0f} {b:10.0f}  %{100*(b/a-1):+5.1f}")


if __name__ == "__main__":
    main()
