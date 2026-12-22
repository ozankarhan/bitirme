"""
A2 + diger belirsizlikler: toplam P50/P90 (1, 10, 20 yillik ufuk).

Uc tur belirsizlik:
  - Hava sansi (yillar arasi degiskenlik): a2_model.py'nin simule ettigi yillik uretimler.
  - Yildan yila oynayan diger etkiler: kalibrasyon hatasi (zincirin o yilki sapmasi) ve
    kullanilabilirlik kaybi her yil farkli; uzun ufukta ortalamasi alininca kuculur (~1/sqrt(N)).
  - Sistematik belirsizlikler: proje boyunca SABIT kalan hatalar (kalibrasyonun / kayiplarin uzun
    donem ortalamasi, ERA5 hiz sapmasi, uzun donem temsil, elektrik kaybi). Ufuk uzasa da kuculmez.
Monte Carlo: her "proje omru" icin N yil simulasyondan cekilir (aylik katman ARIMA(0,0,0) ->
yillar bagimsiz); yillik etkiler her yil, sistematik etkiler omur basina bir kez cekilir.

Sahaya gore:
  - Kelmarsh: kalibrasyon ve kayiplar 2017-2024 SCADA'dan (a2_backtest.py ciktisi):
    k_y = gercek brut / tahmin (ERA5 x0,91 + guc egrisi), kayip_y = 1 - net / brut.
    Ortalama -> merkez; yillar arasi std -> yillik; std / sqrt(yil sayisi) -> sistematik.
  - Olcumsuz saha (Hill of Towie; 2. asamadaki Turkiye sahalari da boyle): k = 1, ERA5 ruzgar hizi
    sapmasi icin sigma_v senaryosu (dogrusal olmayan enerji egrisiyle); kayiplar ve zincirin yillik
    sapmasi Kelmarsh'tan aktarilir.
Varsayimlarin kaynaklari parametrelerin yaninda yazili.

Calistirma sirasi: a2_model.py -> a2_backtest.py -> a2_belirsizlik.py
Kullanim:  python3 a2_belirsizlik.py
Ciktilar: data/processed/a2_belirsizlik/
"""

from pathlib import Path

import numpy as np
import pandas as pd

import a2_model as A2

VERI = Path("data")
CIKTI = VERI / "processed" / "a2_belirsizlik"
KALIBRASYON = VERI / "processed" / "a2_backtest" / "kelmarsh_yillik_kalibrasyon.csv"
N_OMUR = 20000
UFUKLAR = (1, 10, 20)
Z90 = 1.2816
TAM_YILLAR = range(2017, 2025)      # 2016 kismi yil (Mayis-Aralik), disarida

# ---------------------------------------------------------------- varsayimlar
# Elektrik kaybi (jeneratorden sayaca): enerji verimi raporlarinda tipik %2 (ornek: Sudenai RES EYA,
# EMD 2007, UNFCCC JI). Kelmarsh SCADA "Energy Export" turbin cikisinda -> bu kayip ayrica uygulanir.
ELEKTRIK = (0.020, 0.005)
# Olcumsuz sahada ERA5 hiz sapmasinin belirsizligi (1 sigma), arazi tipine gore. Literatur:
# Gualtieri 2021 (Energies 14:4169): duz Cabauw sahasinda sapma %7 icinde, kiyidaki Humansdorp'ta %14,
# daglik Boulder ve Ghoroghchi'de cok daha buyuk dusuk tahmin. Kelmarsh'ta biz ~%9-10 olctuk.
# Wang vd. (Imperial College, arXiv 2511.04781; 319 UK santrali): en buyuk dusuk tahmin Iskoc daglik
# bolgesinde ve Galler daglarinda. Engebeli icin %10 bir alt sinir. Isaret arazi tipinden kestirilebilir ama
# buyuklugu belirsiz -> sigma olarak alinir.
SIGMA_V_ARAZI = {"duz": 0.07, "engebeli": 0.10}
SAHA_ARAZI = {"kelmarsh": "duz", "hill_of_towie": "engebeli"}
SIGMA_V_SENARYO = (0.03, 0.05, 0.07, 0.10, 0.14)   # duyarlilik tablosu


def ruzgar_serisi(saha):
    df = pd.read_csv(VERI / "processed" / saha["era5"], index_col=0, parse_dates=True)
    alfa = df["alpha"].clip(-0.2, 0.8).fillna(df["alpha"].median())
    return (df["ws100"] * (saha["gobek_m"] / 100) ** alfa * saha["oran"]).clip(lower=0).to_numpy()


def enerji_carpani_fonk(v, egriden):
    """Ruzgar hizi (1+eps) ile carpilinca uretim kac katina cikar (dogrusal degil)."""
    eps = np.linspace(-0.4, 0.4, 81)
    e0 = egriden(v).mean()
    oran = np.array([egriden(v * (1 + e)).mean() / e0 for e in eps])
    return lambda x: np.interp(x, eps, oran)


def scada_istatistikleri():
    if not KALIBRASYON.exists():
        raise SystemExit(f"{KALIBRASYON} yok: once 'python3 a2_backtest.py' calistirin.")
    y = pd.read_csv(KALIBRASYON, index_col=0).loc[list(TAM_YILLAR)]
    n = len(y)
    return dict(n=n, k=y["k"].mean(), k_yil=y["k"].std(), k_sis=y["k"].std() / np.sqrt(n),
                L=y["kayip_orani"].mean(), L_yil=y["kayip_orani"].std(),
                L_sis=y["kayip_orani"].std() / np.sqrt(n), tablo=y)


# ---------------------------------------------------------------- Monte Carlo
# Kaynak tanimi: (tur, merkez, sigma_sistematik, sigma_yillik)
#   "carpan": f = merkez * (1 + e_sis + e_yil)
#   "kayip" : f = 1 - clip(merkez + e_sis + e_yil, 0, 0.5)
#   "hiz"   : f = g(e_sis) (enerji egrisi g, merkez alaninda tasinir)
def omur_ornekleri(aep_sim, kaynaklar, n_yil, rng):
    yillar = aep_sim[rng.integers(0, len(aep_sim), (N_OMUR, n_yil))]
    carpan = np.ones((N_OMUR, n_yil))
    for tur, merkez, s_sis, s_yil in kaynaklar.values():
        e_sis = rng.normal(0, s_sis, (N_OMUR, 1)) if (s_sis and tur != "hiz") else 0.0
        e_yil = rng.normal(0, s_yil, (N_OMUR, n_yil)) if s_yil else 0.0
        if tur == "carpan":
            carpan *= merkez * (1 + e_sis + e_yil)
        elif tur == "kayip":
            carpan *= 1 - np.clip(merkez + e_sis + e_yil, 0, 0.5)
        elif tur == "hiz":
            carpan *= merkez(rng.normal(0, s_sis, (N_OMUR, 1)))
    return (yillar * carpan).mean(axis=1)


def sigmalar(tur, merkez, s_sis, s_yil):
    """Enerji cinsinden (sistematik, yillik) 1-sigma."""
    if tur == "hiz":
        return (merkez(s_sis) - merkez(-s_sis)) / 2, 0.0
    if tur == "kayip":
        return s_sis / (1 - merkez), s_yil / (1 - merkez)
    return s_sis, s_yil


def kaynaklari_kur(kod, scada, g, cv):
    """Hava sansi disindaki belirsizlik kaynaklari (A1 ve A2 ayni tanimi kullanir).
    g: hiz -> enerji carpani fonksiyonu; cv: hava sansinin yillik CV'si (uzun donem temsil icin)."""
    kaynaklar = {}
    if kod == "kelmarsh":
        kaynaklar["kalibrasyon"] = ("carpan", scada["k"], scada["k_sis"], scada["k_yil"])
    else:
        kaynaklar["ERA5 hiz sapmasi"] = ("hiz", g, SIGMA_V_ARAZI[SAHA_ARAZI.get(kod, "engebeli")], 0.0)
        kaynaklar["kalibrasyon"] = ("carpan", 1.0, 0.0, scada["k_yil"])
    kaynaklar["uzun donem temsil"] = ("carpan", 1.0, cv / np.sqrt(20), 0.0)
    kaynaklar["kullanilabilirlik"] = ("kayip", scada["L"], scada["L_sis"], scada["L_yil"])
    kaynaklar["elektrik kaybi"] = ("kayip", ELEKTRIK[0], ELEKTRIK[1], 0.0)
    return kaynaklar


def net_carpan(kaynaklar):
    """Merkez degerlerle brut -> net carpani."""
    f = 1.0
    for tur, merkez, _, _ in kaynaklar.values():
        if tur == "carpan":
            f *= merkez
        elif tur == "kayip":
            f *= 1 - merkez
    return f


def saha_analizi(kod, scada, rng, yaz):
    saha = A2.SAHALAR[kod]
    egriden, _ = A2.guc_egrisi(saha)
    yol = A2.CIKTI / kod / "simulasyon_yillik.csv"
    if not yol.exists():
        raise SystemExit(f"{yol} yok: once 'python3 a2_model.py' calistirin.")
    aep_sim = pd.read_csv(yol)["aep_MWh"].to_numpy()
    g = enerji_carpani_fonk(ruzgar_serisi(saha), egriden)
    cv = aep_sim.std() / aep_sim.mean()
    yaz(f"\n{'=' * 70}\n{saha['ad']}\n{'=' * 70}")
    yaz(f"A2 simulasyonu: {len(aep_sim)} yil, ort {aep_sim.mean():,.0f} MWh (brut), hava sansi CV %{100*cv:.1f}")
    yaz(f"Enerji duyarliligi: hiz +%1 -> uretim %{100*(g(0.01)-1):+.2f}; +%10 -> %{100*(g(0.10)-1):+.1f}, "
        f"-%10 -> %{100*(g(-0.10)-1):+.1f}")

    if kod == "kelmarsh":
        yaz(f"Kalibrasyon (SCADA {TAM_YILLAR[0]}-{TAM_YILLAR[-1]}, {scada['n']} yil): k = {scada['k']:.3f}; "
            f"yildan yila std %{100*scada['k_yil']:.1f}, ortalamanin belirsizligi %{100*scada['k_sis']:.1f}")
    else:
        arazi = SAHA_ARAZI.get(kod, "engebeli")
        yaz(f"Olcum yok: k = 1; ERA5 hiz sapmasi sigma_v = %{100*SIGMA_V_ARAZI[arazi]:.0f} ({arazi} arazi, literatur); "
            f"zincirin yildan yila sapmasi Kelmarsh'tan (%{100*scada['k_yil']:.1f})")
    kaynaklar = kaynaklari_kur(kod, scada, g, cv)
    yaz(f"Kullanilabilirlik kaybi (SCADA{'' if kod == 'kelmarsh' else ', Kelmarsh’tan aktarildi'}): "
        f"ort %{100*scada['L']:.1f}, yildan yila std %{100*scada['L_yil']:.1f}, ortalamanin belirsizligi "
        f"%{100*scada['L_sis']:.1f}; elektrik %{100*ELEKTRIK[0]:.1f} +- %{100*ELEKTRIK[1]:.1f} (literatur tipik degeri)")

    s_sis = {k_: sigmalar(*v_)[0] for k_, v_ in kaynaklar.items()}
    s_yil = {k_: sigmalar(*v_)[1] for k_, v_ in kaynaklar.items()}
    satirlar, sadece = [], {}
    for n in UFUKLAR:
        toplam = omur_ornekleri(aep_sim, kaynaklar, n, rng)
        ruzgar = omur_ornekleri(aep_sim, {}, n, rng) * np.median(toplam) / np.median(aep_sim)
        p50 = np.median(toplam)
        s_an = np.sqrt((cv ** 2 + sum(x ** 2 for x in s_yil.values())) / n + sum(x ** 2 for x in s_sis.values()))
        satirlar.append({
            "ufuk (yil)": n, "P50 (MWh/yil)": p50,
            "P90 sadece hava": np.quantile(ruzgar, 0.1), "P90 toplam": np.quantile(toplam, 0.1),
            "P90/P50-1 sadece hava %": 100 * (np.quantile(ruzgar, 0.1) / np.median(ruzgar) - 1),
            "P90/P50-1 toplam %": 100 * (np.quantile(toplam, 0.1) / p50 - 1),
            "analitik P90/P50-1 %": -100 * Z90 * s_an, "P99 toplam": np.quantile(toplam, 0.01)})
    tablo = pd.DataFrame(satirlar).set_index("ufuk (yil)")

    katki = pd.DataFrame({"sistematik": pd.Series(s_sis), "yildan yila": pd.Series(s_yil)})
    katki.loc["hava sansi"] = [0.0, cv]
    katki["20 yillik ortalamada"] = np.sqrt(katki["sistematik"] ** 2 + katki["yildan yila"] ** 2 / 20)
    yaz("\nBelirsizlik kaynaklari (1 sigma, enerji %):")
    yaz((100 * katki).to_string(float_format=lambda x: f"{x:5.1f}"))
    yaz(f"Net P50 / A2 brut P50 = {tablo['P50 (MWh/yil)'].iloc[0] / np.median(aep_sim):.3f}")
    yaz("\n" + tablo.to_string(float_format=lambda x: f"{x:,.1f}"))

    senaryo = None
    if kod != "kelmarsh":
        sat = []
        for sv in SIGMA_V_SENARYO:
            kk = dict(kaynaklar, **{"ERA5 hiz sapmasi": ("hiz", g, sv, 0.0)})
            t = omur_ornekleri(aep_sim, kk, 20, rng)
            sat.append({"sigma_v %": 100 * sv, "enerji sigma %": 100 * sigmalar("hiz", g, sv, 0)[0],
                        "P50": np.median(t), "P90": np.quantile(t, 0.1),
                        "P90/P50-1 %": 100 * (np.quantile(t, 0.1) / np.median(t) - 1)})
        senaryo = pd.DataFrame(sat).set_index("sigma_v %")
        yaz("\nOlcumsuz saha, 20 yillik P90'in ERA5 hiz belirsizligine duyarliligi:")
        yaz(senaryo.to_string(float_format=lambda x: f"{x:,.1f}"))

    klasor = CIKTI / kod
    klasor.mkdir(parents=True, exist_ok=True)
    tablo.to_csv(klasor / "p50_p90_ufuk.csv")
    katki.to_csv(klasor / "belirsizlik_kaynaklari.csv")
    if senaryo is not None:
        senaryo.to_csv(klasor / "sigma_v_senaryolari.csv")
    return dict(ad=saha["ad"], katki=katki, aep_sim=aep_sim, kaynaklar=kaynaklar)


def grafik(sonuclar, rng):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, len(sonuclar), figsize=(7 * len(sonuclar), 9), squeeze=False)
    for i, s in enumerate(sonuclar.values()):
        k = s["katki"]["20 yillik ortalamada"].sort_values()
        ax[0, i].barh(k.index, 100 * k.values, color=["C3" if x == "hava sansi" else "C0" for x in k.index])
        top = np.sqrt(np.sum(k.values ** 2))
        ax[0, i].set(title=f"{s['ad']}\n20 yillik ortalama icin belirsizlik (toplam %{100*top:.1f})",
                     xlabel="1 sigma, enerji %")
        n_ = np.arange(1, 21)
        p90_r, p90_t = [], []
        for n in n_:
            r = omur_ornekleri(s["aep_sim"], {}, n, rng)
            p90_r.append(100 * (np.quantile(r, 0.1) / np.median(r) - 1))
            t = omur_ornekleri(s["aep_sim"], s["kaynaklar"], n, rng)
            p90_t.append(100 * (np.quantile(t, 0.1) / np.median(t) - 1))
        ax[1, i].plot(n_, p90_r, "o-", label="Sadece hava sansi")
        ax[1, i].plot(n_, p90_t, "s-", label="Toplam (+ kalibrasyon, kayiplar, sistematik)")
        ax[1, i].set(title="P90, P50'nin yuzde kac altinda?", xlabel="ufuk: kac yillik ortalama",
                     ylabel="P90/P50 - 1 (%)")
        ax[1, i].grid(alpha=0.3)
        ax[1, i].legend()
    fig.tight_layout()
    fig.savefig(CIKTI / "belirsizlik.png", dpi=120)


def main():
    CIKTI.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(2026)
    rapor = []

    def yaz(s=""):
        print(s)
        rapor.append(s)

    scada = scada_istatistikleri()
    sonuclar = {k: saha_analizi(k, scada, rng, yaz) for k in A2.SAHALAR}
    grafik(sonuclar, rng)
    yaz("\nNot: P50/P90 net uretim (kalibrasyon, kullanilabilirlik ve elektrik kaybi dahil). Hava "
        "yogunlugu duzeltmesi test edildi, AEP etkisi < %0,1 -> uygulanmadi.")
    (CIKTI / "ozet.txt").write_text("\n".join(rapor), encoding="utf-8")
    print(f"\nCiktilar: {CIKTI}/")


if __name__ == "__main__":
    main()
