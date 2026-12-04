"""
A2 + diger belirsizlikler: toplam P50/P90 (1, 10, 20 yillik ufuk).

Iki tur belirsizlik:
  - Yillar arasi degiskenlik (hava sansi): a2_model.py'nin simule ettigi yillik uretimler.
    Yildan yila degisir; uzun ufukta ortalamasi alininca kuculur (~ 1/sqrt(N)).
  - Sistematik belirsizlikler: proje boyunca SABIT kalan hatalar (ERA5/kalibrasyon, uzun donem
    temsil, kayiplar). Ufuk uzasa da kuculmez -> uzun vadeli P90'i bunlar belirler.
Monte Carlo: her "proje omru" icin N yil simulasyondan cekilir (aylik katman ARIMA(0,0,0) ->
yillar bagimsiz), sistematik carpanlar omur basina bir kez cekilir.

Sahaya gore kalibrasyon:
  - Kelmarsh: 2016 SCADA ile uretim duzeyinde kalibrasyon k = gercek brut / tahmin
    (enerji + kayip geri eklenmis vs ERA5 x0,91 + guc egrisi). Belirsizligi haftalik blok bootstrap
    + eksik mevsim + yil temsili.
  - Olcumsuz saha (Hill of Towie; 2. asamadaki Turkiye sahalari da boyle): k = 1, ERA5 ruzgar hizi
    sapmasi icin sigma_v senaryosu; enerjiye dogrusal olmayan egri ile cevrilir.

Varsayimlar (VARSAYIM ile isaretli) parametre olarak en ustte; kaynakla dogrulanacak.

Once a2_model.py calistirilmis olmali (simulasyon_yillik.csv'ler).
Kullanim:
  python3 a2_belirsizlik.py
Ciktilar: data/processed/a2_belirsizlik/
"""

from pathlib import Path

import numpy as np
import pandas as pd

import a2_model as A2

VERI = Path("data")
CIKTI = VERI / "processed" / "a2_belirsizlik"
N_OMUR = 20000
UFUKLAR = (1, 10, 20)
Z90 = 1.2816

# ---------------------------------------------------------------- varsayimlar
KAYIP = dict(
    kullanilabilirlik=(0.015, 0.010),  # ort, sigma. Ortalama: Kelmarsh 2016 olcumu %1,5; sigma VARSAYIM
    elektrik=(0.015, 0.005),           # VARSAYIM: turbin cikisindan sayaca elektrik kaybi
)
SIGMA_KAL_EKSIK_MEVSIM = 0.011   # Ocak-Nisan yok: aylik oran std 0,068 x (4/12) / sqrt(4)
SIGMA_KAL_YIL_TEMSIL = 0.020     # VARSAYIM: tek (kismi) yilin sapmasi baska yillarda farkli olabilir
SIGMA_V_SENARYO = (0.03, 0.05, 0.07, 0.10)   # olcumsuz saha: ERA5 hiz sapmasi senaryolari
SIGMA_V_VARSAYILAN = 0.07                    # VARSAYIM (literaturle dogrulanacak)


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


def kelmarsh_kalibrasyon(egriden, rng):
    j = pd.read_csv(VERI / "processed" / "kelmarsh_era5_karsilastirma_saatlik.csv", index_col=0,
                    parse_dates=True)
    sk = A2.SAHALAR["kelmarsh"]
    j["tahmin"] = egriden(j["hiz_gobek"] * sk["oran"]) * sk["n_turbin"] / 1000 * j["n"] / 36
    j["gercek"] = (j["enerji"] + j["kayip"]) / 1000
    k = j["gercek"].sum() / j["tahmin"].sum()
    w = j[["tahmin", "gercek"]].resample("W").sum()
    bs = [(lambda s: s["gercek"].sum() / s["tahmin"].sum())(w.iloc[rng.integers(0, len(w), len(w))])
          for _ in range(3000)]
    ay = j[["tahmin", "gercek"]].resample("MS").sum()
    ay_oran = ay["gercek"] / ay["tahmin"]
    s_ist = float(np.std(bs))
    s_top = np.sqrt(s_ist ** 2 + SIGMA_KAL_EKSIK_MEVSIM ** 2 + SIGMA_KAL_YIL_TEMSIL ** 2)
    return k, s_ist, s_top, ay_oran, len(j)


def omurler(aep_sim, n_yil, rng):
    """N_OMUR x n_yil: simule yillardan bagimsiz cekim -> omur ortalamasi."""
    return aep_sim[rng.integers(0, len(aep_sim), (N_OMUR, n_yil))].mean(axis=1)


def sistematik(kaynaklar, rng):
    """Her kaynak icin omur basina tek carpan; hepsinin carpimi."""
    f = np.ones(N_OMUR)
    for _, (tur, a, b) in kaynaklar.items():
        if tur == "normal_carpan":           # (1 + N(0, b)) x a
            f *= a * (1 + rng.normal(0, b, N_OMUR))
        elif tur == "kayip":                 # (1 - L), L ~ N(a, b), [0, 0.5] arasi
            f *= 1 - np.clip(rng.normal(a, b, N_OMUR), 0, 0.5)
        elif tur == "hiz":                   # enerji = g(eps_v), eps_v ~ N(0, a), b = g fonksiyonu
            f *= b(rng.normal(0, a, N_OMUR))
    return f


def sigma_enerji(tur, a, b):
    if tur == "normal_carpan":
        return b
    if tur == "kayip":
        return b / (1 - a)
    return (b(a) - b(-a)) / 2   # hiz: +-1 sigma'nin enerjideki yari genisligi


def saha_analizi(kod, rng, yaz):
    saha = A2.SAHALAR[kod]
    egriden, _ = A2.guc_egrisi(saha)
    yol = A2.CIKTI / kod / "simulasyon_yillik.csv"
    if not yol.exists():
        raise SystemExit(f"{yol} yok: once 'python3 a2_model.py' calistirin.")
    aep_sim = pd.read_csv(yol)["aep_MWh"].to_numpy()
    v = ruzgar_serisi(saha)
    g = enerji_carpani_fonk(v, egriden)
    cv = aep_sim.std() / aep_sim.mean()
    yaz(f"\n{'=' * 70}\n{saha['ad']}\n{'=' * 70}")
    yaz(f"A2 simulasyonu: {len(aep_sim)} yil, ort {aep_sim.mean():,.0f} MWh, yillar arasi CV %{100*cv:.1f}")
    yaz(f"Enerji duyarliligi: hiz +%1 -> uretim %{100*(g(0.01)-1):+.2f}; hiz +%10 -> %{100*(g(0.10)-1):+.1f}, "
        f"-%10 -> %{100*(g(-0.10)-1):+.1f}")

    kaynaklar = {}
    if kod == "kelmarsh":
        k, s_ist, s_kal, ay_oran, n_saat = kelmarsh_kalibrasyon(egriden, rng)
        yaz(f"Kalibrasyon (2016 SCADA, {n_saat} saat): k = gercek brut / tahmin = {k:.3f} "
            f"(zincir uretimi %{100*(1/k-1):.1f} fazla tahmin ediyordu)")
        yaz(f"  aylik oran: {', '.join(f'{x:.2f}' for x in ay_oran.values)} (std {ay_oran.std():.3f})")
        yaz(f"  sigma: istatistik (haftalik blok bootstrap) %{100*s_ist:.1f}, eksik mevsim "
            f"%{100*SIGMA_KAL_EKSIK_MEVSIM:.1f}, yil temsili %{100*SIGMA_KAL_YIL_TEMSIL:.1f} (VARSAYIM) "
            f"-> toplam %{100*s_kal:.1f}")
        kaynaklar["ERA5/kalibrasyon"] = ("normal_carpan", k, s_kal)
    else:
        yaz(f"Olcum yok: kalibrasyon k = 1; ERA5 hiz sapmasi sigma_v = %{100*SIGMA_V_VARSAYILAN:.0f} (VARSAYIM)")
        kaynaklar["ERA5 hiz sapmasi"] = ("hiz", SIGMA_V_VARSAYILAN, g)
    kaynaklar["uzun donem temsil"] = ("normal_carpan", 1.0, cv / np.sqrt(20))   # 20 yillik gecmis ortalamasi
    kaynaklar["kullanilabilirlik"] = ("kayip", *KAYIP["kullanilabilirlik"])
    kaynaklar["elektrik kaybi"] = ("kayip", *KAYIP["elektrik"])

    # --- Monte Carlo
    f_sis = sistematik(kaynaklar, rng)
    ort_carpan = np.mean(f_sis)
    satirlar = []
    for n in UFUKLAR:
        ruzgar = omurler(aep_sim, n, rng)
        toplam = ruzgar * f_sis
        sadece_ruzgar = ruzgar * ort_carpan          # ayni ortalama, sistematik belirsizlik yok
        s_sis = [sigma_enerji(*kaynaklar[k_]) for k_ in kaynaklar]
        s_top_analitik = np.sqrt((cv ** 2) / n + np.sum(np.square(s_sis)))
        p50 = np.median(toplam)
        satirlar.append({
            "ufuk (yil)": n,
            "P50 (MWh/yil)": p50,
            "P90 sadece ruzgar": np.quantile(sadece_ruzgar, 0.1),
            "P90 toplam": np.quantile(toplam, 0.1),
            "P90/P50-1 sadece ruzgar %": 100 * (np.quantile(sadece_ruzgar, 0.1) / np.median(sadece_ruzgar) - 1),
            "P90/P50-1 toplam %": 100 * (np.quantile(toplam, 0.1) / p50 - 1),
            "analitik P90/P50-1 %": -100 * Z90 * s_top_analitik,
            "P99 toplam": np.quantile(toplam, 0.01),
        })
    tablo = pd.DataFrame(satirlar).set_index("ufuk (yil)")

    katki = pd.Series({"yillar arasi (1 yil)": cv, "yillar arasi (20 yil ort.)": cv / np.sqrt(20),
                       **{k_: sigma_enerji(*kaynaklar[k_]) for k_ in kaynaklar}}, name="sigma (enerji)")
    yaz("\nBelirsizlik kaynaklari (1 sigma, enerji %):")
    for k_, s_ in katki.items():
        yaz(f"  {k_:<28} %{100*s_:5.1f}")
    yaz(f"Ortalama sistematik carpan (kalibrasyon x kayiplar): {ort_carpan:.3f} -> net P50, A2 brut "
        f"ortalamasinin %{100*ort_carpan:.1f}'i")
    yaz("\n" + tablo.to_string(float_format=lambda x: f"{x:,.1f}"))

    # --- olcumsuz saha: sigma_v senaryolari
    senaryo = None
    if kod != "kelmarsh":
        sat = []
        ruzgar20 = omurler(aep_sim, 20, rng)
        for sv in SIGMA_V_SENARYO:
            kk = dict(kaynaklar, **{"ERA5 hiz sapmasi": ("hiz", sv, g)})
            t = ruzgar20 * sistematik(kk, rng)
            sat.append({"sigma_v %": 100 * sv, "enerji sigma %": 100 * sigma_enerji("hiz", sv, g),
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
    return dict(ad=saha["ad"], tablo=tablo, katki=katki, senaryo=senaryo, aep_sim=aep_sim, f_sis=f_sis,
                ort=ort_carpan)


def grafik(sonuclar, rng):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, len(sonuclar), figsize=(7 * len(sonuclar), 9), squeeze=False)
    for i, (kod, s) in enumerate(sonuclar.items()):
        k = s["katki"].drop("yillar arasi (1 yil)")
        ax[0, i].barh(k.index[::-1], 100 * k.values[::-1], color=["C3" if "arasi" in x else "C0"
                                                                    for x in k.index[::-1]])
        top = np.sqrt(np.sum(k.values ** 2))
        ax[0, i].set(title=f"{s['ad']}\n20 yillik ortalama icin belirsizlik (toplam %{100*top:.1f})",
                     xlabel="1 sigma, enerji %")
        n_ = np.arange(1, 21)
        p90_r, p90_t = [], []
        for n in n_:
            r = omurler(s["aep_sim"], n, rng)
            p90_r.append(100 * (np.quantile(r * s["ort"], 0.1) / np.median(r * s["ort"]) - 1))
            t = r * s["f_sis"]
            p90_t.append(100 * (np.quantile(t, 0.1) / np.median(t) - 1))
        ax[1, i].plot(n_, p90_r, "o-", label="Sadece ruzgar (hava sansi)")
        ax[1, i].plot(n_, p90_t, "s-", label="Toplam (+ sistematik)")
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

    sonuclar = {k: saha_analizi(k, rng, yaz) for k in A2.SAHALAR}
    grafik(sonuclar, rng)
    yaz("\nNot: P50/P90 net uretim (kalibrasyon, kullanilabilirlik ve elektrik kaybi dahil). VARSAYIM "
        "isaretli degerler kaynakla dogrulanacak; Kelmarsh 2017-2024 SCADA inince kalibrasyon "
        "belirsizligi kuculecek.")
    (CIKTI / "ozet.txt").write_text("\n".join(rapor), encoding="utf-8")
    print(f"\nCiktilar: {CIKTI}/")


if __name__ == "__main__":
    main()
