"""
A2 backtest: model gormedigi yillari tahmin edebiliyor mu?

A) Model testi (ERA5, iki sahada): zamanda 2 katli capraz dogrulama.
   Kat 1: 2005-2014 ile kur -> 2015-2024'u tahmin et. Kat 2: 2015-2024 ile kur -> 2005-2014.
   Her test yili icin modelin yillik uretim (brut) dagilimi ile gercek (ERA5'ten) karsilastirilir.
   Olcutler: P10-P90 araligina dusme orani (beklenen %80), P90 altinda kalma orani (beklenen %10),
   PIT degerleri, CRPS (dusuk = iyi; olasiliksal tahmin icin uygun skor).
   Karsilastirma (taban yontemler): egitim yillarinin kendi dagilimi (10 deger) ve normal dagilim.

B) Gercek uretim testi (Kelmarsh SCADA 2017-2024): yalnizca 2005-2014 ruzgari + 2016 kalibrasyonu
   ile 2017-2024'un gercek net uretimi tahmin edilir (tamamen orneklem disi). Ayrica her yil icin
   kalibrasyon katsayisi k_y ve kayip oranlari: a2_belirsizlik.py varsayimlarinin kontrolu.

Once kelmarsh_scada_birlestir.py calistirilmis olmali (B icin).
Kullanim (Mac'te, .venv acikken; ~2-3 dk):  python3 a2_backtest.py
Ciktilar: data/processed/a2_backtest/
"""

import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import a2_model as A2

VERI = Path("data")
CIKTI = VERI / "processed" / "a2_backtest"
KATLAR = [((2005, 2014), (2015, 2024)), ((2015, 2024), (2005, 2014))]
N_YIL = 1000


def hiz(saha):
    df = pd.read_csv(VERI / "processed" / saha["era5"], index_col=0, parse_dates=True)
    alfa = df["alpha"].clip(-0.2, 0.8).fillna(df["alpha"].median())
    return (df["ws100"] * (saha["gobek_m"] / 100) ** alfa * saha["oran"]).clip(lower=0).dropna()


def crps(ens, y):
    """Ensemble CRPS = E|X - y| - 0.5 E|X - X'| (siralama formulu ile hizli)."""
    x = np.sort(np.asarray(ens))
    n = len(x)
    return np.mean(np.abs(x - y)) - np.sum((2 * np.arange(1, n + 1) - n - 1) * x) / n ** 2


def degerlendir(ens, gercek):
    """ens: tahmin dagilimi ornekleri; gercek: test yillari (Series)."""
    p10, p90 = np.quantile(ens, [0.9, 0.1])
    return dict(
        aralikta=np.mean((gercek >= p90) & (gercek <= p10)),
        p90_alti=np.mean(gercek < p90),
        crps=np.mean([crps(ens, y) for y in gercek]),
        ort_fark=100 * (np.mean(ens) / gercek.mean() - 1),
    )


# ================================================================ A) model testi
def model_testi(kod, rng, yaz):
    saha = A2.SAHALAR[kod]
    v = hiz(saha)
    egriden, _ = A2.guc_egrisi(saha)
    aep = A2.yillik_aep(v.to_numpy(), egriden, v.index.year.to_numpy(), saha["n_turbin"])
    satirlar, pit, sim_kat = [], [], {}
    for (e0, e1), (t0, t1) in KATLAR:
        t = time.time()
        egitim = v[(v.index.year >= e0) & (v.index.year <= e1)]
        M = A2.model_kur(egitim, lambda s: None, 5 * A2.SAAT_YIL)
        v_sim = A2.simule_et(M, N_YIL, rng)
        sim = A2.yillik_aep(v_sim, egriden, np.repeat(np.arange(N_YIL), A2.SAAT_YIL), saha["n_turbin"]).to_numpy()
        test = aep[(aep.index >= t0) & (aep.index <= t1)]
        eg = aep[(aep.index >= e0) & (aep.index <= e1)].to_numpy()
        normal = rng.normal(eg.mean(), eg.std(ddof=1), 20000)
        for ad, ens in [("A2 modeli", sim), ("egitim yillari (10 deger)", eg), ("normal (egitim ort, std)", normal)]:
            satirlar.append(dict(kat=f"{e0}-{e1} -> {t0}-{t1}", yontem=ad, **degerlendir(ens, test)))
        pit += [np.mean(sim <= y) for y in test]
        sim_kat[(t0, t1)] = (sim, test)
        yaz(f"  {kod} kat {e0}-{e1} -> {t0}-{t1}: {M['secim']['saatlik']}, aylik {M['secim']['aylik']} "
            f"[{time.time()-t:.0f} sn]")
    tablo = pd.DataFrame(satirlar)
    ozet = tablo.groupby("yontem")[["aralikta", "p90_alti", "crps", "ort_fark"]].mean()
    return tablo, ozet, np.array(pit), sim_kat


# ================================================================ B) gercek uretim testi
def uretim_testi(rng, yaz, sim_2005_2014):
    saha = A2.SAHALAR["kelmarsh"]
    egriden, _ = A2.guc_egrisi(saha)
    f = pd.read_csv(VERI / "processed" / "kelmarsh_scada_saatlik_2016_2024.csv", index_col=0, parse_dates=True)
    v = hiz(saha)
    j = f.join(v.rename("v"), how="inner")
    j["tahmin"] = egriden(j["v"]) * saha["n_turbin"] / 1000 * j["n"] / 36    # MWh, eksik kayda gore
    j["brut"] = (j["enerji"] + j["kayip"]) / 1000
    j["net"] = j["enerji"] / 1000
    y = j.groupby(j.index.year).agg(tahmin=("tahmin", "sum"), brut=("brut", "sum"), net=("net", "sum"),
                                    veri=("n", lambda x: x.sum() / (36 * 8760)))
    y["k"] = y["brut"] / y["tahmin"]
    y["kayip_orani"] = 1 - y["net"] / y["brut"]

    k16 = y.loc[2016, "k"]
    kayip_ort, kayip_s = 0.015, 0.010          # a2_belirsizlik.py varsayimi (kullanilabilirlik)
    s_kal = 0.027
    yaz(f"\nKalibrasyon k (yila gore): {', '.join(f'{i}: {r:.3f}' for i, r in y['k'].items())}")
    yaz(f"  2017-2024: ortalama {y['k'].loc[2017:].mean():.3f}, std {y['k'].loc[2017:].std():.3f} "
        f"(a2_belirsizlik varsayimi: k = {k16:.3f} +- %{100*s_kal:.1f})")
    yaz(f"Kayip orani (yila gore): {', '.join(f'{i}: %{100*r:.1f}' for i, r in y['kayip_orani'].items())}")
    yaz(f"  2017-2024: ortalama %{100*y['kayip_orani'].loc[2017:].mean():.1f}, std "
        f"%{100*y['kayip_orani'].loc[2017:].std():.1f} (varsayim %{100*kayip_ort:.1f} +- %{100*kayip_s:.1f})")

    # tamamen orneklem disi tahmin: 2005-2014 ruzgar modeli + 2016 kalibrasyonu + varsayilan kayip
    n = len(sim_2005_2014)
    net_ens = (sim_2005_2014[rng.integers(0, n, 20000)] * k16 * (1 + rng.normal(0, s_kal, 20000))
               * (1 - np.clip(rng.normal(kayip_ort, kayip_s, 20000), 0, 0.5)))
    sat = []
    for yil in range(2017, 2025):
        ens = net_ens * y.loc[yil, "veri"]                      # o yilin veri kapsamina gore
        gercek = y.loc[yil, "net"]
        # hindcast: o yilin gercek ERA5'i biliniyor olsaydi (hava sansi cikarilmis)
        hind = y.loc[yil, "tahmin"] * k16 * (1 - kayip_ort)
        sat.append(dict(yil=yil, gercek_net=gercek, P50=np.median(ens), P10=np.quantile(ens, 0.9),
                        P90=np.quantile(ens, 0.1), PIT=np.mean(ens <= gercek),
                        hindcast=hind, hindcast_hata_pct=100 * (hind / gercek - 1)))
    t = pd.DataFrame(sat).set_index("yil")
    yaz("\nB) Orneklem disi net uretim tahmini (2005-2014 ruzgari + 2016 kalibrasyonu), MWh:")
    yaz(t.to_string(float_format=lambda x: f"{x:,.2f}" if abs(x) < 10 else f"{x:,.0f}"))
    yaz(f"P10-P90 araliginda: {((t.gercek_net >= t.P90) & (t.gercek_net <= t.P10)).sum()}/8 (beklenen ~6,4) | "
        f"P90 altinda: {(t.gercek_net < t.P90).sum()}/8 (beklenen ~0,8) | "
        f"ort. P50 farki %{100*(t.P50.mean()/t.gercek_net.mean()-1):+.1f}")
    yaz(f"Hindcast (hava biliniyor): ortalama hata %{t.hindcast_hata_pct.mean():+.1f}, "
        f"std %{t.hindcast_hata_pct.std():.1f}  -> zincirin kendi hatasi (hava sansi haric)")
    y.to_csv(CIKTI / "kelmarsh_yillik_kalibrasyon.csv")
    t.to_csv(CIKTI / "kelmarsh_uretim_backtest.csv")
    return y, t


def grafik(a_sonuc, b, pit_hepsi):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 2, figsize=(14, 9))
    renk = {"kelmarsh": "C0", "hill_of_towie": "C1"}
    for kod, (_, _, _, sim_kat) in a_sonuc.items():
        for (t0, t1), (sim, test) in sim_kat.items():
            p10, p50, p90 = np.quantile(sim, [0.9, 0.5, 0.1])
            x = test.index
            ax[0, 0].fill_between([t0 - 0.4, t1 + 0.4], p90 / p50, p10 / p50, color=renk[kod], alpha=0.15)
            ax[0, 0].plot(x, test.values / p50, "o", color=renk[kod],
                          label=A2.SAHALAR[kod]["ad"] if t0 == 2015 else None)
    ax[0, 0].axhline(1, color="k", lw=0.8)
    ax[0, 0].set(title="A) Test yillari (nokta) ve modelin P10-P90 bandi\n(her kat kendi egitim verisiyle)",
                 xlabel="yil", ylabel="yillik uretim / modelin P50'si")
    ax[0, 0].legend(fontsize=8)
    ax[0, 1].hist(pit_hepsi, bins=np.linspace(0, 1, 6), edgecolor="k")
    ax[0, 1].axhline(len(pit_hepsi) / 5, color="r", ls="--", label="ideal (duz)")
    ax[0, 1].set(title=f"A) PIT histogrami ({len(pit_hepsi)} test yili, 2 saha)\nduz = iyi kalibre; "
                       "U = asiri guvenli; tepe = asiri temkinli", xlabel="PIT")
    ax[0, 1].legend()
    y, t = b
    ax[1, 0].errorbar(t.index, t.P50, yerr=[t.P50 - t.P90, t.P10 - t.P50], fmt="s", capsize=4,
                      label="Tahmin P50 ve P10-P90 (orneklem disi)")
    ax[1, 0].plot(t.index, t.gercek_net, "ko", ms=7, label="Gercek net uretim (SCADA)")
    ax[1, 0].plot(t.index, t.hindcast, "x", color="C2", ms=8, label="Hindcast (o yilin ERA5'i ile)")
    ax[1, 0].set(title="B) Kelmarsh gercek uretim backtest", xlabel="yil", ylabel="MWh")
    ax[1, 0].legend(fontsize=8)
    ax2 = ax[1, 1]
    ax2.bar(y.index - 0.2, y["k"], 0.4, label="kalibrasyon k (gercek brut / tahmin)")
    ax2.set(ylim=(0.85, 1.02), title="B) Yillara gore kalibrasyon ve kayip", xlabel="yil", ylabel="k")
    ax3 = ax2.twinx()
    ax3.bar(y.index + 0.2, 100 * y["kayip_orani"], 0.4, color="C3", label="kayip orani (%)")
    ax3.set_ylabel("kayip orani (%)")
    ax2.legend(loc="upper left", fontsize=8)
    ax3.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(CIKTI / "backtest.png", dpi=120)


def main():
    CIKTI.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(2026)
    rapor = []

    def yaz(s=""):
        print(s)
        rapor.append(s)

    yaz("=== A) MODEL TESTI: 2 katli zaman capraz dogrulamasi (ERA5, brut uretim) ===")
    a_sonuc = {k: model_testi(k, rng, yaz) for k in A2.SAHALAR}
    tum = pd.concat([s[0].assign(saha=k) for k, s in a_sonuc.items()])
    tum.to_csv(CIKTI / "model_testi_detay.csv", index=False)
    for k, s in a_sonuc.items():
        yaz(f"\n{A2.SAHALAR[k]['ad']} (20 test yili; beklenen: aralikta 0,80, P90 alti 0,10):")
        yaz(s[1].to_string(float_format=lambda x: f"{x:,.3f}"))
    pit_hepsi = np.concatenate([s[2] for s in a_sonuc.values()])
    ks = stats.kstest(pit_hepsi, "uniform")
    yaz(f"\nPIT (40 test yili) duzgun dagilim testi: KS p = {ks.pvalue:.2f} (p > 0,05: kalibrasyon reddedilmez)")

    yaz("\n=== B) GERCEK URETIM TESTI: Kelmarsh SCADA 2017-2024 ===")
    sim_0514 = a_sonuc["kelmarsh"][3][(2015, 2024)][0]
    b = uretim_testi(rng, yaz, sim_0514)
    grafik(a_sonuc, b, pit_hepsi)
    (CIKTI / "ozet.txt").write_text("\n".join(rapor), encoding="utf-8")
    print(f"\nCiktilar: {CIKTI}/")


if __name__ == "__main__":
    main()
