"""
A1: analitik yontem (sektorun klasik yaklasimi) ve A2 ile karsilastirma.

Yontem:
  1. Gobek yuksekligindeki saatlik hiza Weibull dagilimi uydurulur. Iki secenek:
     yillik (tek Weibull) ve aylik (12 Weibull; mevsimsellik icin).
  2. Brut AEP = sum_ay saat_ay * integral P(v) f_ay(v) dv  (sayisal integral; ayni guc egrisi).
  3. Hava sansi: sigma_IAV = (yillik ortalama hiz CV'si) x (enerjinin hiza duyarliligi);
     duyarlilik Weibull olcek parametresi c %1 artirilarak hesaplanir.
  4. Diger kaynaklar A2 ile AYNI tanimlardan (a2_belirsizlik.kaynaklari_kur); analitik birlestirme:
       P90_N = P50 * (1 - 1,2816 * sqrt((sigma_IAV^2 + sum sigma_yillik^2) / N + sum sigma_sistematik^2))
Karsilastirma:
  - Tum donem (2005-2024): A1 ve A2'nin net P50 / P90 (1, 10, 20 yil)
  - Backtest A (a2_backtest.py ile ayni 2 kat): A1'in tahmin dagilimi N(AEP_Weibull, sigma_IAV)

ARIMA gerektirmez (yalnizca numpy/scipy). Once a2_model, a2_backtest, a2_belirsizlik calismis olmali.
Kullanim:  python3 a1_model.py
Ciktilar: data/processed/a1/
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import a2_model as A2
import a2_belirsizlik as B
from a2_backtest import KATLAR, hiz

VERI = Path("data")
CIKTI = VERI / "processed" / "a1"
Z90 = 1.2816
V_IZGARA = np.linspace(0, 40, 4001)          # integral icin hiz izgarasi (0,01 m/s)
AY_SAAT = pd.Series(pd.date_range("2001-01-01", periods=8760, freq="h").month).value_counts().sort_index()


def weibull_uydur(v):
    k, _, c = stats.weibull_min.fit(v[v > 0.1], floc=0)
    return k, c


def aep_weibull(v_seri, egriden, n_turbin, aylik=True, olcek=1.0):
    """Weibull integrali ile brut AEP (MWh/yil). olcek: c'yi carpar (duyarlilik icin)."""
    p = egriden(V_IZGARA) * n_turbin / 1000                    # MW
    if not aylik:
        k, c = weibull_uydur(v_seri.to_numpy())
        return np.trapezoid(p * stats.weibull_min.pdf(V_IZGARA, k, scale=c * olcek), V_IZGARA) * 8760, [(k, c)]
    toplam, par = 0.0, []
    for ay in range(1, 13):
        k, c = weibull_uydur(v_seri[v_seri.index.month == ay].to_numpy())
        par.append((k, c))
        toplam += np.trapezoid(p * stats.weibull_min.pdf(V_IZGARA, k, scale=c * olcek), V_IZGARA) * AY_SAAT[ay]
    return toplam, par


def a1_kur(v, egriden, n_turbin):
    """A1: brut P50 ve hava sansi sigma'si (enerji, oransal)."""
    aep, par = aep_weibull(v, egriden, n_turbin, aylik=True)
    aep_yillik, _ = aep_weibull(v, egriden, n_turbin, aylik=False)
    duyarlilik = np.log(aep_weibull(v, egriden, n_turbin, aylik=True, olcek=1.01)[0] / aep) / np.log(1.01)
    yil_hiz = v.groupby(v.index.year).mean()
    cv_v = yil_hiz.std() / yil_hiz.mean()
    return dict(aep=aep, aep_yillik_weibull=aep_yillik, duyarlilik=duyarlilik, cv_v=cv_v,
                s_iav=cv_v * duyarlilik, par=par)


def crps_normal(m, s, y):
    z = (y - m) / s
    return s * (z * (2 * stats.norm.cdf(z) - 1) + 2 * stats.norm.pdf(z) - 1 / np.sqrt(np.pi))


def main():
    CIKTI.mkdir(parents=True, exist_ok=True)
    rapor = []

    def yaz(s=""):
        print(s)
        rapor.append(s)

    scada = B.scada_istatistikleri()
    a2_bt = pd.read_csv(VERI / "processed" / "a2_backtest" / "model_testi_detay.csv")
    ozet, bt_satir, cizim = [], [], {}
    for kod, saha in A2.SAHALAR.items():
        egriden, _ = A2.guc_egrisi(saha)
        v = hiz(saha)
        aep_g = A2.yillik_aep(v.to_numpy(), egriden, v.index.year.to_numpy(), saha["n_turbin"])
        yaz(f"\n{'=' * 70}\n{saha['ad']}\n{'=' * 70}")

        # --- 1. tum donem
        A = a1_kur(v, egriden, saha["n_turbin"])
        dogrudan = egriden(v.to_numpy()).mean() * saha["n_turbin"] / 1000 * 8760
        yaz(f"Weibull (aylik, k / c): " + ", ".join(f"{k:.2f}/{c:.2f}" for k, c in A["par"]))
        yaz(f"Brut AEP: aylik Weibull {A['aep']:,.0f} | tek Weibull {A['aep_yillik_weibull']:,.0f} | "
            f"dogrudan zaman serisi {dogrudan:,.0f} MWh/yil -> Weibull hatasi aylik %"
            f"{100*(A['aep']/dogrudan-1):+.2f}, tek %{100*(A['aep_yillik_weibull']/dogrudan-1):+.2f}")
        yaz(f"Hava sansi: yillik hiz CV %{100*A['cv_v']:.2f} x duyarlilik {A['duyarlilik']:.2f} = "
            f"sigma_IAV %{100*A['s_iav']:.1f}  (gecmis yillik AEP CV'si %{100*aep_g.std()/aep_g.mean():.1f})")

        g = B.enerji_carpani_fonk(v.to_numpy(), egriden)
        kaynak = B.kaynaklari_kur(kod, scada, g, A["s_iav"])
        s_sis = {k_: B.sigmalar(*x)[0] for k_, x in kaynak.items()}
        s_yil = {k_: B.sigmalar(*x)[1] for k_, x in kaynak.items()}
        p50 = A["aep"] * B.net_carpan(kaynak)
        a2 = pd.read_csv(B.CIKTI / kod / "p50_p90_ufuk.csv", index_col=0)
        for n in (1, 10, 20):
            s = np.sqrt((A["s_iav"] ** 2 + sum(x ** 2 for x in s_yil.values())) / n
                        + sum(x ** 2 for x in s_sis.values()))
            ozet.append({"saha": saha["ad"], "ufuk": n, "A1 P50": p50, "A1 P90": p50 * (1 - Z90 * s),
                         "A1 P90/P50-1 %": -100 * Z90 * s, "A2 P50": a2.loc[n, "P50 (MWh/yil)"],
                         "A2 P90": a2.loc[n, "P90 toplam"], "A2 P90/P50-1 %": a2.loc[n, "P90/P50-1 toplam %"]})
        cizim[kod] = dict(v=v, A=A, saha=saha)

        # --- 2. backtest (ayni katlar)
        for (e0, e1), (t0, t1) in KATLAR:
            egitim = v[(v.index.year >= e0) & (v.index.year <= e1)]
            Ak = a1_kur(egitim, egriden, saha["n_turbin"])
            m, s = Ak["aep"], Ak["s_iav"] * Ak["aep"]
            test = aep_g[(aep_g.index >= t0) & (aep_g.index <= t1)]
            p90, p10 = m - Z90 * s, m + Z90 * s
            bt_satir.append(dict(saha=saha["ad"], kat=f"{e0}-{e1} -> {t0}-{t1}",
                                 aralikta=np.mean((test >= p90) & (test <= p10)), p90_alti=np.mean(test < p90),
                                 crps=np.mean(crps_normal(m, s, test.values)), ort_fark=100 * (m / test.mean() - 1)))

    oz = pd.DataFrame(ozet)
    yaz("\n=== TUM DONEM: A1 ve A2 net uretim (MWh/yil) ===")
    yaz(oz.to_string(index=False, float_format=lambda x: f"{x:,.1f}"))
    oz.to_csv(CIKTI / "a1_a2_p50_p90.csv", index=False)

    bt = pd.DataFrame(bt_satir).groupby("saha")[["aralikta", "p90_alti", "crps", "ort_fark"]].mean()
    yaz("\n=== BACKTEST A (20 test yili / saha; beklenen: aralikta 0,80, P90 alti 0,10; CRPS dusuk = iyi) ===")
    tablo = []
    for kod, saha in A2.SAHALAR.items():
        a2s = a2_bt[(a2_bt["saha"] == kod)].groupby("yontem")[["aralikta", "p90_alti", "crps", "ort_fark"]].mean()
        for yontem, r in a2s.iterrows():
            tablo.append(dict(saha=saha["ad"], yontem=yontem, **r.to_dict()))
        tablo.append(dict(saha=saha["ad"], yontem="A1 (aylik Weibull + sigma_IAV)", **bt.loc[saha["ad"]].to_dict()))
    tablo = pd.DataFrame(tablo).set_index(["saha", "yontem"])
    yaz(tablo.to_string(float_format=lambda x: f"{x:,.3f}"))
    tablo.to_csv(CIKTI / "backtest_karsilastirma.csv")

    # --- grafik
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 2, figsize=(14, 9))
    for i, (kod, d) in enumerate(cizim.items()):
        vv = d["v"]
        ocak, temmuz = vv[vv.index.month == 1], vv[vv.index.month == 7]
        kutu = np.linspace(0, 25, 76)
        for veri, ay, renk in ((ocak, 1, "C0"), (temmuz, 7, "C1")):
            ax[0, i].hist(veri, kutu, density=True, alpha=0.35, color=renk)
            k, c = d["A"]["par"][ay - 1]
            ax[0, i].plot(V_IZGARA, stats.weibull_min.pdf(V_IZGARA, k, scale=c), color=renk, lw=2,
                          label=f"{'Ocak' if ay == 1 else 'Temmuz'}: Weibull k {k:.2f}, c {c:.2f}")
        ax[0, i].set(xlim=(0, 25), title=f"{d['saha']['ad']}\nsaatlik hiz ve aylik Weibull", xlabel="m/s")
        ax[0, i].legend(fontsize=8)
        o = oz[oz["saha"] == d["saha"]["ad"]]
        ax[1, i].plot(o["ufuk"], o["A1 P90/P50-1 %"], "o-", label="A1 (analitik)")
        ax[1, i].plot(o["ufuk"], o["A2 P90/P50-1 %"], "s--", label="A2 (stokastik + MC)")
        ax[1, i].set(title="P90, P50'nin yuzde kac altinda?", xlabel="ufuk (yil)", ylabel="%")
        ax[1, i].grid(alpha=0.3)
        ax[1, i].legend()
    fig.tight_layout()
    fig.savefig(CIKTI / "a1_a2.png", dpi=120)
    (CIKTI / "ozet.txt").write_text("\n".join(rapor), encoding="utf-8")
    print(f"\nCiktilar: {CIKTI}/")


if __name__ == "__main__":
    main()
