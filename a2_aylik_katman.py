"""
A2 v2: saatlik ARIMA modeline AYLIK ANOMALI katmani eklenir (yillar arasi degiskenlik icin).

v1 (a2_arma_deneme.py) bulgusu: saatlik ARIMA'nin hafizasi 2-3 gun; "ruzgarli ay / sakin ay"
farklarini uretemiyor -> yillik uretim CV'si gecmiste %7,5, simulasyonda %5,8 -> P90 iyimser.

Model (iki katmanli / hiyerarsik):
  x_t  = sqrt(v_t)
  x_t  = m(t)  +  a_ay(t)  +  s(t) * z_t
         |        |            |
         |        |            saatlik ARIMA(p,0,q): saatten saate dalgalanma
         |        aylik anomali: o ay ortalamadan ne kadar ruzgarli/sakin (ayin icinde sabit)
         deterministik sin/cos: ortalama bir yilin dongusu
  a_ay = sd(takvim ayi) * u_ay,  u ~ ARIMA(p,0,q) (240 aylik degerden BIC ile secilir)

Kantil esleme: z (standart saatlik kalan) normal degil, hafif sola carpik; normal varsaymak ortalama
uretimi ~%1,3 dusuruyordu. ARIMA, z'nin normal skoru (g) uzerinde kurulur; simulasyonda g, z'nin
gercek kantillerine geri cevrilir (tercume tablosu gibi).

Cift sayma duzeltmesi: saatlik ARIMA da kendi basina biraz aylik oynama uretir. Aylik katmanin
varyansi, gozlenen aylik varyanstan saatlik modelin urettigi kadar dusulerek ayarlanir.

Kullanim (Mac'te, ~/bitirme icinde, .venv acikken):
  python3 a2_aylik_katman.py                # 1000 yil
Ciktilar: data/processed/a2_v2/
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal, stats

import a2_arma_deneme as v1  # veri, guc egrisi, Fourier, ARIMA secimi v1'den aynen kullanilir

CIKTI = v1.VERI / "processed" / "a2_v2"
SAAT_YIL = v1.SAAT_YIL
SABLON = pd.date_range("2001-01-01", periods=SAAT_YIL, freq="h")  # artik olmayan yil
SABLON_AY = SABLON.month.to_numpy() - 1                             # 0..11


def arma_simule(ar, ma, sigma2, n, rng, isinma=2000):
    e = rng.normal(0, np.sqrt(sigma2), n + isinma)
    return signal.lfilter(np.r_[1, ma], np.r_[1, -ar], e)[isinma:]


def ay_ortalamalari(seri: np.ndarray, n_yil: int) -> np.ndarray:
    """Simule edilmis saatlik seriden (n_yil x 8760) aylik ortalamalar -> (n_yil, 12)."""
    s = seri.reshape(n_yil, SAAT_YIL)
    return np.stack([s[:, SABLON_AY == k].mean(axis=1) for k in range(12)], axis=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--yil", type=int, default=1000)
    ap.add_argument("--oran", type=float, default=v1.OLCUM_ORANI)
    ap.add_argument("--secim-saat", type=int, default=5 * SAAT_YIL)
    ap.add_argument("--tohum", type=int, default=2026)
    a = ap.parse_args()
    CIKTI.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.tohum)
    rapor = []

    def yaz(s=""):
        print(s)
        rapor.append(s)

    v = v1.hiz_serisi(a.oran).dropna()
    egriden = v1.guc_egrisi()
    x = np.sqrt(v.to_numpy())
    X = v1.fourier_tasarim(*v1.zaman_ozellikleri(v.index))
    yaz(f"Veri: {len(v)} saat, {v.index[0].date()} - {v.index[-1].date()} | oran {a.oran}")

    # --- 1. deterministik ortalama
    b_m, *_ = np.linalg.lstsq(X, x, rcond=None)
    r = pd.Series(x - X @ b_m, index=v.index)

    # --- 2. aylik anomali katmani
    yaz("\n=== 1. AYLIK ANOMALI KATMANI ===")
    A = r.resample("MS").mean()                       # 240 aylik anomali
    ay_no = A.index.month.to_numpy() - 1
    sd_ay = A.groupby(ay_no).std().to_numpy()         # takvim ayina gore oynaklik
    u = A.to_numpy() / sd_ay[ay_no]
    yaz(f"Aylik anomali std (karekok-hiz): {A.std():.3f}; takvim ayina gore {np.round(sd_ay,3).tolist()}")
    yaz(f"Aylik anomalinin ACF'si: 1 ay {pd.Series(u).autocorr(1):+.3f}, 2 ay {pd.Series(u).autocorr(2):+.3f}, "
        f"12 ay {pd.Series(u).autocorr(12):+.3f}")
    tablo_ay = v1.arma_sec(u, range(0, 3), range(0, 2), len(u))
    pa, qa = int(tablo_ay.loc[0, "p"]), int(tablo_ay.loc[0, "q"])
    yaz(tablo_ay.round(1).to_string(index=False))
    yaz(f"Aylik katman icin BIC'e gore secilen: ARIMA({pa},0,{qa})"
        + ("  -> aylar birbirinden bagimsiz (beyaz gurultu)" if pa == qa == 0 else ""))
    ar_a, ma_a, s2_a, _ = v1.arma_uydur(u, pa, qa)
    tablo_ay.to_csv(CIKTI / "a2v2_aylik_arima_secim.csv", index=False)

    # --- 3. saatlik katman (aylik anomali cikarildiktan sonra)
    yaz("\n=== 2. SAATLIK KATMAN ===")
    r2 = r.to_numpy() - A.reindex(r.index, method="ffill").to_numpy()
    b_s, *_ = np.linalg.lstsq(X, r2 ** 2, rcond=None)
    s = np.sqrt(np.clip(X @ b_s, 0.05 * np.mean(r2 ** 2), None))
    z = r2 / s
    # kantil esleme (normal skor donusumu): z hafif sola carpik (karekok fazla duzeltiyor).
    # ARIMA normal skor g uzerinde kurulur; simulasyonda g, z'nin gercek kantillerine geri cevrilir.
    z_sirali = np.sort(z)
    p_izgara = (np.arange(len(z)) + 0.5) / len(z)
    g = stats.norm.ppf(stats.rankdata(z) / (len(z) + 1))

    def normalden_z(gg):
        return np.interp(stats.norm.cdf(gg), p_izgara, z_sirali)
    yaz(f"z carpiklik {stats.skew(z):+.3f}, fazla basiklik {stats.kurtosis(z):+.3f} -> "
        f"kantil esleme ile normal skor g kullaniliyor")
    t0 = time.time()
    tablo = v1.arma_sec(g, range(1, 5), range(0, 3), a.secim_saat)
    p, q = int(tablo.loc[0, "p"]), int(tablo.loc[0, "q"])
    yaz(tablo.round(1).to_string(index=False))
    yaz(f"Saatlik katman icin secilen: ARIMA({p},0,{q})  [{time.time()-t0:.0f} sn]")
    ar, ma, s2, e = v1.arma_uydur(g, p, q)
    yaz(f"AR {np.round(ar,4).tolist()} | MA {np.round(ma,4).tolist()} | sigma2 {s2:.4f}")
    tablo.to_csv(CIKTI / "a2v2_saatlik_arima_secim.csv", index=False)

    # --- 4. cift sayma duzeltmesi
    yaz("\n=== 3. CIFT SAYMA DUZELTMESI ===")
    m_sab = v1.fourier_tasarim(*v1.zaman_ozellikleri(SABLON)) @ b_m
    s_sab = np.sqrt(np.clip(v1.fourier_tasarim(*v1.zaman_ozellikleri(SABLON)) @ b_s,
                            0.05 * np.mean(r2 ** 2), None))
    n_den = 200
    z_den = normalden_z(arma_simule(ar, ma, s2, n_den * SAAT_YIL, rng))
    var_saatlik = ay_ortalamalari(np.tile(s_sab, n_den) * z_den, n_den).var(axis=0)
    # her takvim ayi icin yalnizca 20 deger var -> net varyansi tek yillik sin/cos ile yumusat
    var_net = np.clip(sd_ay ** 2 - var_saatlik, 0, None)
    t = 2 * np.pi * (np.arange(12) + 0.5) / 12
    Xa = np.column_stack([np.ones(12), np.cos(t), np.sin(t)])
    b_a, *_ = np.linalg.lstsq(Xa, var_net, rcond=None)
    sd_ay_net = np.sqrt(np.clip(Xa @ b_a, 0.1 * var_net.mean(), None))
    yaz(f"Saatlik modelin kendi urettigi aylik std: {np.round(np.sqrt(var_saatlik),3).tolist()}")
    yaz(f"Aylik katman std (duzeltilmis): {np.round(sd_ay_net,3).tolist()}")

    # --- 5. simulasyon
    yaz(f"\n=== 4. SIMULASYON: {a.yil} yil ===")
    t0 = time.time()
    u_sim = arma_simule(ar_a, ma_a, s2_a, 12 * a.yil, rng, isinma=120)
    u_sim = u_sim / u_sim.std()                          # birim varyans (u zaten standart)
    a_sim = (u_sim.reshape(a.yil, 12) * sd_ay_net)        # (yil, ay)
    a_saat = a_sim[:, SABLON_AY].ravel()
    g_sim = arma_simule(ar, ma, s2, a.yil * SAAT_YIL, rng)
    taban = np.tile(m_sab, a.yil) + a_saat
    s_uzun = np.tile(s_sab, a.yil)
    v_sim = np.clip(taban + s_uzun * normalden_z(g_sim), 0, None) ** 2      # kantil esleme
    v_sim_normal = np.clip(taban + s_uzun * g_sim, 0, None) ** 2            # karsilastirma: normal varsayim
    yil_sim = np.repeat(np.arange(a.yil), SAAT_YIL)
    aep_sim = v1.yillik_aep(v_sim, egriden, yil_sim)
    aep_normal = v1.yillik_aep(v_sim_normal, egriden, yil_sim)
    hiz_yil_sim = pd.Series(v_sim).groupby(yil_sim).mean()
    yaz(f"Sure {time.time()-t0:.0f} sn")

    # --- 6. gecmis vs v1 vs v2
    aep_g = v1.yillik_aep(v.to_numpy(), egriden, v.index.year.to_numpy())
    hiz_yil_g = v.groupby(v.index.year).mean()
    ay_g = v.resample("MS").mean()
    ay_s = pd.Series(ay_ortalamalari(v_sim, a.yil).ravel())
    v1_yol = v1.CIKTI / "a2_simulasyon_yillik.csv"
    v1_aep = pd.read_csv(v1_yol)["aep_MWh"] if v1_yol.exists() else None

    def satir(aep, hiz_yil, ay_hiz):
        return [hiz_yil.mean(), ay_hiz.std() / ay_hiz.mean(),
                hiz_yil.std() / hiz_yil.mean(), aep.mean(), 100 * (aep.mean() / aep_g.mean() - 1),
                aep.std() / aep.mean(),
                aep.quantile(0.5), aep.quantile(0.1), 100 * (aep.quantile(0.1) / aep.quantile(0.5) - 1)]

    idx = ["ort. hiz (m/s)", "aylik ort. hiz CV", "yillik ort. hiz CV", "ort. AEP (MWh)",
           "ort. AEP farki (%)", "AEP CV",
           "P50 (MWh)", "P90 (MWh)", "P90/P50 - 1 (%)"]
    kars = pd.DataFrame({"Gecmis (20 yil)": satir(aep_g, hiz_yil_g, ay_g),
                         "v2 normal varsayim": satir(aep_normal, pd.Series(v_sim_normal).groupby(yil_sim).mean(),
                                                     pd.Series(ay_ortalamalari(v_sim_normal, a.yil).ravel())),
                         "v2 kantil esleme": satir(aep_sim, hiz_yil_sim, ay_s)}, index=idx)
    if v1_aep is not None:
        kars.insert(1, "v1 (sadece saatlik)",
                    [np.nan, np.nan, np.nan, v1_aep.mean(), 100 * (v1_aep.mean() / aep_g.mean() - 1),
                     v1_aep.std() / v1_aep.mean(),
                     v1_aep.quantile(0.5), v1_aep.quantile(0.1),
                     100 * (v1_aep.quantile(0.1) / v1_aep.quantile(0.5) - 1)])
    yaz(kars.round(3).to_string())
    kars.to_csv(CIKTI / "a2v2_karsilastirma.csv")

    p50, p90, p99 = aep_sim.quantile([0.5, 0.1, 0.01])
    yaz(f"\nv2: P50 {p50:,.0f} MWh | P90 {p90:,.0f} MWh ({100*(p90/p50-1):+.1f}%) | P99 {p99:,.0f} MWh")
    for y in (aep_g.idxmin(), aep_g.idxmax()):
        yaz(f"{y}: {aep_g[y]:,.0f} MWh -> simulasyonda bu kadar dusuk/yuksek yil orani "
            f"%{100*min((aep_sim<=aep_g[y]).mean(), (aep_sim>=aep_g[y]).mean()):.1f}")
    yaz(f"Gecmis yillardan {(aep_g < p90).sum()}/20 tanesi P90'in altinda (beklenen ~2)")
    ks = stats.ks_2samp(aep_g.values, aep_sim.values)
    yaz(f"Gecmis 20 yil vs simulasyon yillik AEP, KS testi p = {ks.pvalue:.2f} "
        f"(p > 0,05: dagilimlar uyumlu kabul edilir)")
    yaz("Not: brut uretim; ERA5 tek oranla duzeltildi.")

    pd.DataFrame({"aep_MWh": aep_sim.values, "ort_hiz": hiz_yil_sim.values}).to_csv(
        CIKTI / "a2v2_simulasyon_yillik.csv", index_label="yil")

    # --- grafik
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
    ax[0].bar(range(1, 13), sd_ay, color="0.75", label="Gozlenen aylik anomali std")
    ax[0].plot(range(1, 13), sd_ay_net, "o-", label="Aylik katman (cift sayma duzeltilmis, yumusatilmis)")
    ax[0].plot(range(1, 13), np.sqrt(var_saatlik), "s--", label="Saatlik modelin urettigi")
    ax[0].set(title="Aylik oynaklik (karekok-hiz)", xlabel="ay")
    ax[0].legend(fontsize=8)
    kutu = np.linspace(min(aep_sim.min(), aep_g.min()) / 1000 - 0.5, aep_sim.max() / 1000 + 0.5, 40)
    if v1_aep is not None:
        ax[1].hist(v1_aep / 1000, kutu, histtype="step", lw=2, color="C1", density=True, label="v1 (sadece saatlik)")
    ax[1].hist(aep_sim / 1000, kutu, alpha=0.6, color="C0", density=True, label="v2 (+ aylik katman)")
    for y in aep_g.values:
        ax[1].axvline(y / 1000, color="k", lw=0.8, alpha=0.6)
    ax[1].axvline(p90 / 1000, color="r", lw=2, label=f"v2 P90 {p90/1000:.1f} GWh")
    ax[1].set(title="Yillik uretim (siyah: gecmis 20 yil)", xlabel="GWh/yil", ylabel="yogunluk")
    ax[1].legend(fontsize=8)
    srt = np.sort(aep_g.values)
    ax[2].plot(np.sort(aep_sim.values) / 1000, np.linspace(0, 1, len(aep_sim)), label="v2 simulasyon")
    if v1_aep is not None:
        ax[2].plot(np.sort(v1_aep.values) / 1000, np.linspace(0, 1, len(v1_aep)), "--", label="v1")
    ax[2].plot(srt / 1000, (np.arange(1, 21) - 0.5) / 20, "ko", ms=4, label="Gecmis 20 yil")
    ax[2].axhline(0.1, color="r", lw=0.8)
    ax[2].set(title="Birikimli dagilim (kirmizi cizgi: P90)", xlabel="GWh/yil")
    ax[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(CIKTI / "a2v2_kontrol.png", dpi=130)
    (CIKTI / "a2v2_ozet.txt").write_text("\n".join(rapor), encoding="utf-8")
    print(f"\nCiktilar: {CIKTI}/")


if __name__ == "__main__":
    main()
