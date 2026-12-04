"""
A2 kalin kuyruk denemesi: saatlik ARIMA'nin inovasyonlari ("her saatin zar atisi") normal mi olmali?

Bulgu: ARIMA(2,0,1) inovasyonlari kalin kuyruklu (fazla basiklik ~8) ve kumelenmis
(buyuk sicramalar bir arada gelir; |e| ACF 1 saat ~0,3, 1 hafta ~0,1).

Uc secenek (geri kalan her sey a2_aylik_katman.py ile ayni: karekok, sin/cos, aylik katman,
kantil esleme):
  normal          e ~ N(0, sigma2)                         (simdiki model)
  bootstrap       e, gercek artiklardan rastgele cekilir     (kuyruk dogru, kumelenme yok)
  blok bootstrap  gercek artiklar 1 haftalik bloklar halinde (kuyruk + kumelenme korunur)
Aylik anomaliler uc secenekte de ayni rastgele sayilarla uretilir (adil karsilastirma).

Kontrol olcutleri: saatlik hiz degisiminin (rampa) dagilimi ve kumelenmesi, ortalama uretim, P50/P90.

Kullanim (Mac'te, ~/bitirme icinde, .venv acikken; ~1-2 dakika):
  python3 a2_kuyruk.py
Ciktilar: data/processed/a2_kuyruk/
"""

import argparse
import time

import numpy as np
import pandas as pd
from scipy import signal, stats

import a2_arma_deneme as v1
from a2_aylik_katman import SABLON, SABLON_AY, ay_ortalamalari

CIKTI = v1.VERI / "processed" / "a2_kuyruk"
SAAT_YIL = v1.SAAT_YIL
BLOK = 168  # 1 hafta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--yil", type=int, default=1000)
    ap.add_argument("--tohum", type=int, default=2026)
    a = ap.parse_args()
    CIKTI.mkdir(parents=True, exist_ok=True)
    rapor = []

    def yaz(s=""):
        print(s)
        rapor.append(s)

    # --- model (a2_aylik_katman.py ile ayni adimlar)
    v = v1.hiz_serisi(v1.OLCUM_ORANI).dropna()
    egriden = v1.guc_egrisi()
    x = np.sqrt(v.to_numpy())
    X = v1.fourier_tasarim(*v1.zaman_ozellikleri(v.index))
    Xs = v1.fourier_tasarim(*v1.zaman_ozellikleri(SABLON))
    b_m, *_ = np.linalg.lstsq(X, x, rcond=None)
    r = pd.Series(x - X @ b_m, index=v.index)
    A = r.resample("MS").mean()
    ay_no = A.index.month.to_numpy() - 1
    sd_ay = A.groupby(ay_no).std().to_numpy()
    r2 = r.to_numpy() - A.reindex(r.index, method="ffill").to_numpy()
    b_s, *_ = np.linalg.lstsq(X, r2 ** 2, rcond=None)
    taban_s = 0.05 * np.mean(r2 ** 2)
    s = np.sqrt(np.clip(X @ b_s, taban_s, None))
    z = r2 / s
    z_sirali = np.sort(z)
    g = stats.norm.ppf(stats.rankdata(z) / (len(z) + 1))
    m_sab = Xs @ b_m
    s_sab = np.sqrt(np.clip(Xs @ b_s, taban_s, None))

    yaz("=== 1. SAATLIK ARIMA(2,0,1) ve INOVASYONLAR ===")
    t0 = time.time()
    ar, ma, s2, e = v1.arma_uydur(g, 2, 1)
    e = e[10:]
    yaz(f"Kurulum {time.time()-t0:.0f} sn | AR {np.round(ar,4).tolist()} MA {np.round(ma,4).tolist()} "
        f"sigma2 {s2:.4f}")
    yaz(f"Inovasyon: carpiklik {stats.skew(e):+.2f}, fazla basiklik {stats.kurtosis(e):.2f} (normalde 0, 0)")
    ae = v1.acf(np.abs(e), BLOK)
    yaz(f"Kumelenme, |e| ACF: 1 sa {ae[1]:.3f} | 24 sa {ae[24]:.3f} | 1 hafta {ae[BLOK]:.3f}")

    # --- inovasyon ureticileri
    def inovasyon(tur, n, rng):
        if tur == "normal":
            return rng.normal(0, np.sqrt(s2), n)
        if tur == "bootstrap":
            return rng.choice(e, n)
        bas = rng.integers(0, len(e) - BLOK, n // BLOK + 1)
        return e[(bas[:, None] + np.arange(BLOK)).ravel()[:n]]

    def saatlik_z(tur, n, rng):
        isinma = 5000
        gg = signal.lfilter(np.r_[1, ma], np.r_[1, -ar], inovasyon(tur, n + isinma, rng))[isinma:]
        # kantil esleme: simule edilen serinin kendi siralamasi gercek z kantillerine eslenir
        # (inovasyon normal olmasa da z'nin dagilimi birebir korunur)
        sira = np.argsort(np.argsort(gg))
        return np.interp((sira + 0.5) / n, (np.arange(len(z)) + 0.5) / len(z), z_sirali)

    # --- gecmis olcutler
    aep_g = v1.yillik_aep(v.to_numpy(), egriden, v.index.year.to_numpy())
    dv_g = np.diff(v.to_numpy())

    def rampa_olcutleri(vv):
        dv = np.diff(vv)
        return [dv.std(), stats.kurtosis(dv), np.quantile(np.abs(dv), 0.999), v1.acf(np.abs(dv), 24)[1],
                v1.acf(np.abs(dv), 24)[24]]

    rampa_adlari = ["saatlik degisim std (m/s)", "saatlik degisim fazla basiklik", "|degisim| %99,9 kantil (m/s)",
                    "|degisim| ACF 1 sa (kumelenme)", "|degisim| ACF 24 sa"]
    tablo = {"Gecmis (20 yil)": rampa_olcutleri(v.to_numpy()) + [
        0.0, aep_g.std() / aep_g.mean(), aep_g.quantile(0.5), aep_g.quantile(0.1),
        100 * (aep_g.quantile(0.1) / aep_g.quantile(0.5) - 1)]}

    # --- simulasyon: ortak aylik anomaliler
    rng_ay = np.random.default_rng(a.tohum)
    u = rng_ay.standard_normal((a.yil, 12))
    t = 2 * np.pi * (np.arange(12) + 0.5) / 12
    Xa = np.column_stack([np.ones(12), np.cos(t), np.sin(t)])
    yil_sim = np.repeat(np.arange(a.yil), SAAT_YIL)
    dv_sim, aepler = {}, {}

    yaz(f"\n=== 2. SIMULASYON: {a.yil} yil x 3 secenek ===")
    for tur in ("normal", "bootstrap", "blok bootstrap"):
        t0 = time.time()
        rng = np.random.default_rng(a.tohum + 1)
        n_den = 200
        var_saatlik = ay_ortalamalari(np.tile(s_sab, n_den) * saatlik_z(tur, n_den * SAAT_YIL, rng),
                                      n_den).var(axis=0)
        var_net = np.clip(sd_ay ** 2 - var_saatlik, 0, None)
        b_a, *_ = np.linalg.lstsq(Xa, var_net, rcond=None)
        sd_ay_net = np.sqrt(np.clip(Xa @ b_a, 0.1 * var_net.mean(), None))
        zz = saatlik_z(tur, a.yil * SAAT_YIL, rng)
        x_sim = np.tile(m_sab, a.yil) + (u * sd_ay_net)[:, SABLON_AY].ravel() + np.tile(s_sab, a.yil) * zz
        v_sim = np.clip(x_sim, 0, None) ** 2
        aep = v1.yillik_aep(v_sim, egriden, yil_sim)
        aepler[tur] = aep
        p50, p90 = aep.quantile([0.5, 0.1])
        tablo[tur] = rampa_olcutleri(v_sim[: 50 * SAAT_YIL]) + [
            100 * (aep.mean() / aep_g.mean() - 1), aep.std() / aep.mean(), p50, p90, 100 * (p90 / p50 - 1)]
        dv_sim[tur] = np.diff(v_sim[: 50 * SAAT_YIL])
        yaz(f"  {tur:<15}: P50 {p50:,.0f} | P90 {p90:,.0f} MWh ({time.time()-t0:.0f} sn)")

    tablo = pd.DataFrame(tablo, index=rampa_adlari + ["ort. AEP farki (%)", "AEP CV", "P50 (MWh)",
                                                      "P90 (MWh)", "P90/P50 - 1 (%)"])
    yaz("\n=== 3. KARSILASTIRMA ===")
    yaz(tablo.to_string(float_format=lambda f: f"{f:,.3f}"))
    tablo.to_csv(CIKTI / "a2_kuyruk_karsilastirma.csv")
    pd.DataFrame(aepler).to_csv(CIKTI / "a2_kuyruk_simulasyon_yillik.csv", index_label="yil")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.3))
    kutu = np.linspace(-5, 5, 101)
    ax[0].hist(dv_g, kutu, density=True, color="0.7", label="Gecmis")
    for tur, stil in zip(dv_sim, ("--", ":", "-")):
        h, _ = np.histogram(dv_sim[tur], kutu, density=True)
        ax[0].plot((kutu[1:] + kutu[:-1]) / 2, h, stil, lw=1.8, label=tur)
    ax[0].set(yscale="log", title="Saatlik hiz degisimi (log olcek: kuyruklar)", xlabel="m/s")
    ax[0].legend(fontsize=8)
    ax[1].plot(v1.acf(np.abs(dv_g), 72), "k-", lw=2.5, label="Gecmis")
    for tur, stil in zip(dv_sim, ("--", ":", "-")):
        ax[1].plot(v1.acf(np.abs(dv_sim[tur]), 72), stil, lw=1.8, label=tur)
    ax[1].set(title="|saatlik degisim| ACF (kumelenme)", xlabel="gecikme (saat)")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(CIKTI / "a2_kuyruk_kontrol.png", dpi=130)
    (CIKTI / "a2_kuyruk_ozet.txt").write_text("\n".join(rapor), encoding="utf-8")
    print(f"\nCiktilar: {CIKTI}/")


if __name__ == "__main__":
    main()
