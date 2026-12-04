"""
A2 ilk deneme: Kelmarsh ruzgar hizi icin stokastik model (deterministik mevsimsellik + ARMA)
ve Monte Carlo ile yillik uretim (AEP) dagilimi, P50/P90.

Danismanin 25 Kasim'daki 4 adimi:
  1. Gecmis veriye bak, hangi modele uydugunu tespit et
  2. Katsayilari gecmis veriden tahmin et
  3. Model gecmisi acikliyor mu kontrol et
  4. Aciklıyorsa gelecege uzantisini simule et

Model (saatlik):
  x_t   = sqrt(v_t)                         # donusum: hiz negatif olamaz ve sagdan carpik
  x_t   = m(t) + s(t) * z_t                 # m: deterministik ortalama, s: mevsimsel oynaklik
  m, s  = yillik + gunluk sin/cos (Fourier) terimleri ve aralarindaki etkilesim
  z_t   ~ ARMA(p, q)                        # kalan rastgele kisim, p ve q BIC ile secilir

Kullanim (Mac'te, ~/bitirme icinde, .venv acikken):
  python3 a2_arma_deneme.py                  # varsayilan: 1000 yil simulasyon
  python3 a2_arma_deneme.py --yil 200        # hizli deneme
Ciktilar: data/processed/a2/ (CSV'ler, ozet.txt, grafikler)
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal, stats

VERI = Path("data")
ERA5 = VERI / "processed" / "era5_kelmarsh_2005_2024.csv"
EGRI = VERI / "processed" / "kelmarsh_ampirik_guc_egrisi.csv"
CIKTI = VERI / "processed" / "a2"

GOBEK_M = 75.2      # 6 turbinin ortalama gobek yuksekligi (m)
OLCUM_ORANI = 0.91  # nasel olcumu / ERA5 (23 Kasim, Kelmarsh 2016); ERA5 ~%10 yuksek
NOMINAL_KW = 2050   # Senvion MM92
N_TURBIN = 6
KESME_HIZI = 24.0   # MM92 kesme (cut-out) hizi, m/s
SAAT_YIL = 8760


# ---------------------------------------------------------------- veri
def hiz_serisi(oran: float) -> pd.Series:
    """ERA5 100 m hizini gobek yuksekligine tasir ve olcume gore duzeltir."""
    df = pd.read_csv(ERA5, index_col=0, parse_dates=True)
    alfa = df["alpha"].clip(-0.2, 0.8).fillna(df["alpha"].median())
    v = df["ws100"] * (GOBEK_M / 100) ** alfa * oran
    v.name = "hiz"
    return v.clip(lower=0)


def guc_egrisi():
    """Ampirik egriyi (14,75 m/s'ye kadar) nominal guce ve kesme hizina kadar uzatir."""
    e = pd.read_csv(EGRI)
    hiz = e["kutu"].to_numpy()
    guc = e["mean"].clip(lower=0).to_numpy()
    hiz = np.r_[0.0, hiz, hiz[-1] + 0.25, KESME_HIZI, KESME_HIZI + 1e-6]
    guc = np.r_[0.0, guc, NOMINAL_KW, NOMINAL_KW, 0.0]
    guc = np.minimum(guc, NOMINAL_KW)

    def egriden(v):
        return np.interp(v, hiz, guc, left=0, right=0)  # kW, tek turbin
    return egriden


def yillik_aep(v: np.ndarray, egriden, yil_no: np.ndarray) -> pd.Series:
    """Saatlik hizdan santral yillik uretimi (MWh). Artik yil etkisini onlemek icin
    ortalama guc x 8760 saat kullanilir."""
    p = egriden(v) * N_TURBIN / 1000  # MW
    return pd.Series(p).groupby(yil_no).mean() * SAAT_YIL


# ---------------------------------------------------------------- 1. deterministik kisim
def fourier_tasarim(gun_yil: np.ndarray, saat: np.ndarray) -> np.ndarray:
    """Sabit + yillik (2 harmonik) + gunluk (2 harmonik) + yillik x gunluk etkilesim.
    gun_yil: yilin kesirli gunu (0-365.25), saat: gunun saati (0-23, UTC)."""
    a = 2 * np.pi * gun_yil / 365.25
    d = 2 * np.pi * saat / 24
    kolon = [np.ones_like(a)]
    for k in (1, 2):
        kolon += [np.cos(k * a), np.sin(k * a)]
    for k in (1, 2):
        kolon += [np.cos(k * d), np.sin(k * d)]
    # gunluk dongunun genligi mevsime gore degisir (yazin daha belirgin)
    for fa in (np.cos(a), np.sin(a)):
        for fd in (np.cos(d), np.sin(d)):
            kolon.append(fa * fd)
    return np.column_stack(kolon)


def zaman_ozellikleri(idx: pd.DatetimeIndex):
    gun = (idx.dayofyear - 1 + idx.hour / 24).to_numpy(dtype=float)
    return gun, idx.hour.to_numpy(dtype=float)


def deterministik_uydur(x: np.ndarray, X: np.ndarray):
    """m(t) ve s(t)'yi en kucuk kareler ile tahmin eder, standart kalani (z) dondurur."""
    b_m, *_ = np.linalg.lstsq(X, x, rcond=None)
    m = X @ b_m
    r = x - m
    b_s, *_ = np.linalg.lstsq(X, r ** 2, rcond=None)
    s2 = np.clip(X @ b_s, 0.05 * np.mean(r ** 2), None)
    s = np.sqrt(s2)
    z = r / s
    r2 = 1 - np.var(r) / np.var(x)
    return b_m, b_s, z, r2


# ---------------------------------------------------------------- 2. ARMA secimi ve tahmini
def arma_sec(z: np.ndarray, p_list, q_list, son_saat: int) -> pd.DataFrame:
    """Son 'son_saat' gozlem uzerinde ARMA(p,q) izgarasi; AIC/BIC tablosu."""
    from statsmodels.tsa.arima.model import ARIMA
    zz = z[-son_saat:]
    satirlar = []
    for p in p_list:
        for q in q_list:
            t0 = time.time()
            try:
                f = ARIMA(zz, order=(p, 0, q), trend="n").fit()
                satirlar.append(dict(p=p, q=q, aic=f.aic, bic=f.bic, sure_sn=time.time() - t0))
                print(f"    ARMA({p},{q}): AIC {f.aic:12.1f}  BIC {f.bic:12.1f}  ({time.time()-t0:4.1f} sn)")
            except Exception as hata:  # yakinsamama vb.
                print(f"    ARMA({p},{q}): uyarlanamadi ({hata})")
    return pd.DataFrame(satirlar).sort_values("bic").reset_index(drop=True)


def duraganlik_testleri(z: np.ndarray, son_saat: int) -> dict:
    """ARIMA'daki d (fark alma sayisi) icin: ADF ve KPSS testleri.
    ADF  H0: birim kok var (duragan degil, fark al). p < 0,05 -> duragan.
    KPSS H0: seri duragan.                        p > 0,05 -> duragan.
    Ikisi de 'duragan' derse d = 0, yani ARIMA(p,0,q) = ARMA(p,q)."""
    import warnings
    from statsmodels.tsa.stattools import adfuller, kpss
    zz = z[-son_saat:]
    adf_ist, adf_p, *_ = adfuller(zz, maxlag=48, autolag=None)
    with warnings.catch_warnings():  # KPSS p-degeri tablo disinda kalinca uyari verir
        warnings.simplefilter("ignore")
        kpss_ist, kpss_p, *_ = kpss(zz, regression="c", nlags=48)
    return dict(adf_ist=adf_ist, adf_p=adf_p, kpss_ist=kpss_ist, kpss_p=kpss_p)


def arma_uydur(z: np.ndarray, p: int, q: int):
    """Secilen ARMA'yi tum seriye uydurur. Dondurur: ar, ma katsayilari, sigma2, artiklar."""
    from statsmodels.tsa.arima.model import ARIMA
    f = ARIMA(z, order=(p, 0, q), trend="n").fit()
    ar = np.asarray(f.arparams) if p else np.array([])
    ma = np.asarray(f.maparams) if q else np.array([])
    print(f.summary().tables[1])
    return ar, ma, float(f.params[-1]), np.asarray(f.resid)


def ljung_box(e: np.ndarray, lags=(24, 168)) -> pd.DataFrame:
    from statsmodels.stats.diagnostic import acorr_ljungbox
    return acorr_ljungbox(e, lags=list(lags))


def acf(x: np.ndarray, nlag: int) -> np.ndarray:
    x = x - x.mean()
    n = len(x)
    f = np.fft.rfft(x, 2 * n)
    a = np.fft.irfft(f * np.conj(f))[: nlag + 1]
    return a / a[0]


# ---------------------------------------------------------------- 4. simulasyon
def simule_et(ar, ma, sigma2, b_m, b_s, n_yil, rng) -> np.ndarray:
    """n_yil x 8760 saatlik hiz patikasi (tek uzun ARMA serisi, yillara bolunmus)."""
    sablon = pd.date_range("2001-01-01", periods=SAAT_YIL, freq="h")  # artik olmayan yil
    X = fourier_tasarim(*zaman_ozellikleri(sablon))
    m = X @ b_m
    s = np.sqrt(np.clip(X @ b_s, 0.05 * np.mean(X @ b_s), None))
    isinma = 2000
    e = rng.normal(0, np.sqrt(sigma2), n_yil * SAAT_YIL + isinma)
    z = signal.lfilter(np.r_[1, ma], np.r_[1, -ar], e)[isinma:]
    x = np.tile(m, n_yil) + np.tile(s, n_yil) * z
    return np.clip(x, 0, None) ** 2


# ---------------------------------------------------------------- grafikler
def grafikler(z, v_gecmis, v_sim, aep_gecmis, aep_sim, p50, p90):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

    fig, ax = plt.subplots(2, 1, figsize=(9, 6))
    plot_acf(z, lags=72, ax=ax[0], markersize=3, title="ACF: mevsimsellikten arindirilmis seri (z)")
    plot_pacf(z, lags=72, ax=ax[1], markersize=3, method="ywm", title="PACF: z")
    fig.tight_layout()
    fig.savefig(CIKTI / "a2_acf_pacf.png", dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(2, 2, figsize=(12, 8))
    kutu = np.linspace(0, 25, 101)
    ax[0, 0].hist(v_gecmis, kutu, density=True, alpha=0.6, label="Gecmis (ERA5, 2005-2024)")
    ax[0, 0].hist(v_sim[: 50 * SAAT_YIL], kutu, density=True, histtype="step", lw=2, label="Simulasyon")
    ax[0, 0].set(title="Saatlik hiz dagilimi (gobek)", xlabel="m/s")
    ax[0, 0].legend()

    g = acf(v_gecmis, 72)
    sm = acf(v_sim[: 50 * SAAT_YIL], 72)
    ax[0, 1].plot(g, label="Gecmis")
    ax[0, 1].plot(sm, "--", label="Simulasyon")
    ax[0, 1].set(title="Hizin otokorelasyonu", xlabel="gecikme (saat)")
    ax[0, 1].legend()

    ay_g = pd.Series(v_gecmis.values, index=v_gecmis.index).groupby(v_gecmis.index.month).mean()
    sablon = pd.date_range("2001-01-01", periods=SAAT_YIL, freq="h")
    ay_s = pd.Series(v_sim[: 50 * SAAT_YIL]).groupby(np.tile(sablon.month, 50)).mean()
    ax[1, 0].plot(ay_g.index, ay_g.values, "o-", label="Gecmis")
    ax[1, 0].plot(ay_s.index, ay_s.values, "s--", label="Simulasyon")
    ax[1, 0].set(title="Aylik ortalama hiz", xlabel="ay", ylabel="m/s")
    ax[1, 0].legend()

    ax[1, 1].hist(aep_sim / 1000, 40, alpha=0.6, label=f"Simulasyon ({len(aep_sim)} yil)")
    for a in aep_gecmis:
        ax[1, 1].axvline(a / 1000, color="k", lw=0.8, alpha=0.6)
    ax[1, 1].axvline(p50 / 1000, color="g", lw=2, label=f"P50 {p50/1000:.1f} GWh")
    ax[1, 1].axvline(p90 / 1000, color="r", lw=2, label=f"P90 {p90/1000:.1f} GWh")
    ax[1, 1].set(title="Yillik uretim (siyah cizgiler: gecmis 20 yil)", xlabel="GWh/yil")
    ax[1, 1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(CIKTI / "a2_kontrol.png", dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------- ana akis
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--yil", type=int, default=1000, help="simule edilecek yil sayisi")
    ap.add_argument("--oran", type=float, default=OLCUM_ORANI, help="ERA5 duzeltme orani (1 = duzeltmesiz)")
    ap.add_argument("--secim-saat", type=int, default=5 * SAAT_YIL, help="ARMA secimi icin son kac saat")
    ap.add_argument("--p-max", type=int, default=4)
    ap.add_argument("--q-max", type=int, default=2)
    ap.add_argument("--tohum", type=int, default=2026)
    a = ap.parse_args()
    CIKTI.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.tohum)
    rapor = []

    def yaz(s=""):
        print(s)
        rapor.append(s)

    v = hiz_serisi(a.oran).dropna()
    egriden = guc_egrisi()
    yaz(f"Veri: {len(v)} saat, {v.index[0].date()} - {v.index[-1].date()} | gobek {GOBEK_M} m, oran {a.oran}")
    yaz(f"Ortalama hiz {v.mean():.2f} m/s, std {v.std():.2f}, carpiklik {stats.skew(v):.2f}")

    # --- 1. donusum + deterministik kisim
    yaz("\n=== 1. DONUSUM VE DETERMINISTIK KISIM ===")
    lam = stats.boxcox_normmax(v[v > 0].to_numpy()[:: 4], method="mle")
    x = np.sqrt(v.to_numpy())
    yaz(f"Box-Cox en iyi lambda = {lam:.2f} (0,5 = karekok). Karekok kullanildi; carpiklik "
        f"{stats.skew(v):.2f} -> {stats.skew(x):.2f}")
    X = fourier_tasarim(*zaman_ozellikleri(v.index))
    b_m, b_s, z, r2 = deterministik_uydur(x, X)
    yaz(f"Sin/cos terimleri karekok-hizdaki varyansin %{100*r2:.1f}'ini aciklar (geri kalani rastgele)")
    yaz(f"Standart kalan z: ort {z.mean():+.3f}, std {z.std():.3f}, ACF(1) {acf(z,1)[1]:.3f}, "
        f"ACF(24) {acf(z,24)[24]:.3f}")

    # --- 1b. duraganlik: ARIMA'daki d kac olmali?
    yaz("\n=== 1b. DURAGANLIK (ARIMA'daki d) ===")
    dt = duraganlik_testleri(z, a.secim_saat)
    adf_ok, kpss_ok = dt["adf_p"] < 0.05, dt["kpss_p"] > 0.05
    yaz(f"ADF : istatistik {dt['adf_ist']:.2f}, p = {dt['adf_p']:.3g} -> "
        f"{'duragan' if adf_ok else 'birim kok reddedilemedi'}")
    yaz(f"KPSS: istatistik {dt['kpss_ist']:.3f}, p = {dt['kpss_p']:.3g} -> "
        f"{'duragan' if kpss_ok else 'duraganlik reddedildi'}")
    if adf_ok and kpss_ok:
        yaz("Sonuc: d = 0. ARIMA(p,0,q) = ARMA(p,q); fark almaya gerek yok.")
    else:
        yaz("Sonuc: testler tam uyusmuyor; d = 0 ile devam ediliyor ama d = 1 de denenmeli "
            "(ruzgar ortalamaya dondugu icin d = 1 fiziksel olarak beklenmez).")

    # --- 2. ARMA secimi ve tahmini
    yaz("\n=== 2. ARIMA(p,0,q) = ARMA(p,q) SECIMI (son {} saat) ===".format(a.secim_saat))
    t0 = time.time()
    tablo = arma_sec(z, range(1, a.p_max + 1), range(0, a.q_max + 1), a.secim_saat)
    tablo.to_csv(CIKTI / "a2_arma_secim.csv", index=False)
    p, q = int(tablo.loc[0, "p"]), int(tablo.loc[0, "q"])
    yaz(tablo.round(1).to_string(index=False))
    yaz(f"BIC'e gore secilen: ARMA({p},{q})  [{time.time()-t0:.0f} sn]")
    yaz(f"\nTum seriye uyduruluyor ({len(z)} saat)...")
    ar, ma, sigma2, e = arma_uydur(z, p, q)
    yaz(f"AR katsayilari {np.round(ar,4).tolist()} | MA katsayilari {np.round(ma,4).tolist()} | "
        f"sigma2 {sigma2:.4f}")

    # --- 3. kontrol
    yaz("\n=== 3. MODEL GECMISI ACIKLIYOR MU? ===")
    lb = ljung_box(e)
    for lag, sat in lb.iterrows():
        yaz(f"Ljung-Box gecikme {lag}: istatistik {sat['lb_stat']:.0f}, p = {sat['lb_pvalue']:.3g}")
    ea = acf(e, 48)
    yaz(f"Artik ACF: gecikme 1 {ea[1]:+.3f}, 2 {ea[2]:+.3f}, 24 {ea[24]:+.3f}, max|ACF(1-48)| "
        f"{np.abs(ea[1:]).max():.3f}")
    yaz("Not: 175 bin gozlemde Ljung-Box cok kucuk sapmalari da 'anlamli' bulur; artik ACF'nin "
        "buyuklugune de bakilmali (|ACF| < ~0,05 pratikte kucuk).")
    yaz(f"Artik carpiklik {stats.skew(e):.2f}, basiklik (fazla) {stats.kurtosis(e):.2f} (normalde 0, 0)")

    # --- 4. simulasyon
    yaz(f"\n=== 4. SIMULASYON: {a.yil} yil x 8760 saat ===")
    t0 = time.time()
    v_sim = simule_et(ar, ma, sigma2, b_m, b_s, a.yil, rng)
    yil_sim = np.repeat(np.arange(a.yil), SAAT_YIL)
    aep_sim = yillik_aep(v_sim, egriden, yil_sim)
    hiz_yil_sim = pd.Series(v_sim).groupby(yil_sim).mean()
    yaz(f"Sure {time.time()-t0:.0f} sn")
    aep_gecmis = yillik_aep(v.to_numpy(), egriden, v.index.year.to_numpy())
    hiz_yil_g = v.groupby(v.index.year).mean()

    k_g, _, c_g = stats.weibull_min.fit(v.to_numpy()[::3], floc=0)
    k_s, _, c_s = stats.weibull_min.fit(v_sim[: 20 * SAAT_YIL: 3], floc=0)
    ag, asim = acf(v.to_numpy(), 48), acf(v_sim[: 50 * SAAT_YIL], 48)
    kars = pd.DataFrame({
        "Gecmis (ERA5)": [v.mean(), v.std(), k_g, c_g, ag[1], ag[6], ag[24], ag[48],
                          hiz_yil_g.std() / hiz_yil_g.mean(), aep_gecmis.mean(),
                          aep_gecmis.std() / aep_gecmis.mean(), aep_gecmis.quantile(0.5),
                          aep_gecmis.quantile(0.1)],
        "Simulasyon": [v_sim.mean(), v_sim.std(), k_s, c_s, asim[1], asim[6], asim[24], asim[48],
                       hiz_yil_sim.std() / hiz_yil_sim.mean(), aep_sim.mean(),
                       aep_sim.std() / aep_sim.mean(), aep_sim.quantile(0.5), aep_sim.quantile(0.1)],
    }, index=["ort. hiz (m/s)", "std hiz", "Weibull k", "Weibull c", "ACF 1 sa", "ACF 6 sa",
              "ACF 24 sa", "ACF 48 sa", "yillik ort. hiz CV", "ort. AEP (MWh)", "AEP CV",
              "P50 AEP (MWh)", "P90 AEP (MWh)"])
    kars.to_csv(CIKTI / "a2_gecmis_vs_simulasyon.csv")
    yaz(kars.round(3).to_string())

    p50, p90, p99 = aep_sim.quantile([0.5, 0.1, 0.01])
    cf = aep_sim.mean() / (NOMINAL_KW * N_TURBIN / 1000 * SAAT_YIL)
    yaz(f"\nSimulasyon: P50 {p50:,.0f} MWh | P90 {p90:,.0f} MWh ({100*(p90/p50-1):+.1f}%) | "
        f"P99 {p99:,.0f} MWh | ortalama CF %{100*cf:.1f}")
    yaz(f"Gecmis 20 yil: en dusuk {aep_gecmis.min():,.0f} MWh ({aep_gecmis.idxmin()}), "
        f"en yuksek {aep_gecmis.max():,.0f} MWh ({aep_gecmis.idxmax()})")
    alt = (aep_gecmis < p90).sum()
    yaz(f"Gecmis yillardan {alt}/20 tanesi simulasyonun P90'inin altinda (beklenen ~2)")
    yaz("Not: brut uretim (iz, elektrik, durus kayiplari dusulmedi); ERA5 tek oranla duzeltildi.")

    pd.DataFrame({"aep_MWh": aep_sim.values, "ort_hiz": hiz_yil_sim.values}).to_csv(
        CIKTI / "a2_simulasyon_yillik.csv", index_label="yil")
    pd.DataFrame({"aep_MWh": aep_gecmis, "ort_hiz": hiz_yil_g}).to_csv(
        CIKTI / "a2_gecmis_yillik.csv", index_label="yil")
    grafikler(z, v, v_sim, aep_gecmis.values, aep_sim.values, p50, p90)
    (CIKTI / "a2_ozet.txt").write_text("\n".join(rapor), encoding="utf-8")
    print(f"\nCiktilar: {CIKTI}/")


if __name__ == "__main__":
    main()
