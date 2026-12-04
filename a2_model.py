"""
A2 referans modeli (4 Aralik 2026'daki denemelerin son hali), birden fazla sahada.

Ruzgar hizi icin veri uretme sureci (saatlik):
  x_t = sqrt(v_t)
  x_t = m(t) + a_ay(t) + s(t) * z_t
    m(t)  : deterministik ortalama = yillik + gunluk sin/cos + etkilesim
            (SARIMA denendi: mevsimsel kokler birbirini goturdu -> mevsimsellik deterministik)
    a_ay  : aylik anomali; takvim ayina gore oynaklik, aylar arasi ARIMA BIC ile
            (yillar arasi degiskenligi bu katman tasir; o olmadan P90 iyimser cikiyordu)
    s(t)  : mevsimsel/gunluk oynaklik (sin/cos)
    z_t   : saatlik kalan. Normal skoru g = Phi^-1(F(z)) uzerinde ARIMA(p,0,q), BIC ile;
            d = 0 (ADF + KPSS). Simulasyonda:
              - inovasyonlar: 1 haftalik blok bootstrap (kalin kuyruk + kumelenme korunur)
              - kantil esleme: simule g'nin siralamasi gercek z kantillerine eslenir
                (normal varsaymak ortalama uretimi ~%1,5 dusuruyordu)
    Cift sayma duzeltmesi: saatlik katmanin kendi urettigi aylik oynama aylik katmandan dusulur.

Sonra: hiz -> guc egrisi -> yillik uretim (AEP) -> P50/P90 (simule yillarin kantilleri).
Dogrulama: simulasyon gecmisle karsilastirilir (dagilim, hafiza, aylik/yillik oynama, rampalar, KS testi).

Kullanim (Mac'te, ~/bitirme icinde, .venv acikken):
  python3 a2_model.py                       # tum sahalar (~1-2 dk / saha)
  python3 a2_model.py --saha kelmarsh
  python3 a2_model.py --yil 5000            # daha hassas P90
Ciktilar: data/processed/a2_model/<saha>/ ve data/processed/a2_model/sahalar_ozet.csv
"""

import argparse
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal, stats

VERI = Path("data")
CIKTI = VERI / "processed" / "a2_model"
SAAT_YIL = 8760
BLOK = 168                     # blok bootstrap uzunlugu: 1 hafta
REF_EGRI = VERI / "processed" / "kelmarsh_ampirik_guc_egrisi.csv"   # Senvion MM92, SCADA'dan
REF_KW, REF_ROTOR_M = 2050, 92

SAHALAR = {
    "kelmarsh": dict(
        ad="Kelmarsh (6 x Senvion MM92)", era5="era5_kelmarsh_2005_2024.csv",
        gobek_m=75.2, oran=0.91, n_turbin=6, nominal_kw=2050, rotor_m=92, kesme=24.0,
        not_="ERA5 x0,91 (2016 nasel olcumune gore); guc egrisi SCADA'dan ampirik"),
    "hill_of_towie": dict(
        ad="Hill of Towie (21 x Siemens SWT-2.3-VS-82)", era5="era5_hill_of_towie_2005_2024.csv",
        gobek_m=59.0, oran=1.0, n_turbin=21, nominal_kw=2300, rotor_m=82, kesme=25.0,
        not_="ERA5 duzeltmesiz (SCADA henuz yok); guc egrisi MM92'den ozgul guce gore olceklendi "
             "(YAKLASIK) -> mutlak AEP kaba, goreli sonuclar (CV, P90/P50) gecerli"),
}

SABLON = pd.date_range("2001-01-01", periods=SAAT_YIL, freq="h")   # artik olmayan yil
SABLON_AY = SABLON.month.to_numpy() - 1


# ================================================================ yardimcilar
def acf(x, nlag):
    x = np.asarray(x, dtype=float) - np.mean(x)
    f = np.fft.rfft(x, 2 * len(x))
    a = np.fft.irfft(f * np.conj(f))[: nlag + 1]
    return a / a[0]


def tasarim(idx):
    """Sabit + yillik (2 harmonik) + gunluk (2 harmonik) + yillik x gunluk etkilesim (13 kolon)."""
    gun = (idx.dayofyear - 1 + idx.hour / 24).to_numpy(dtype=float)
    a = 2 * np.pi * gun / 365.25
    d = 2 * np.pi * idx.hour.to_numpy(dtype=float) / 24
    kol = [np.ones_like(a)]
    for k in (1, 2):
        kol += [np.cos(k * a), np.sin(k * a)]
    for k in (1, 2):
        kol += [np.cos(k * d), np.sin(k * d)]
    for fa in (np.cos(a), np.sin(a)):
        for fd in (np.cos(d), np.sin(d)):
            kol.append(fa * fd)
    return np.column_stack(kol)


def ay_ortalamalari(seri, n_yil):
    s = np.asarray(seri).reshape(n_yil, SAAT_YIL)
    return np.stack([s[:, SABLON_AY == k].mean(axis=1) for k in range(12)], axis=1)


def arima(y, p, q):
    from statsmodels.tsa.arima.model import ARIMA
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return ARIMA(y, order=(p, 0, q), trend="n").fit()


def arima_sec(y, p_list, q_list):
    satir = []
    for p in p_list:
        for q in q_list:
            try:
                f = arima(y, p, q)
                satir.append(dict(p=p, q=q, aic=f.aic, bic=f.bic))
            except Exception as hata:
                print(f"    ARIMA({p},0,{q}) uyarlanamadi: {hata}")
    return pd.DataFrame(satir).sort_values("bic").reset_index(drop=True)


def katsayilar(f, p, q):
    ar = np.asarray(f.arparams) if p else np.array([])
    ma = np.asarray(f.maparams) if q else np.array([])
    return ar, ma, float(f.params[-1])


def guc_egrisi(saha):
    """Referans (MM92) ampirik egrisini ozgul guce gore olcekler: v_yeni = v_ref * (OG/OG_ref)^(1/3),
    P_yeni = P_ref * nominal/nominal_ref. MM92 icin olcek 1 (egri aynen kullanilir)."""
    e = pd.read_csv(REF_EGRI)
    og = saha["nominal_kw"] / (np.pi * (saha["rotor_m"] / 2) ** 2)
    og_ref = REF_KW / (np.pi * (REF_ROTOR_M / 2) ** 2)
    olcek = (og / og_ref) ** (1 / 3)
    hiz = e["kutu"].to_numpy() * olcek
    guc = np.minimum(e["mean"].clip(lower=0).to_numpy() * saha["nominal_kw"] / REF_KW, saha["nominal_kw"])
    hiz = np.r_[0.0, hiz, hiz[-1] + 0.25 * olcek, saha["kesme"], saha["kesme"] + 1e-6]
    guc = np.r_[0.0, guc, saha["nominal_kw"], saha["nominal_kw"], 0.0]

    def egriden(v):
        return np.interp(v, hiz, guc, left=0, right=0)
    return egriden, olcek


def yillik_aep(v, egriden, yil_no, n_turbin):
    p = egriden(v) * n_turbin / 1000                         # MW
    return pd.Series(p).groupby(yil_no).mean() * SAAT_YIL    # MWh/yil (artik yil etkisi yok)


# ================================================================ 1-3. model kurma
def model_kur(v, yaz, secim_saat):
    x = np.sqrt(v.to_numpy())
    X = tasarim(v.index)
    b_m, *_ = np.linalg.lstsq(X, x, rcond=None)
    r = pd.Series(x - X @ b_m, index=v.index)
    yaz(f"Sin/cos ortalama, karekok-hiz varyansinin %{100*(1-np.var(r)/np.var(x)):.1f}'ini aciklar")

    # aylik katman
    A = r.resample("MS").mean()
    ay_no = A.index.month.to_numpy() - 1
    sd_ay = A.groupby(ay_no).std().to_numpy()
    u = A.to_numpy() / sd_ay[ay_no]
    tab_ay = arima_sec(u, range(0, 3), range(0, 2))
    pa, qa = int(tab_ay.loc[0, "p"]), int(tab_ay.loc[0, "q"])
    ar_a, ma_a, s2_a = katsayilar(arima(u, pa, qa), pa, qa)
    yaz(f"Aylik katman: {len(A)} ay, ACF(1 ay) {pd.Series(u).autocorr(1):+.3f} -> ARIMA({pa},0,{qa}) (BIC)")

    # saatlik katman
    r2 = r.to_numpy() - A.reindex(r.index, method="ffill").to_numpy()
    b_s, *_ = np.linalg.lstsq(X, r2 ** 2, rcond=None)
    taban_s = 0.05 * np.mean(r2 ** 2)
    z = r2 / np.sqrt(np.clip(X @ b_s, taban_s, None))
    g = stats.norm.ppf(stats.rankdata(z) / (len(z) + 1))
    yaz(f"Saatlik kalan z: carpiklik {stats.skew(z):+.2f}, fazla basiklik {stats.kurtosis(z):+.2f} "
        f"-> kantil esleme")

    from statsmodels.tsa.stattools import adfuller, kpss
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        adf = adfuller(g[-secim_saat:], maxlag=48, autolag=None)
        kp = kpss(g[-secim_saat:], regression="c", nlags=48)
    d0 = adf[1] < 0.05 and kp[1] > 0.05
    yaz(f"Duraganlik: ADF {adf[0]:.2f} (p {adf[1]:.3g}), KPSS {kp[0]:.3f} (p {kp[1]:.3g}) -> "
        f"{'d = 0' if d0 else 'DIKKAT: testler uyusmuyor, d = 0 varsayildi'}")

    t0 = time.time()
    tab = arima_sec(g[-secim_saat:], range(1, 4), range(0, 3))
    p, q = int(tab.loc[0, "p"]), int(tab.loc[0, "q"])
    f = arima(g, p, q)
    ar, ma, s2 = katsayilar(f, p, q)
    e = np.asarray(f.resid)[10:]
    yaz(f"Saatlik katman: ARIMA({p},0,{q}) (BIC, son {secim_saat} saat) | AR {np.round(ar,3).tolist()} "
        f"MA {np.round(ma,3).tolist()} | {time.time()-t0:.0f} sn")
    yaz(f"Inovasyon: fazla basiklik {stats.kurtosis(e):.1f}, kumelenme |e| ACF(1) {acf(np.abs(e),1)[1]:.2f} "
        f"-> 1 haftalik blok bootstrap")

    Xs = tasarim(SABLON)
    return dict(m_sab=Xs @ b_m, s_sab=np.sqrt(np.clip(Xs @ b_s, taban_s, None)), sd_ay=sd_ay,
                ar_a=ar_a, ma_a=ma_a, s2_a=s2_a, ar=ar, ma=ma, e=e, z_sirali=np.sort(z),
                secim=dict(aylik=f"ARIMA({pa},0,{qa})", saatlik=f"ARIMA({p},0,{q})",
                           adf=adf[0], kpss=kp[0]), tab=tab, tab_ay=tab_ay)


# ================================================================ 4. simulasyon
def saatlik_z(M, n, rng):
    e = M["e"]
    isinma = 5000
    bas = rng.integers(0, len(e) - BLOK, (n + isinma) // BLOK + 1)
    inov = e[(bas[:, None] + np.arange(BLOK)).ravel()[: n + isinma]]
    gg = signal.lfilter(np.r_[1, M["ma"]], np.r_[1, -M["ar"]], inov)[isinma:]
    sira = np.argsort(np.argsort(gg))
    zs = M["z_sirali"]
    return np.interp((sira + 0.5) / n, (np.arange(len(zs)) + 0.5) / len(zs), zs)


def simule_et(M, n_yil, rng):
    # cift sayma duzeltmesi
    n_den = 200
    var_saatlik = ay_ortalamalari(np.tile(M["s_sab"], n_den) * saatlik_z(M, n_den * SAAT_YIL, rng),
                                  n_den).var(axis=0)
    var_net = np.clip(M["sd_ay"] ** 2 - var_saatlik, 0, None)
    t = 2 * np.pi * (np.arange(12) + 0.5) / 12
    Xa = np.column_stack([np.ones(12), np.cos(t), np.sin(t)])
    b_a, *_ = np.linalg.lstsq(Xa, var_net, rcond=None)
    sd_ay_net = np.sqrt(np.clip(Xa @ b_a, 0.1 * var_net.mean(), None))
    # aylik katman
    isinma = 120
    u = signal.lfilter(np.r_[1, M["ma_a"]], np.r_[1, -M["ar_a"]],
                       rng.normal(0, np.sqrt(M["s2_a"]), 12 * n_yil + isinma))[isinma:]
    u = (u / u.std()).reshape(n_yil, 12)
    # saatlik katman + birlestirme
    x = (np.tile(M["m_sab"], n_yil) + (u * sd_ay_net)[:, SABLON_AY].ravel()
         + np.tile(M["s_sab"], n_yil) * saatlik_z(M, n_yil * SAAT_YIL, rng))
    return np.clip(x, 0, None) ** 2


# ================================================================ 5. dogrulama
def olcutler(v_saat, yil_no, ay_no_seri, aep):
    v_saat = np.asarray(v_saat)
    k, _, c = stats.weibull_min.fit(v_saat[::5], floc=0)
    a = acf(v_saat, 48)
    dv = np.diff(v_saat)
    ay = pd.Series(v_saat).groupby(ay_no_seri).mean()
    yil = pd.Series(v_saat).groupby(yil_no).mean()
    return {"ort. hiz (m/s)": v_saat.mean(), "std hiz": v_saat.std(), "Weibull k": k, "Weibull c": c,
            "ACF 1 sa": a[1], "ACF 24 sa": a[24], "ACF 48 sa": a[48],
            "aylik ort. hiz CV": ay.std() / ay.mean(), "yillik ort. hiz CV": yil.std() / yil.mean(),
            "rampa std (m/s)": dv.std(), "rampa fazla basiklik": stats.kurtosis(dv),
            "rampa |dv| ACF 1 sa": acf(np.abs(dv), 1)[1],
            "ort. AEP (MWh)": aep.mean(), "AEP CV": aep.std() / aep.mean(),
            "P50 (MWh)": aep.quantile(0.5), "P90 (MWh)": aep.quantile(0.1),
            "P90/P50 - 1 (%)": 100 * (aep.quantile(0.1) / aep.quantile(0.5) - 1)}


def calistir(kod, saha, a):
    klasor = CIKTI / kod
    klasor.mkdir(parents=True, exist_ok=True)
    rapor = []

    def yaz(s=""):
        print(s)
        rapor.append(s)

    yaz(f"\n{'=' * 70}\n{saha['ad']}\n{'=' * 70}")
    yaz(f"Not: {saha['not_']}")
    df = pd.read_csv(VERI / "processed" / saha["era5"], index_col=0, parse_dates=True)
    alfa = df["alpha"].clip(-0.2, 0.8).fillna(df["alpha"].median())
    v = (df["ws100"] * (saha["gobek_m"] / 100) ** alfa * saha["oran"]).clip(lower=0).dropna()
    egriden, olcek = guc_egrisi(saha)
    yaz(f"Veri: {len(v)} saat ({v.index[0].year}-{v.index[-1].year}), gobek {saha['gobek_m']} m, "
        f"oran {saha['oran']}, guc egrisi olcegi {olcek:.3f}")

    t0 = time.time()
    M = model_kur(v, yaz, a.secim_saat)
    M["tab"].to_csv(klasor / "saatlik_arima_secim.csv", index=False)
    M["tab_ay"].to_csv(klasor / "aylik_arima_secim.csv", index=False)

    rng = np.random.default_rng(a.tohum)
    v_sim = simule_et(M, a.yil, rng)
    yil_sim = np.repeat(np.arange(a.yil), SAAT_YIL)
    aep_sim = yillik_aep(v_sim, egriden, yil_sim, saha["n_turbin"])
    aep_g = yillik_aep(v.to_numpy(), egriden, v.index.year.to_numpy(), saha["n_turbin"])
    yaz(f"Toplam sure {time.time()-t0:.0f} sn")

    n50 = min(50, a.yil) * SAAT_YIL
    tablo = pd.DataFrame({
        "Gecmis": olcutler(v.to_numpy(), v.index.year.to_numpy(),
                           (v.index.year * 12 + v.index.month).to_numpy(), aep_g),
        "Simulasyon": olcutler(v_sim[:n50], yil_sim[:n50],
                               yil_sim[:n50] * 12 + np.tile(SABLON_AY, n50 // SAAT_YIL), aep_sim)})
    tablo["Sim/Gecmis"] = tablo["Simulasyon"] / tablo["Gecmis"]
    yaz("\n" + tablo.to_string(float_format=lambda f: f"{f:,.3f}"))
    tablo.to_csv(klasor / "gecmis_vs_simulasyon.csv")

    p50, p90, p99 = aep_sim.quantile([0.5, 0.1, 0.01])
    # P90'in Monte Carlo hatasi: kantilin asimptotik standart hatasi sqrt(p(1-p)/n) / f(P90)
    # (yogunluk f, KDE ile; bootstrap'e gore daha kararli)
    se90 = np.sqrt(0.1 * 0.9 / len(aep_sim)) / stats.gaussian_kde(aep_sim.values)(p90)[0]
    bs = np.array([p90 - 1.96 * se90, p90 + 1.96 * se90])
    cf = aep_sim.mean() / (saha["nominal_kw"] * saha["n_turbin"] / 1000 * SAAT_YIL)
    ks = stats.ks_2samp(aep_g.values, aep_sim.values).pvalue
    yaz(f"\nP50 {p50:,.0f} | P90 {p90:,.0f} MWh (%95 aralik {bs[0]:,.0f}-"
        f"{bs[1]:,.0f}, Monte Carlo hatasi) | P99 {p99:,.0f} | CF %{100*cf:.1f}")
    yaz(f"Ortalama AEP farki (sim/gecmis - 1): %{100*(aep_sim.mean()/aep_g.mean()-1):+.2f} | "
        f"KS p = {ks:.2f} | gecmisin {(aep_g < p90).sum()}/{len(aep_g)} yili P90 altinda")
    yaz(f"Gecmisin en kotu yili {aep_g.idxmin()} ({aep_g.min():,.0f} MWh): simulasyonda bu kadar kotu yil "
        f"orani %{100*(aep_sim <= aep_g.min()).mean():.1f}")
    yaz("Not: brut uretim (iz, elektrik, durus kayiplari dusulmedi); belirsizlik yalnizca ruzgarin "
        "dogal degiskenligi (ERA5 duzeltmesi, guc egrisi, kayip belirsizligi henuz yok).")

    pd.DataFrame({"aep_MWh": aep_sim.values}).to_csv(klasor / "simulasyon_yillik.csv", index_label="yil")
    pd.DataFrame({"aep_MWh": aep_g}).to_csv(klasor / "gecmis_yillik.csv", index_label="yil")
    grafik(klasor, saha, v, v_sim[:n50], aep_g, aep_sim, p50, p90)
    (klasor / "ozet.txt").write_text("\n".join(rapor), encoding="utf-8")
    return {"saha": saha["ad"], **M["secim"], "AEP CV gecmis": aep_g.std() / aep_g.mean(),
            "AEP CV sim": aep_sim.std() / aep_sim.mean(),
            "ort AEP farki %": 100 * (aep_sim.mean() / aep_g.mean() - 1), "P50": p50, "P90": p90,
            "P90 %95 alt": bs[0], "P90 %95 ust": bs[1],
            "P90/P50-1 %": 100 * (p90 / p50 - 1), "KS p": ks, "CF %": 100 * cf}


def grafik(klasor, saha, v, v_sim, aep_g, aep_sim, p50, p90):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 3, figsize=(16, 8.5))
    kutu = np.linspace(0, 25, 101)
    ax[0, 0].hist(v, kutu, density=True, color="0.7", label="Gecmis")
    ax[0, 0].hist(v_sim, kutu, density=True, histtype="step", lw=2, label="Simulasyon")
    ax[0, 0].set(title="Saatlik hiz dagilimi", xlabel="m/s")
    ax[0, 1].plot(acf(v.to_numpy(), 96), "k-", lw=2.5, label="Gecmis")
    ax[0, 1].plot(acf(v_sim, 96), "--", lw=2, label="Simulasyon")
    ax[0, 1].set(title="Hizin otokorelasyonu", xlabel="gecikme (saat)")
    ay_g = v.groupby(v.index.month).mean()
    ay_s = pd.Series(v_sim).groupby(np.tile(SABLON.month, len(v_sim) // SAAT_YIL)).mean()
    ax[0, 2].plot(ay_g.index, ay_g.values, "ko-", label="Gecmis")
    ax[0, 2].plot(ay_s.index, ay_s.values, "s--", label="Simulasyon")
    ax[0, 2].set(title="Aylik ortalama hiz", xlabel="ay", ylabel="m/s")
    k2 = np.linspace(-5, 5, 101)
    ax[1, 0].hist(np.diff(v.to_numpy()), k2, density=True, color="0.7", label="Gecmis")
    ax[1, 0].hist(np.diff(v_sim), k2, density=True, histtype="step", lw=2, label="Simulasyon")
    ax[1, 0].set(yscale="log", title="Saatlik hiz degisimi (rampa), log", xlabel="m/s")
    k3 = np.linspace(min(aep_g.min(), aep_sim.min()) / 1000, max(aep_g.max(), aep_sim.max()) / 1000, 40)
    ax[1, 1].hist(aep_sim / 1000, k3, density=True, alpha=0.6, label=f"Simulasyon ({len(aep_sim)} yil)")
    for y in aep_g.values:
        ax[1, 1].axvline(y / 1000, color="k", lw=0.8, alpha=0.6)
    ax[1, 1].axvline(p50 / 1000, color="g", lw=2, label=f"P50 {p50/1000:.1f} GWh")
    ax[1, 1].axvline(p90 / 1000, color="r", lw=2, label=f"P90 {p90/1000:.1f} GWh")
    ax[1, 1].set(title="Yillik uretim (siyah: gecmis yillar)", xlabel="GWh/yil")
    ax[1, 2].plot(np.sort(aep_sim.values) / 1000, np.linspace(0, 1, len(aep_sim)), label="Simulasyon")
    n = len(aep_g)
    ax[1, 2].plot(np.sort(aep_g.values) / 1000, (np.arange(1, n + 1) - 0.5) / n, "ko", ms=4, label="Gecmis")
    ax[1, 2].axhline(0.1, color="r", lw=0.8)
    ax[1, 2].set(title="Birikimli dagilim (kirmizi: P90)", xlabel="GWh/yil")
    for a_ in ax.ravel():
        a_.legend(fontsize=8)
    fig.suptitle(f"A2 referans modeli: {saha['ad']}", fontsize=13)
    fig.tight_layout()
    fig.savefig(klasor / "kontrol.png", dpi=120)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--saha", nargs="+", default=list(SAHALAR), choices=list(SAHALAR))
    ap.add_argument("--yil", type=int, default=1000)
    ap.add_argument("--secim-saat", type=int, default=5 * SAAT_YIL)
    ap.add_argument("--tohum", type=int, default=2026)
    a = ap.parse_args()
    CIKTI.mkdir(parents=True, exist_ok=True)
    ozet = pd.DataFrame([calistir(k, SAHALAR[k], a) for k in a.saha]).set_index("saha")
    print("\n" + "=" * 70 + "\nSAHALAR OZETI\n" + "=" * 70)
    print(ozet.T.to_string(float_format=lambda f: f"{f:,.3f}"))
    ozet.to_csv(CIKTI / "sahalar_ozet.csv")
    print(f"\nCiktilar: {CIKTI}/")


if __name__ == "__main__":
    main()
