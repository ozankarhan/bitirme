"""
A2 SARIMA karsilastirmasi: gunluk dongu sin/cos ile mi, SARIMA'nin 24 saatlik mevsimsel terimi ile mi?

Uc model (hepsinde: karekok, yillik sin/cos, aylik anomali katmani, kantil esleme, ayni p,q = 2,1):
  A  sin/cos   : ortalamada gunluk sin/cos  + ARIMA(2,0,1)                  (a2_aylik_katman.py ile ayni)
  B  SARIMA    : ortalamada gunluk terim YOK + SARIMA(2,0,1)(P,0,Q)_24       (P,Q BIC ile)
  C  ikisi     : ortalamada gunluk sin/cos  + SARIMA(2,0,1)(1,0,1)_24       (kalan 24 saat korelasyonu icin)
Not: oynaklik s(t) her ucunde gunluk terimleri icerir (SARIMA ortalamayi modeller, oynakligi degil).

SARIMA cok daha yavas oldugu icin modeller son 2 yil (17.520 saat) uzerinde kurulur.
Karsilastirma olcutleri: artiklarin 24/48 saat ACF'si, gunluk profil (Ocak/Temmuz),
ortalama uretim farki, P50/P90, sure.

Kullanim (Mac'te, ~/bitirme icinde, .venv acikken; birkac dakika surebilir):
  python3 a2_sarima.py
Ciktilar: data/processed/a2_sarima/
"""

import argparse
import time

import numpy as np
import pandas as pd
from scipy import signal, stats

import a2_arma_deneme as v1
from a2_aylik_katman import SABLON, SABLON_AY, ay_ortalamalari

CIKTI = v1.VERI / "processed" / "a2_sarima"
SAAT_YIL = v1.SAAT_YIL
S = 24  # mevsimsel periyot (saat)


def tasarim(gun_yil, saat, gunluk: bool):
    """Sabit + yillik 2 harmonik; gunluk=True ise gunluk 2 harmonik + yillik x gunluk etkilesim."""
    X = v1.fourier_tasarim(gun_yil, saat)  # 13 kolon: 1, yillik(4), gunluk(4), etkilesim(4)
    return X if gunluk else X[:, :5]


def polinomlar(f, P, Q):
    """Carpimsal SARIMA'yi lfilter icin tek AR ve MA polinomuna acar:
    (1 - phi(B))(1 - Phi(B^24)) z = (1 + theta(B))(1 + Theta(B^24)) e"""
    ar = np.r_[1, -np.asarray(f.arparams)] if len(f.arparams) else np.array([1.0])
    ma = np.r_[1, np.asarray(f.maparams)] if len(f.maparams) else np.array([1.0])
    sar = np.zeros(S * P + 1)
    sar[0] = 1
    for k, c in enumerate(np.atleast_1d(f.seasonalarparams) if P else [], start=1):
        sar[S * k] = -c
    sma = np.zeros(S * Q + 1)
    sma[0] = 1
    for k, c in enumerate(np.atleast_1d(f.seasonalmaparams) if Q else [], start=1):
        sma[S * k] = c
    return np.convolve(ar, sar), np.convolve(ma, sma), float(f.params[-1])


def uydur(g, P, Q, n_son):
    import warnings
    from statsmodels.tsa.arima.model import ARIMA
    t0 = time.time()
    with warnings.catch_warnings():  # yakinsama uyarilari ekrani doldurmasin
        warnings.simplefilter("ignore")
        f = ARIMA(g[-n_son:], order=(2, 0, 1), seasonal_order=(P, 0, Q, S), trend="n").fit()
    return f, time.time() - t0


def acf(x, k):
    return v1.acf(x, k)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--yil", type=int, default=1000)
    ap.add_argument("--son-saat", type=int, default=2 * SAAT_YIL, help="modelin kurulacagi son kac saat")
    ap.add_argument("--tohum", type=int, default=2026)
    a = ap.parse_args()
    CIKTI.mkdir(parents=True, exist_ok=True)
    rapor = []

    def yaz(s=""):
        print(s)
        rapor.append(s)

    v = v1.hiz_serisi(v1.OLCUM_ORANI).dropna()
    egriden = v1.guc_egrisi()
    x = np.sqrt(v.to_numpy())
    gun, saat = v1.zaman_ozellikleri(v.index)
    gun_s, saat_s = v1.zaman_ozellikleri(SABLON)
    aep_g = v1.yillik_aep(v.to_numpy(), egriden, v.index.year.to_numpy())
    yaz(f"Veri: {len(v)} saat; modeller son {a.son_saat} saat uzerinde kuruluyor")

    # gecmis gunluk profil (Ocak, Temmuz)
    prof_g = {ay: v[v.index.month == ay].groupby(v.index.hour[v.index.month == ay]).mean().to_numpy()
              for ay in (1, 7)}

    sonuc, profiller = {}, {}
    for ad, gunluk, adaylar in [("A sin/cos", True, [(0, 0)]),
                                ("B SARIMA", False, [(1, 0), (0, 1), (1, 1)]),
                                ("C ikisi", True, [(1, 1)])]:
        yaz(f"\n=== {ad} ===")
        rng = np.random.default_rng(a.tohum)
        X = tasarim(gun, saat, gunluk)
        Xs = tasarim(gun_s, saat_s, gunluk)
        Xv = v1.fourier_tasarim(gun, saat)          # oynaklik icin her zaman tam tasarim
        Xvs = v1.fourier_tasarim(gun_s, saat_s)
        b_m, *_ = np.linalg.lstsq(X, x, rcond=None)
        r = pd.Series(x - X @ b_m, index=v.index)
        A = r.resample("MS").mean()
        ay_no = A.index.month.to_numpy() - 1
        sd_ay = A.groupby(ay_no).std().to_numpy()
        r2 = r.to_numpy() - A.reindex(r.index, method="ffill").to_numpy()
        b_s, *_ = np.linalg.lstsq(Xv, r2 ** 2, rcond=None)
        s = np.sqrt(np.clip(Xv @ b_s, 0.05 * np.mean(r2 ** 2), None))
        z = r2 / s
        z_sirali = np.sort(z)
        p_iz = (np.arange(len(z)) + 0.5) / len(z)
        g = stats.norm.ppf(stats.rankdata(z) / (len(z) + 1))
        yaz(f"Sin/cos ortalama, karekok-hiz varyansinin %{100*(1-np.var(r)/np.var(x)):.1f}'ini aciklar; "
            f"z'nin ACF(24) {acf(g,24)[24]:.3f}")

        # model secimi
        en_iyi = None
        for P, Q in adaylar:
            f, sure = uydur(g, P, Q, a.son_saat)
            yaz(f"  SARIMA(2,0,1)({P},0,{Q})_24: BIC {f.bic:10.1f}  ({sure:5.1f} sn)")
            if en_iyi is None or f.bic < en_iyi[0].bic:
                en_iyi = (f, P, Q, sure)
        f, P, Q, sure = en_iyi
        ar, ma, s2 = polinomlar(f, P, Q)
        e = np.asarray(f.resid)[S * max(P, Q) + 5:]
        ea = acf(e, 48)
        yaz(f"Secilen: SARIMA(2,0,1)({P},0,{Q})_24 | AR {np.round(f.arparams,3).tolist()} "
            f"MA {np.round(f.maparams,3).tolist()} | mevsimsel AR "
            f"{np.round(np.atleast_1d(f.seasonalarparams),3).tolist() if P else []} MA "
            f"{np.round(np.atleast_1d(f.seasonalmaparams),3).tolist() if Q else []}")
        yaz(f"Artik ACF: 1 {ea[1]:+.3f} | 24 {ea[24]:+.3f} | 48 {ea[48]:+.3f}")

        def simule(n):
            isinma = 24 * 500
            e_ = rng.normal(0, np.sqrt(s2), n + isinma)
            gg = signal.lfilter(ma, ar, e_)[isinma:]
            return np.interp(stats.norm.cdf(gg), p_iz, z_sirali)

        # aylik katman + cift sayma duzeltmesi (a2_aylik_katman.py ile ayni)
        m_sab = Xs @ b_m
        s_sab = np.sqrt(np.clip(Xvs @ b_s, 0.05 * np.mean(r2 ** 2), None))
        n_den = 200
        var_saatlik = ay_ortalamalari(np.tile(s_sab, n_den) * simule(n_den * SAAT_YIL), n_den).var(axis=0)
        var_net = np.clip(sd_ay ** 2 - var_saatlik, 0, None)
        t = 2 * np.pi * (np.arange(12) + 0.5) / 12
        Xa = np.column_stack([np.ones(12), np.cos(t), np.sin(t)])
        b_a, *_ = np.linalg.lstsq(Xa, var_net, rcond=None)
        sd_ay_net = np.sqrt(np.clip(Xa @ b_a, 0.1 * var_net.mean(), None))

        t0 = time.time()
        u = rng.standard_normal((a.yil, 12)) * sd_ay_net
        x_sim = np.tile(m_sab, a.yil) + u[:, SABLON_AY].ravel() + np.tile(s_sab, a.yil) * simule(a.yil * SAAT_YIL)
        v_sim = np.clip(x_sim, 0, None) ** 2
        yil_sim = np.repeat(np.arange(a.yil), SAAT_YIL)
        aep = v1.yillik_aep(v_sim, egriden, yil_sim)
        p50, p90 = aep.quantile([0.5, 0.1])
        ay_tekrar = np.tile(SABLON.month.to_numpy(), a.yil)
        saat_tekrar = np.tile(SABLON.hour.to_numpy(), a.yil)
        profiller[ad] = {ay: pd.Series(v_sim[ay_tekrar == ay]).groupby(saat_tekrar[ay_tekrar == ay]).mean().to_numpy()
                         for ay in (1, 7)}
        prof_hata = np.mean([np.sqrt(np.mean((profiller[ad][ay] - prof_g[ay]) ** 2)) for ay in (1, 7)])
        vs = v_sim[: 50 * SAAT_YIL]
        sonuc[ad] = {
            "model": f"SARIMA(2,0,1)({P},0,{Q})_24" if (P or Q) else "ARIMA(2,0,1)",
            "kurulum suresi (sn)": round(sure, 1),
            "artik ACF 24": ea[24], "artik ACF 48": ea[48],
            "hiz ACF 24 (gecmis %.3f)" % acf(v.to_numpy(), 24)[24]: acf(vs, 24)[24],
            "hiz ACF 48 (gecmis %.3f)" % acf(v.to_numpy(), 48)[48]: acf(vs, 48)[48],
            "gunluk profil hatasi (m/s)": prof_hata,
            "ort. AEP farki (%)": 100 * (aep.mean() / aep_g.mean() - 1),
            "AEP CV (gecmis %.3f)" % (aep_g.std() / aep_g.mean()): aep.std() / aep.mean(),
            "P50 (MWh)": p50, "P90 (MWh)": p90, "P90/P50 - 1 (%)": 100 * (p90 / p50 - 1),
        }
        yaz(f"Simulasyon {time.time()-t0:.0f} sn | P50 {p50:,.0f} | P90 {p90:,.0f} MWh | "
            f"gunluk profil hatasi {prof_hata:.3f} m/s")

    tablo = pd.DataFrame(sonuc)
    yaz("\n=== KARSILASTIRMA ===")
    yaz(tablo.to_string(float_format=lambda f: f"{f:,.3f}"))
    tablo.to_csv(CIKTI / "a2_sarima_karsilastirma.csv")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2), sharey=False)
    for i, ay in enumerate((1, 7)):
        ax[i].plot(prof_g[ay], "k-", lw=2.5, label="Gecmis")
        for ad, stil in zip(profiller, ("--", ":", "-.")):
            ax[i].plot(profiller[ad][ay], stil, lw=1.8, label=ad)
        ax[i].set(title=f"Gunluk profil, {'Ocak' if ay == 1 else 'Temmuz'}", xlabel="saat (UTC)", ylabel="m/s")
        ax[i].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(CIKTI / "a2_sarima_gunluk_profil.png", dpi=130)
    (CIKTI / "a2_sarima_ozet.txt").write_text("\n".join(rapor), encoding="utf-8")
    print(f"\nCiktilar: {CIKTI}/")


if __name__ == "__main__":
    main()
