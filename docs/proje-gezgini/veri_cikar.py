"""Proje gezgini icin data/processed ciktilarini tek bir veri.json dosyasina toplar.
Kullanim: python3 docs/proje-gezgini/veri_cikar.py   (~/bitirme icinde)"""
import json, os, shutil
import numpy as np, pandas as pd

K = os.path.expanduser('~/bitirme')
P = os.path.join(K, 'data/processed')
O = os.path.join(K, 'docs/proje-gezgini')
r = lambda x, n=3: None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), n)

def tablo(path, idx=True):
    d = pd.read_csv(path, index_col=0 if idx else None)
    return {'kol': [str(c) for c in d.columns], 'sat': [[str(i)] + [v if isinstance(v, str) else r(v, 4) for v in row] for i, row in zip(d.index, d.values)]} if idx else \
           {'kol': [str(c) for c in d.columns], 'sat': [[v if isinstance(v, str) else r(v, 4) for v in row] for row in d.values]}

def ozet(a):
    a = np.asarray(a, float)
    return {'p10': r(np.quantile(a, .9), 0), 'p50': r(np.quantile(a, .5), 0), 'p90': r(np.quantile(a, .1), 0),
            'ort': r(a.mean(), 0), 'cv': r(a.std() / a.mean(), 4), 'n': len(a)}

def hist(a, lo, hi, w):
    b = np.arange(lo, hi + w, w)
    h, _ = np.histogram(a, b)
    return {'lo': lo, 'w': w, 'n': h.tolist()}

V = {}
# --- G1 veri ---
V['g1'] = tablo(os.path.join(K, 'data/g1_fizibilite_ozet.csv'), idx=False)
for s in ['kelmarsh', 'hill_of_towie']:
    e = pd.read_csv(f'{P}/era5_{s}_2005_2024.csv', parse_dates=['time'])
    e['y'] = e.time.dt.year
    e['ws50'] = e.ws100 * (50 / 100) ** e.alpha.clip(-0.5, 1)
    n = pd.read_csv(f'{P}/nasa_{s}_2005_2024.csv', parse_dates=['ay'])
    n['y'] = n.ay.dt.year
    g = {'yil': sorted(e.y.unique().tolist()),
         'ws100': [r(x) for x in e.groupby('y').ws100.mean()],
         'ws50': [r(x) for x in e.groupby('y').ws50.mean()],
         'nasa50': [r(x) for x in n.groupby('y').ws50_nasa.mean()],
         'ay': [r(x) for x in e.groupby(e.time.dt.month).ws100.mean()],
         'saat': [r(x) for x in e.groupby(e.time.dt.hour).ws100.mean()],
         'ay_ws10': [r(x) for x in e.groupby(e.time.dt.month).ws10.mean()],
         'saat_ws10': [r(x) for x in e.groupby(e.time.dt.hour).ws10.mean()],
         'yon': np.histogram(e.wd100 % 360, np.arange(0, 361, 30), weights=e.ws100 ** 3)[0].round(0).tolist(),
         'yon_frek': np.histogram(e.wd100 % 360, np.arange(0, 361, 30))[0].tolist(),
         'hist100': hist(e.ws100.values, 0, 26, 0.5)}
    V['era5_' + s] = g
# --- SCADA ---
V['scada_yillik'] = tablo(f'{P}/kelmarsh_scada_yillik_2016_2024.csv')
V['kalibrasyon'] = tablo(f'{P}/a2_backtest/kelmarsh_yillik_kalibrasyon.csv')
V['turbin'] = tablo(f'{P}/kelmarsh_uretim_ozeti.csv')
ge = pd.read_csv(f'{P}/kelmarsh_guc_egrisi_yillara_gore.csv')
V['guc_yil'] = {'kutu': ge.kutu.tolist(), 'yil': {c: [r(v, 1) for v in ge[c]] for c in ge.columns[1:]}}
for ad, f in [('guc_ref', 'kelmarsh_ampirik_guc_egrisi.csv'), ('guc_2016', 'kelmarsh_ampirik_guc_egrisi_2016.csv')]:
    d = pd.read_csv(f'{P}/{f}')
    V[ad] = {'kutu': d.kutu.tolist(), 'kw': [r(v, 1) for v in d['mean']], 'n': d['count'].tolist()}
c = pd.read_csv(f'{P}/kelmarsh_era5_karsilastirma_saatlik.csv').dropna(subset=['hiz', 'hiz_gobek'])
cs = c.sample(min(900, len(c)), random_state=1)
V['sacilim'] = {'scada': [r(v, 2) for v in cs.hiz], 'era5': [r(v, 2) for v in cs.hiz_gobek], 'n': len(c),
                'kor': r(np.corrcoef(c.hiz, c.hiz_gobek)[0, 1]), 'oran': r(c.hiz.mean() / c.hiz_gobek.mean()),
                'sapma': r((c.hiz_gobek - c.hiz).mean())}
# --- A2 surumleri ---
gec = pd.read_csv(f'{P}/a2_model/kelmarsh/gecmis_yillik.csv')
V['gecmis_aep'] = {'yil': gec.yil.tolist(), 'aep': [r(v, 0) for v in gec.aep_MWh], 'hiz': [r(v) for v in gec.ort_hiz] if 'ort_hiz' in gec else None}
seri = {'v1 · sadece saatlik ARMA': pd.read_csv(f'{P}/a2/a2_simulasyon_yillik.csv').aep_MWh,
        'v2 · + aylık katman': pd.read_csv(f'{P}/a2_v2/a2v2_simulasyon_yillik.csv').aep_MWh}
kq = pd.read_csv(f'{P}/a2_kuyruk/a2_kuyruk_simulasyon_yillik.csv')
seri['v3 · normal inovasyon'] = kq['normal']
seri['v3 · bootstrap'] = kq['bootstrap']
seri['v3 · blok bootstrap'] = kq['blok bootstrap']
seri['Son model (a2_model)'] = pd.read_csv(f'{P}/a2_model/kelmarsh/simulasyon_yillik.csv').aep_MWh
seri['Geçmiş 20 yıl (ERA5)'] = gec.aep_MWh
V['sim'] = {k: {'ozet': ozet(v), 'hist': hist(v.values, 24000, 46000, 1000)} for k, v in seri.items()}
ht = pd.read_csv(f'{P}/a2_model/hill_of_towie/simulasyon_yillik.csv').aep_MWh
hg = pd.read_csv(f'{P}/a2_model/hill_of_towie/gecmis_yillik.csv')
V['sim_hot'] = {'ozet': ozet(ht), 'hist': hist(ht.values, 80000, 150000, 2500), 'gecmis': [r(v, 0) for v in hg.aep_MWh], 'gecmis_ozet': ozet(hg.aep_MWh)}
V['arma_v1'] = tablo(f'{P}/a2/a2_arma_secim.csv', idx=False)
V['arma_son'] = tablo(f'{P}/a2_model/kelmarsh/saatlik_arima_secim.csv', idx=False)
V['aylik_arima'] = tablo(f'{P}/a2_model/kelmarsh/aylik_arima_secim.csv', idx=False)
V['v1_tablo'] = tablo(f'{P}/a2/a2_gecmis_vs_simulasyon.csv')
V['v2_tablo'] = tablo(f'{P}/a2_v2/a2v2_karsilastirma.csv')
V['kuyruk_tablo'] = tablo(f'{P}/a2_kuyruk/a2_kuyruk_karsilastirma.csv')
V['sarima_tablo'] = tablo(f'{P}/a2_sarima/a2_sarima_karsilastirma.csv')
for s in ['kelmarsh', 'hill_of_towie']:
    V['son_' + s] = tablo(f'{P}/a2_model/{s}/gecmis_vs_simulasyon.csv')
    V['bel_kay_' + s] = tablo(f'{P}/a2_belirsizlik/{s}/belirsizlik_kaynaklari.csv')
    V['bel_ufuk_' + s] = tablo(f'{P}/a2_belirsizlik/{s}/p50_p90_ufuk.csv')
V['sigma_v'] = tablo(f'{P}/a2_belirsizlik/hill_of_towie/sigma_v_senaryolari.csv')
V['sahalar'] = tablo(f'{P}/a2_model/sahalar_ozet.csv', idx=False)
V['bt_model'] = tablo(f'{P}/a2_backtest/model_testi_detay.csv', idx=False)
V['bt_scada'] = tablo(f'{P}/a2_backtest/kelmarsh_uretim_backtest.csv')
json.dump(V, open(f'{O}/veri.json', 'w'), ensure_ascii=False, separators=(',', ':'))
os.makedirs(f'{O}/grafik', exist_ok=True)
for src, dst in [('a2/a2_kontrol.png', 'v1_kontrol'), ('a2/a2_acf_pacf.png', 'v1_acf'), ('a2_v2/a2v2_kontrol.png', 'v2_kontrol'),
                 ('a2_kuyruk/a2_kuyruk_kontrol.png', 'kuyruk'), ('a2_sarima/a2_sarima_gunluk_profil.png', 'sarima'),
                 ('a2_model/kelmarsh/kontrol.png', 'son_kelmarsh'), ('a2_model/hill_of_towie/kontrol.png', 'son_hot'),
                 ('a2_backtest/backtest.png', 'backtest'), ('a2_belirsizlik/belirsizlik.png', 'belirsizlik')]:
    shutil.copy(f'{P}/{src}', f'{O}/grafik/{dst}.png')
print('veri.json', os.path.getsize(f'{O}/veri.json') // 1024, 'KB')
