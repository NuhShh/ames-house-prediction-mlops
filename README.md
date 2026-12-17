# Ames House Price Prediction (MLOps)

Repo ini berisi pipeline MLOps untuk prediksi harga jual rumah menggunakan dataset Ames Housing (Kaggle House Prices). Kodenya disusun modular di dalam `src/`, dilacak dan dikelola versinya lewat MLflow, dilayani lewat FastAPI di Docker Compose, lalu dipantau dengan log JSON, Prometheus, Grafana, dan script pengecekan data drift

## Dataset, model, dan quality gate

Dataset yang dipakai adalah Ames Housing Dataset (Dean De Cock, 2011), dataset yang sama dengan kompetisi Kaggle House Prices: Advanced Regression Techniques (1.460 baris, lisensi Public Domain / CC0). Script `scripts/prepare_data.py` mengunduhya otomatis lewat OpenML (`house_prices`, version 1) jadi tidak perlu API key Kaggle.

Saya mengambil 9 fitur properti dan kawasan: `overall_qual`, `gr_liv_area`, `total_bsmt_sf`, `garage_cars`, `full_bath`, `year_built`, `lot_area`, `neighborhood`, dan `bldg_type`, dengan target `sale_price` (USD). Tidak ada kolom identitas pribadi di data maupun di log aplikasi.

Preprocessing (`SimpleImputer` dan `OneHotEncoder`) digabung dengan `RandomForestRegressor` dalam satu `sklearn.Pipeline` supaya perlakuan data saat training dan saat serving di API sama persis

Metrik utamanya adalah MAE (USD) karena langsung menunjukkan rata-rata selisih harga prediksi, ditemani RMSE, R2, dan MAPE. Sebagai patokan, `DummyRegressor` (menebak rata-rata harga) punya MAE $57,249, sementara model dangkal (`--max-depth 2`) punya MAE $30,113. Dengan median harga rumah sekitar $163,000, saya taruh batas `max_mae: 25000` di `config.yaml` supaya model yang masuk registry setidaknya memotong error lebih dari 55% dari baseline rata-rata. Jika MAE lebih besar dari $25,000, `src/evaluate.py` melempar `QualityGateError` sehingga run tercatat FAILED di MLflow dan model tidak didaftarkan.

## Arsitektur dan port

```text
prepare_data.py -> src/train.py -> MLflow (:5001)
                                      |
                       load @champion v
traffic.py / Swagger ----------> FastAPI (:8000) <---- promote.py / rollback.py
                                   |       |
               scrape /metrics <---+       +---> docker compose logs api (JSON)
                     |                                     |
                     v                                     v
             Prometheus (:9090) -> Grafana (:3000)   drift_report.py (PSI + KS)
```

Daftar port (semua di-bind ke `127.0.0.1`, bisa diubah lewat `.env`):

| Service | Alamat | Env port |
|---|---|---|
| FastAPI | `http://127.0.0.1:8000/docs` | `API_PORT` |
| MLflow | `http://127.0.0.1:5001` | `MLFLOW_PORT` |
| Prometheus | `http://127.0.0.1:9090/alerts` | `PROMETHEUS_PORT` |
| Grafana | `http://127.0.0.1:3000/d/ames-house` | `GRAFANA_PORT` |

Catatan: Grafana bisa dilihat tanpa login (mode Viewer; akun edit `admin`/`admin`). Jika port 3000 di `localhost` sedang dipakai aplikasi lain, buka langsung lewat `http://127.0.0.1:3000/d/ames-house` atau ubah `GRAFANA_PORT` di `.env`.

## Cara menjalankan dari nol

Pastikan Docker Desktop (sedang jalan), Python 3.11, dan Git sudah terpasang.

1. Clone repo dan buat virtual environment.

Windows PowerShell:
```powershell
git clone https://github.com/NuhShh/ames-house-prediction-mlops.git
cd ames-house-prediction-mlops
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```
Kalau PowerShell menolak `Activate.ps1`, jalankan sekali `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` lalu ulangi.

macOS / Linux:
```bash
git clone https://github.com/NuhShh/ames-house-prediction-mlops.git
cd ames-house-prediction-mlops
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Kalau ingin mengubah port atau menyalakan token untuk endpoint `/admin/reload`, salin `.env.example` menjadi `.env` terlebih dahulu.

2. Ambil data dan jalankan container:
```bash
python scripts/prepare_data.py
docker compose up -d --build
docker compose ps
```

Sebelum ada model di registry, `/health` akan menjawab `status: "degraded"` dan `/predict` menjawab `503`.

3. Latih model pertama (lolos) dan model dangkal (ditolak gate), lalu uji API:
```bash
python -m src.train
python -m src.train --max-depth 2
```
Reload API supaya memuat v1 (PowerShell pakai `Invoke-RestMethod -Method Post http://127.0.0.1:8000/admin/reload`, macOS/Linux pakai `curl -X POST http://127.0.0.1:8000/admin/reload`), lalu jalankan smoke test:
```bash
python scripts/smoke_test.py --expect-version 1
```

4. Latih versi 2, promosikan, lalu coba rollback:
```bash
python -m src.train --n-estimators 300 --max-features 0.5
python scripts/promote.py
python scripts/smoke_test.py --expect-version 2
python scripts/traffic.py --scenario live --n 200 --rate 25 --invalid 0.05
python scripts/rollback.py --reason "latihan rollback pasca-deploy"
python scripts/smoke_test.py --expect-version 1
```

5. Kirim trafik drift, cek log JSON, dan jalankan drift report:
```bash
python scripts/traffic.py --scenario live --n 100 --rate 20 --invalid 0.05
python scripts/traffic.py --scenario drift --n 360 --rate 6
docker compose logs api --no-log-prefix --tail 3
python scripts/drift_report.py --current data/live_normal.csv
python scripts/drift_report.py --current data/live_drift.csv
```

Drift report juga bisa membaca langsung dari log API:
```bash
docker compose logs api --no-log-prefix > logs/api.jsonl
python scripts/drift_report.py --current logs/api.jsonl --no-model
```

## Bukti hasil

### Training dan MLflow

Run default (`rf100-depthNone-mf1.0-leaf1`) mendapat MAE $20,274 (R2 0.852), lolos gate dan terdaftar sebagai v1. Run dangkal (`--max-depth 2`) mendapat MAE $30,113 (R2 0.674), ditolak gate dengan exit code 1 dan status FAILED di MLflow tanpa masuk registry. Run tuned (`--n-estimators 300 --max-features 0.5`) mendapat MAE $19,234 (R2 0.868) dan terdaftar sebagaai v2.

![MLflow Experiments](docs/screenshots/mlflow-experiments.png)

Di Model Registry `ames-house-price`, tersimpan v1 dan v2 lengkap dengan alias `@champion`, `@challenger`, dan `@previous`:

![MLflow Model Registry](docs/screenshots/mlflow-registry.png)

### Promote, rollback, dan smoke test

```text
Champion  v1: MAE $20,274
Kandidat  v2: MAE $19,234
[OK] @champion: v1 -> v2

Registry 'ames-house-price':
  v1   MAE $20,274    @previous
  v2   MAE $19,234    @challenger @champion
[OK] API sekarang melayani v2  (cek: http://localhost:8000/health)

{"status":"ok","model_name":"ames-house-price","model_alias":"champion","model_version":"2","run_id":"ad3ed838bb3c460d9fb3ea7669370894","detail":null}

[OK] ROLLBACK @champion: v2 -> v1
[OK] API sekarang melayani v1  (cek: http://localhost:8000/health)

[OK] GET /health -> 200
[OK] Model @champion sudah dimuat (version=1, status=ok, detail=None)
[OK] POST /predict valid -> 200 & harga wajar -> 200 {"sale_price_usd":200195,"model_version":"1","request_id":"30fe6e43a64e","latency_ms":38.79}
[OK] POST /predict neighborhood tidak dikenal -> 422 -> 422
[OK] GET /metrics berisi predictions_total & input_gr_liv_area_sqft
SMOKE TEST LULUS
```

### Contoh log JSON API

```json
{"ts": "2026-12-17T09:50:59.696+00:00", "level": "INFO", "logger": "api", "event": "model_reloaded", "old_version": "2", "new_version": "1"}
{"ts": "2026-12-17T09:51:06.301+00:00", "level": "INFO", "logger": "api", "event": "prediction", "request_id": "30fe6e43a64e", "model_version": "1", "features": {"overall_qual": 7, "gr_liv_area": 1710, "total_bsmt_sf": 856, "garage_cars": 2, "full_bath": 2, "year_built": 2003, "lot_area": 8450, "neighborhood": "CollgCr", "bldg_type": "1Fam"}, "prediction": 200195, "latency_ms": 38.79}
{"ts": "2026-12-17T09:51:08.377+00:00", "level": "WARNING", "logger": "api", "event": "request_failed", "endpoint": "/predict", "status": 422}
```

### Grafana dan alert Prometheus

Dashboard dimuat otomatis dari `monitoring/grafana/dashboards/ames-house.json` dan menampikan versi model, total prediksi, error rate 5xx, latency p50 dan p95, request rate per status HTTP, distribusi prediksi harga, drift watch `gr_liv_area`, serta perpindahan trafik antar versi model

![Grafana Overview](docs/screenshots/grafana-overview.png)

![Grafana Drift dan Versi Model](docs/screenshots/grafana-drift-versions.png)

Saat trafik drift berjalan lebih dari 30 detik dengan rata-rata `gr_liv_area` di atas 1.850 sqft, aturan `DriftGrLivArea` di `monitoring/prometheus/alerts.yml` berubah menjadi FIRING:

![Prometheus Alerts](docs/screenshots/prometheus-alerts.png)

### Laporan drift (normal vs drift)

Data dibagi deterministik di `scripts/prepare_data.py` menjadi 80% `train.csv` (1.168 baris) dan 20% `live_normal.csv` (292 baris). Untuk `live_drift.csv` (300 baris), 78% baris diambil dari kawasan modern/premium (`NridgHt`, `NoRidge`, `Somerst`, `CollgCr`, `StoneBr`, `Timber`), `gr_liv_area` dinaikkan 22% sampai 48%, `year_built` digeser +8 sampai +20 tahun (maksimal 2010), `overall_qual` dinaikkan, dan harga jual ditambah inflasi 18%.

Hasil `data/live_normal.csv` (exit code 0):
```text
fitur              rata-rata ref -> sekarang        p-value     PSI  status
----------------------------------------------------------------------------
overall_qual       6.1 -> 6.1 (+0%)                       1   0.006  AMAN
gr_liv_area        1506.9 -> 1549.8 (+3%)              0.27   0.051  AMAN
total_bsmt_sf      1051.8 -> 1079.9 (+3%)              0.82   0.024  AMAN
garage_cars        1.8 -> 1.8 (-0%)                       1   0.000  AMAN
full_bath          1.6 -> 1.6 (+2%)                       1   0.033  AMAN
year_built         1971.4 -> 1970.6 (-0%)              0.65   0.023  AMAN
lot_area           10188.0 -> 11832.3 (+16%)           0.21   0.028  AMAN
neighborhood       (kategori: neighborhood)            0.89   0.071  AMAN
bldg_type          (kategori: bldg_type)              0.093   0.030  AMAN
----------------------------------------------------------------------------
Ringkasan: 0 fitur DRIFT, 0 WASPADA
MAE champion v1: test set $20,274 -> data ini $22,218 (1.10x)
```

Hasil `data/live_drift.csv` (exit code 1):
```text
fitur              rata-rata ref -> sekarang        p-value     PSI  status
----------------------------------------------------------------------------
overall_qual       6.1 -> 7.7 (+25%)                3.6e-40   1.108  DRIFT
gr_liv_area        1506.9 -> 2280.5 (+51%)          4.6e-57   1.909  DRIFT
total_bsmt_sf      1051.8 -> 1554.1 (+48%)          2.4e-31   1.014  DRIFT
garage_cars        1.8 -> 2.2 (+26%)                6.3e-10   0.436  DRIFT
full_bath          1.6 -> 1.8 (+16%)                1.4e-07   0.176  WASPADA
year_built         1971.4 -> 1999.3 (+1%)          1.3e-104   3.131  DRIFT
lot_area           10188.0 -> 13616.4 (+34%)          3e-19   0.505  DRIFT
neighborhood       (kategori: neighborhood)         1.5e-41   1.272  DRIFT
bldg_type          (kategori: bldg_type)               0.02   0.052  WASPADA
----------------------------------------------------------------------------
Ringkasan: 7 fitur DRIFT, 2 WASPADA
MAE champion v1: test set $20,274 -> data ini $58,863 (2.90x)
```

Pada data normal, semua fitur masih di bawah ambang PSI 0.10 dengan p-value di atas 0.05, dan MAE model di data baru ($22,218) masih dekat dengan test set ($20,274). Pada data drift, 7 fitur melewati PSI 0.25 (tertinggi di `year_built`, `gr_liv_area`, dan `neighborhood`) sehingga script keluar dengan exit code 1 dan MAE model naik hampir tiga kali lipat ke $58,863.

## Tambahan (bonus)

- Alert Prometheus di `monitoring/prometheus/alerts.yml` (`HighErrorRate5xx`, `SlowPredictLatencyP95`, `DriftGrLivArea`).
- Proteksi token untuk `POST /admin/reload` lewat env `ADMIN_TOKEN` dan header `X-Admin-Token` (dibalas `401` kalau tidak cocok).
- Script `scripts/scheduled_retrain.py` untuk retraining terjadwal (misalnya lewat cron): cek `drift_report.py` dulu, skip kalau aman, dan panggil `src.train` + `promote.py` kalau terdeteksi drift.

## Kalau ini produksi sungguhan

Jika sistem ini dijalankan di produksi sungguhan, saya akan mengaktifkan autentikasi token (`ADMIN_TOKEN`) untuk endpoint `/admin/reload` dan membatasi akses MLflow hanya di jaringan internal. Untuk monitoring, Prometheus akan disambungkan ke Alertmanager supaya alert error 5xx atau latency tinggi langsung mengirim notifikasi ke tim, sedangkan alert drift cukup dicatat sebagai tiket evaluasi. Retraining juga akan dijadwalkan rutiin memakai cron atau Prefect dan dipicu saat drift terdeteksi atau data berlabel baru masuk, sementara file dataset dikelola dengan DVC supaya versi data dan model selalu jelas
