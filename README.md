# NetGuard AI - AI Engine Starter

Versi awal AI Engine untuk diuji secara lokal menggunakan data simulasi. Pipeline ini belum terhubung ke API/backend Nabil atau dashboard Raka.

## 1. Fitur versi awal

- Memvalidasi telemetry CSV.
- Menghitung kecepatan RX/TX dari counter byte kumulatif per perangkat (KB/s).
- Melatih Isolation Forest menggunakan data baseline normal.
- Mendeteksi baris telemetry yang menyimpang.
- Menulis hasil prediksi ke CSV beserta anomaly score dan rekomendasi pemeriksaan awal.
- Menghitung metrik evaluasi jika file input memiliki kolom `known_label`.

## 2. Struktur

```text
ai_engine/
  config.py
  generate_sample_data.py
  preprocess.py
  train_model.py
  predictor.py
  data/testing/
  saved_models/
  reports/
tests/
requirements.txt
```

## 3. Persiapan environment (Windows PowerShell)

Aktifkan virtual environment yang sudah ada dari root project:

```powershell
.\ai-env\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Jika PowerShell memblokir aktivasi, gunakan Command Prompt:

```bat
ai-env\Scripts\activate.bat
```

## 4. Jalankan pipeline dari root project

Pastikan terminal berada di folder yang berisi folder `ai_engine` dan file `requirements.txt`.

```powershell
python -m ai_engine.generate_sample_data
python -m ai_engine.preprocess
python -m ai_engine.train_model
python -m ai_engine.predictor
```

Hasil yang diharapkan:

- `ai_engine/data/testing/baseline_normal.csv`
- `ai_engine/data/testing/test_telemetry.csv`
- `ai_engine/data/processed/baseline_features.csv`
- `ai_engine/saved_models/isolation_forest.joblib`
- `ai_engine/reports/predictions.csv`

## 5. Format input telemetry versi awal

Kolom wajib:

- `device_id`: ID perangkat.
- `timestamp`: waktu pengambilan data.
- `cpu_percent`, `ram_percent`, `disk_percent`: angka 0 sampai 100.
- `network_rx_bytes_total`, `network_tx_bytes_total`: counter byte kumulatif per perangkat, bukan nilai kecepatan sesaat.
- `new_ports_count`: jumlah port baru yang terdeteksi pada interval tersebut.

`open_ports_count` boleh disertakan sebagai kolom tambahan, tetapi belum menjadi fitur model pada versi ini.

Model menggunakan fitur:

- `cpu_percent`
- `ram_percent`
- `disk_percent`
- `rx_kbps`
- `tx_kbps`
- `new_ports_count`

Jika Agent Nabil mengirim nama kolom atau satuan yang berbeda, buat penyesuaian adapter setelah kontrak JSON disepakati. Jangan mengganti nama/arti satuan secara asal.

## 6. Membaca output

- `status`: NORMAL atau ANOMALI berdasarkan keputusan Isolation Forest.
- `anomaly_score`: skor relatif model; nilai lebih tinggi berarti lebih menyimpang. Ini bukan persen dan bukan probabilitas.
- `recommendation`: petunjuk pemeriksaan awal berdasarkan perbandingan dengan persentil ke-99 baseline training.
- `known_label`: label simulasi (0 normal, 1 anomali), bila tersedia.

Isolation Forest bersifat unsupervised. Baseline untuk training sebaiknya merepresentasikan kondisi normal. Jangan memasukkan contoh anomali ke baseline normal.

## 7. Catatan penting

- Semua CSV yang dibuat generator adalah data simulasi, bukan data OPD.
- Nilai precision/recall/F1 dari file simulasi tidak boleh disebut sebagai akurasi sistem di lingkungan nyata.
- `anomaly_score` berbeda dari Combined Risk Score. Penggabungan hasil AI dengan severity vulnerability scanner belum dibuat karena format hasil scanner dan bobot risiko perlu disepakati dengan Nabil/tim.
- Backup, API, autentikasi, UI, dan database tidak termasuk dalam starter AI Engine ini.
