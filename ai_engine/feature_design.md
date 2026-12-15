# Rancangan Fitur AI Engine - Versi Awal

## Tujuan

Mendeteksi pola penggunaan sumber daya dan perubahan port perangkat yang menyimpang dari baseline normal menggunakan Isolation Forest.

## Fitur model

| Fitur | Arti | Sumber yang diharapkan | Satuan |
|---|---|---|---|
| `cpu_percent` | Penggunaan CPU | Agent | Persen (0-100) |
| `ram_percent` | Penggunaan RAM | Agent | Persen (0-100) |
| `disk_percent` | Penggunaan disk | Agent | Persen (0-100) |
| `rx_kbps` | Laju data masuk | Dihitung dari selisih counter RX | KB/s |
| `tx_kbps` | Laju data keluar | Dihitung dari selisih counter TX | KB/s |
| `new_ports_count` | Jumlah port baru pada interval pengamatan | Agent/scanner/backend | Jumlah port |

`device_id` dan `timestamp` adalah metadata untuk mengelompokkan data dan menghitung perubahan counter; keduanya tidak menjadi fitur model.

## Kontrak input CSV sementara

Kolom wajib:

```text
device_id,timestamp,cpu_percent,ram_percent,disk_percent,
network_rx_bytes_total,network_tx_bytes_total,new_ports_count
```

- `network_rx_bytes_total` dan `network_tx_bytes_total` adalah counter kumulatif dalam byte. Jika Agent mengirim throughput langsung, preprocessing harus disesuaikan sebelum integrasi.
- `new_ports_count` harus merepresentasikan jumlah port yang baru terlihat dibanding interval sebelumnya, bukan seluruh port yang sedang terbuka.
- `open_ports_count` boleh dikirim sebagai informasi tambahan, tetapi tidak dipakai model versi awal.

## Training dan pengujian

- `baseline_normal.csv` hanya berisi contoh kondisi normal dan dipakai untuk melatih model.
- `test_telemetry.csv` berisi data simulasi normal dan anomali dengan `known_label` (0=normal, 1=anomali) untuk memeriksa pipeline.
- Label pengujian tidak dipakai sebagai fitur model.
- Hasil pengujian simulasi tidak boleh dianggap sebagai performa pada jaringan OPD.

## Batasan versi awal

- Belum menerima JSON melalui API.
- Belum membaca hasil vulnerability scanner.
- Belum menghitung Combined Risk Score.
- Rekomendasi pemeriksaan menggunakan perbandingan dengan persentil ke-99 baseline, sehingga masih perlu dikalibrasi bersama tim dan data operasional.
- Belum ada model per jenis perangkat; baseline awal dianggap sebagai satu kumpulan kondisi normal.
