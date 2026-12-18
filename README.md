# RustFace

Layanan pengenalan wajah (face recognition) berbasis **Rust** sebagai pengganti
[CompreFace](https://github.com/exadel-inc/CompreFace). Satu binary, satu database,
tanpa Docker — cukup jalan sebagai dua service systemd.

API-nya **kompatibel dengan CompreFace API v1**, jadi aplikasi yang sudah memakai CompreFace
cukup mengganti base URL dan API key (bukan port 8000).

## Fitur

- **Deteksi + embedding wajah** dengan dua pilihan engine (bisa diganti lewat config):

  | Engine | Detektor | Embedder | Dimensi | Lisensi | Catatan |
  |---|---|---|---|---|---|
  | `yunet-sface` (default) | YuNet 2023mar | SFace 2021dec | 128 | permissif (OpenCV Zoo) | cepat, aman untuk komersial |
  | `scrfd-arcface` | SCRFD det_10g | ArcFace w600k_r50 | 512 | non-komersial (InsightFace buffalo_l) | akurasi lebih tinggi |

  Embedding diberi tag model, sehingga hasil dari dua engine tidak pernah tercampur.
- **CompreFace API v1**: subjects, faces (enroll/list/delete), recognize, verify, detect, status.
- **Autentikasi API key** per application (`x-api-key` atau query `api_key`).
- **Web UI + admin API** ter-embed di binary (`/`), untuk kelola application, API key,
  subject, dan playground uji foto langsung di browser.
- **Database kompatibel PostgreSQL** lewat `sqlx` (wire protocol), default memakai
  [pgrust](https://pgrust.com) v0.4-beta (kompatibel PostgreSQL 18, satu binary kecil).
  Pindah ke PostgreSQL asli cukup ganti `database_url`.
- **Tahan gangguan**: database mati → endpoint balas `503` cepat (bukan hang), dan service
  pulih otomatis saat database hidup lagi tanpa restart aplikasi.
- **Orientasi foto dihormati**: EXIF orientation (foto HP) dinormalisasi sebelum deteksi.
- Parameter CompreFace dihormati: `det_prob_threshold`, `limit`, `prediction_count`,
  `return_landmarks`.

## Arsitektur

```
client / aplikasi
      │  HTTP (x-api-key)
      ▼
┌──────────────────────────────┐
│ rustface  (Rust, axum)       │  :8001
│  ├─ API v1  /api/v1/*        │
│  ├─ Admin   /app/api/*       │
│  └─ UI      /               │
│  ├─ ONNX Runtime (CPU)       │
│  │    YuNet/SFace  atau      │
│  │    SCRFD/ArcFace          │
│  └─ sqlx (wire protocol)     │
└──────────────┬───────────────┘
               ▼
        pgrust / PostgreSQL     :5433 (localhost)
        tabel: apps, subjects, faces, embeddings
```

Model ONNX dan `libonnxruntime.so` dibaca dari disk saat start; tidak ada service AI terpisah.

## Mulai cepat

```bash
# 1. prasyarat: user + folder
useradd -r -m -d /opt/rustface -s /usr/sbin/nologin rustface
mkdir -p /opt/rustface/{models,lib,logs,data/uploads,data/pgdata,bin}
git clone https://github.com/kumkumbalakum/rustface.git /tmp/rf && cp -a /tmp/rf/. /opt/rustface/
cd /opt/rustface

# 2. ONNX Runtime >= 1.31 + model (lihat INSTALL.md langkah 4 & 5)
#    -> lib/libonnxruntime.so, models/*.onnx

# 3. config
cp config.example.toml config.toml && chmod 600 config.toml   # isi password DB + admin_token

# 4. build & jalankan
cargo build --release
cp deploy/*.service /etc/systemd/system/ && systemctl enable --now pgrust rustface

# 5. cek
curl -s localhost:8001/api/v1/status
```

Panduan lengkap dari nol (termasuk init database, model, systemd, backup, upgrade,
troubleshooting): **[INSTALL.md](INSTALL.md)**.

## Pemakaian API

```bash
KEY=<api-key-application>

# daftarkan subject
curl -H "x-api-key: $KEY" -H 'Content-Type: application/json' \
     -d '{"subject":"budi"}' localhost:8001/api/v1/recognition/subjects

# tambah wajah ke subject
curl -H "x-api-key: $KEY" -F "file=@budi.jpg" \
     'localhost:8001/api/v1/recognition/faces?subject=budi'

# kenali wajah
curl -H "x-api-key: $KEY" -F "file=@uji.jpg" \
     'localhost:8001/api/v1/recognition/recognize?limit=1&prediction_count=1'
```

Contoh balasan `recognize`:

```json
{"result":[{"box":{"probability":0.91,"x_min":210,"y_min":186,"x_max":354,"y_max":390},
  "faces":[{"similarity":0.9521,"subject":"budi"}]}]}
```

Endpoint yang tersedia:

```
GET    /api/v1/status
GET    /api/v1/recognition/subjects
POST   /api/v1/recognition/subjects
DELETE /api/v1/recognition/subjects/{subject}
GET    /api/v1/recognition/faces?page=&size=
POST   /api/v1/recognition/faces?subject=          (multipart: file)
DELETE /api/v1/recognition/faces/{image_id}
DELETE /api/v1/recognition/faces?subject=
POST   /api/v1/recognition/recognize
POST   /api/v1/recognition/faces/{image_id}/verify
POST   /api/v1/detection/detect
```

Admin API dan UI memakai header `x-admin-token`, daftarnya ada di [INSTALL.md §14](INSTALL.md#14-api-singkat).

## Konfigurasi

Semua di `config.toml` (contoh lengkap: [`config.example.toml`](config.example.toml)).

| Key | Default | Keterangan |
|---|---|---|
| `listen` | `0.0.0.0:8001` | alamat HTTP |
| `database_url` | `postgres://...@127.0.0.1:5433/rustface` | pgrust atau PostgreSQL asli |
| `admin_token` | — | token UI/admin, `openssl rand -hex 32` |
| `engine` | `yunet-sface` | `yunet-sface` atau `scrfd-arcface` |
| `match_threshold` | `0.4` | ambang cosine similarity recognize/verify |
| `det_threshold` | `0.5` | ambang deteksi SCRFD |
| `yunet_threshold` | `0.85` | ambang deteksi YuNet |
| `det_size` | `640` | ukuran input SCRFD |
| `threads` | `2` | thread per sesi ONNX |
| `upload_dir` / `models_dir` | `/opt/rustface/...` | lokasi file |

Ambang bersifat per-engine: nilai `0.4` tidak setara antara SFace dan ArcFace,
kalibrasi ulang bila mengganti engine.

## Performa terukur

Uji pada CPU 6 core tanpa GPU, gambar 512×512 dengan 1 wajah:

| Metrik | Nilai |
|---|---|
| Latency `recognize` | ±99 ms |
| RSS `rustface` | ±132 MB |
| RSS `pgrust` | ±21 MB |
| Similarity orang sama | 0.906 – 0.982 |
| Similarity orang berbeda | ±0.060 |

## Struktur repo

```
src/api.rs             handler API v1 + admin/UI, auth, analyze()
src/engine/            pipeline, yunet, scrfd, ops (resize, NMS, align, cosine)
src/db.rs              schema + query (apps, subjects, faces, embeddings)
src/imaging.rs         decode gambar + EXIF orientation
src/main.rs            router, subcommand probe/compare/align/check
web/index.html         UI satu halaman (ter-embed di binary)
deploy/*.service       unit systemd pgrust + rustface
INSTALL.md             panduan instalasi lengkap
```

## Kebutuhan

- Linux x86_64, **glibc >= 2.34** (diuji di Ubuntu 22.04)
- Rust >= 1.80
- ONNX Runtime **>= 1.31** (shared library, `RF_ORT_LIB`)
- Tanpa GPU; 2 core / 2 GB RAM cukup

## Lisensi

- **Kode**: belum ditentukan (belum ada file `LICENSE` di repo ini).
- **Model**: YuNet + SFace lisensi permissif; SCRFD + ArcFace (buffalo_l) **non-komersial** —
  pakai hanya untuk evaluasi internal kecuali Anda punya lisensi komersial dari InsightFace.
  Detail: [INSTALL.md §15](INSTALL.md#15-lisensi-model).
