# Instalasi RustFace

Panduan instalasi dari nol untuk server Linux x86_64. Semua perintah sudah diuji pada
Ubuntu 22.04 (glibc 2.35), Rust 1.100, tanpa GPU.

## 0. Prasyarat

| Kebutuhan | Keterangan |
|---|---|
| OS | Ubuntu 22.04 x86_64 (atau distro dengan **glibc >= 2.34**) |
| CPU | 2 core cukup, 4+ disarankan. Tanpa GPU (inference CPU) |
| RAM | ~500 MB terpakai; 2 GB minimum tersedia |
| Disk | ~3 GB (Rust target 1,5 GB + model 220 MB + ONNX Runtime 29 MB) |
| Akses | root / sudo, systemd |
| Port | 8001 (API + UI), 5433 (database, hanya localhost) |

Arsitektur: `rustface` (binary Rust) -> `pgrust` (database kompatibel PostgreSQL 18) ->
model ONNX di disk.

## 1. Siapkan user & direktori

Binary sengaja berjalan sebagai user non-root karena pgrust menolak jalan sebagai root.

```bash
useradd -r -m -d /opt/rustface -s /usr/sbin/nologin rustface
mkdir -p /opt/rustface/{models,lib,logs,data/uploads,data/pgdata,bin}
chown -R rustface:rustface /opt/rustface/data /opt/rustface/logs
chmod 700 /opt/rustface/data/pgdata
```

## 2. Pasang toolchain Rust

```bash
curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain stable
source "$HOME/.cargo/env"
rustc --version
```

Minimal Rust 1.80 untuk crate `ort 2.0.0-rc.15`.

## 3. Clone repo

```bash
# kalau /opt/rustface sudah dibuat di langkah 1, clone ke folder sementara lalu salin
git clone https://github.com/kumkumbalakum/rustface.git /tmp/rustface-src
cp -a /tmp/rustface-src/. /opt/rustface/
cd /opt/rustface
ls   # harus ada Cargo.toml, src/, web/, deploy/, config.example.toml
```

## 4. ONNX Runtime (wajib, versi >= 1.31)

Crate `ort 2.0.0-rc.15` menolak library di bawah 1.31, dan build bawaan (statis) butuh
glibc lebih baru dari 2.35. Karena itu pakai **shared library resmi** + fitur
`load-dynamic` (sudah diset di `Cargo.toml`).

```bash
cd /opt/rustface
curl -L -o /tmp/ort.tgz \
  https://github.com/microsoft/onnxruntime/releases/download/v1.31.1/onnxruntime-linux-x64-1.31.1.tgz
tar xzf /tmp/ort.tgz -C /tmp
cp -P /tmp/onnxruntime-linux-x64-1.31.1/lib/libonnxruntime.so* lib/
cp /tmp/onnxruntime-linux-x64-1.31.1/lib/libonnxruntime_providers_shared.so lib/ 2>/dev/null || true
ln -sf libonnxruntime.so.1.31.1 lib/libonnxruntime.so
ls -l lib/     # harus ada libonnxruntime.so -> libonnxruntime.so.1.31.1
```

## 5. Model ONNX

### Opsi A - YuNet + SFace (default, lisensi permissif, cepat)

Ini yang disarankan untuk produksi komersial.

```bash
cd /opt/rustface/models
curl -LO https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx
curl -LO https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx
chmod 644 *.onnx
du -sh .    # ~37 MB
```

### Opsi B - SCRFD + ArcFace (akurasi tertinggi, lisensi non-komersial)

Hanya jika `engine = "scrfd-arcface"`.

```bash
cd /tmp && curl -L -o buffalo_l.zip \
  https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip
mkdir -p /tmp/buffalo && unzip -o -q buffalo_l.zip -d /tmp/buffalo
cp /tmp/buffalo/det_10g.onnx /tmp/buffalo/w600k_r50.onnx /opt/rustface/models/
chmod 644 /opt/rustface/models/*.onnx
```

## 6. Database

### 6a. pgrust (default)

```bash
cd /opt/rustface
curl -L -o /tmp/pgrust.tar.gz https://pgrust.com/downloads/v0.4-beta/pgrust-0.4-beta-linux-x86_64.tar.gz
mkdir -p pgrust && tar xzf /tmp/pgrust.tar.gz -C pgrust --strip-components=1
pgrust/bin/postgres --version    # pgrust 0.4-beta (PostgreSQL 18.6 compatible)

# initdb sebagai user rustface (bukan root)
su -s /bin/sh rustface -c "/opt/rustface/pgrust/bin/initdb -D /opt/rustface/data/pgdata \
  -U rustface --auth-local=trust --auth-host=scram-sha-256 -E UTF8"

# arahkan ke port 5433 + localhost saja
cat >> data/pgdata/postgresql.conf <<'EOF'

# --- rustface ---
port = 5433
listen_addresses = '127.0.0.1'
unix_socket_directories = '/tmp'
max_connections = 60
timezone = 'Asia/Jakarta'
EOF
chown rustface:rustface data/pgdata/postgresql.conf
```

Buat unit systemd (tersedia di `deploy/`):

```bash
cp deploy/pgrust.service /etc/systemd/system/
systemctl daemon-reload && systemctl enable --now pgrust
sleep 4 && systemctl is-active pgrust    # active
```

Buat database + password role (password dipakai di config):

```bash
/opt/rustface/pgrust/bin/psql -h /tmp -p 5433 -U rustface -d postgres \
  -c "create database rustface owner rustface;"
/opt/rustface/pgrust/bin/psql -h /tmp -p 5433 -U rustface -d postgres \
  -c "alter role rustface with password 'GANTI_PASSWORD_HEX';"
```

Pakai password hex/acak tanpa karakter khusus supaya aman dipakai di URL DSN.
Generator: `head -c 24 /dev/urandom | od -An -tx1 | tr -d ' \n'`

### 6b. Alternatif: PostgreSQL 18 asli

Skema dibuat otomatis oleh aplikasi. Cukup siapkan database dan ganti `database_url`,
tidak ada perubahan kode:

```bash
sudo -u postgres psql -c "create role rustface login password 'GANTI_PASSWORD_HEX';"
sudo -u postgres psql -c "create database rustface owner rustface;"
```

Lalu di `config.toml`:
`database_url = "postgres://rustface:PASSWORD@127.0.0.1:5432/rustface"`

## 7. Konfigurasi

```bash
cd /opt/rustface
cp config.example.toml config.toml

# isi password DB + admin token
sed -i "s|CHANGE_ME@|$(head -c 24 /dev/urandom | od -An -tx1 | tr -d ' \n')@|" config.toml
sed -i "0,/admin_token = \"CHANGE_ME\"/s//admin_token = \"$(head -c 32 /dev/urandom | od -An -tx1 | tr -d ' \n')\"/" config.toml

chmod 600 config.toml
chown rustface:rustface config.toml
```

Nilai penting di `config.toml`:

| Key | Default | Fungsi |
|---|---|---|
| `listen` | `0.0.0.0:8001` | alamat API + UI |
| `database_url` | - | DSN PostgreSQL / pgrust |
| `admin_token` | - | login UI & admin API |
| `engine` | `yunet-sface` | atau `scrfd-arcface` |
| `match_threshold` | `0.4` | ambang cosine untuk recognize/verify |
| `yunet_threshold` | `0.85` | ambang deteksi YuNet |
| `det_threshold` | `0.5` | ambang deteksi SCRFD |
| `threads` | `2` | thread ONNX Runtime per model |

Jangan pernah commit `config.toml` - sudah masuk `.gitignore`.

## 8. Build

```bash
cd /opt/rustface
cargo build --release
ls -lh target/release/rustface
```

Cek model bisa dimuat sebelum masuk systemd:

```bash
./target/release/rustface check
# ok: YuNet + SFace dim=128
```

Uji cepat dengan gambar berwajah:

```bash
./target/release/rustface probe /path/foto.jpg
# engine=YuNet + SFace dim=128 image=512x512 faces=1
# face#0 score=0.9115 box=(210.7,186.0)-(354.0,390.7) ...

./target/release/rustface compare fotoA.jpg fotoB.jpg     # orang sama ~0.9
./target/release/rustface compare fotoA.jpg fotolain.jpg  # orang beda ~0.06

# simpan hasil alignment untuk inspeksi visual
./target/release/rustface align /path/foto.jpg /tmp/aligned.png
```

## 9. Jalankan sebagai service

```bash
cp deploy/rustface.service /etc/systemd/system/
systemctl daemon-reload
systemctl enable --now rustface
sleep 5
systemctl is-active rustface
tail -5 logs/rustface.log
# ... engine YuNet + SFace loaded, embedding dim 128
# ... rustface listening on http://0.0.0.0:8001
```

Unit ini sudah memuat `RF_CONFIG` dan `RF_ORT_LIB`, `Wants=pgrust.service` (jalan setelah
DB, tapi tetap hidup walau DB restart), dan log ke `logs/rustface.log`.

## 10. Verifikasi

```bash
# 1. status
curl -s localhost:8001/api/v1/status
# {"database":"up","dim":128,"engine":"YuNet + SFace","status":"OK",...}

# 2. ambil API key application "default" (dibuat otomatis saat start pertama)
TOKEN=$(grep '^admin_token' /opt/rustface/config.toml | cut -d'"' -f2)
curl -s -H "x-admin-token: $TOKEN" localhost:8001/app/api/state

# 3. enroll + recognize lewat API
KEY=<api_key dari langkah 2>
curl -s -X POST -H "x-api-key: $KEY" -H 'content-type: application/json' \
  -d '{"subject":"budi"}' localhost:8001/api/v1/recognition/subjects
curl -s -X POST -H "x-api-key: $KEY" -F "file=@/path/budi.jpg" \
  'localhost:8001/api/v1/recognition/faces?subject=budi'
curl -s -X POST -H "x-api-key: $KEY" -F "file=@/path/budi-lain.jpg" \
  localhost:8001/api/v1/recognition/recognize
# {"result":[{"box":{...},"faces":[{"similarity":0.9...,"subject":"budi"}]}]}
```

UI: buka `http://IP-SERVER:8001/`, tempel `admin_token`, klik **Connect**. Di sana bisa
kelola application, API key, subject, enroll foto, dan playground dengan overlay kotak
deteksi.

## 11. Buka akses (opsional)

Port 8001 tidak dibuka di firewall secara default. Pilih salah satu:

```bash
# akses langsung (API key & token lewat HTTP biasa - hanya untuk jaringan internal)
ufw allow 8001/tcp
```

Atau lebih aman, reverse proxy nginx + TLS:

```nginx
location / {
    proxy_pass http://127.0.0.1:8001;
    proxy_set_header Host $host;
    proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
    client_max_body_size 25m;
}
```

## 12. Operasional

### Ganti engine

Data lama aman - embedding diberi tag model, tidak akan tercampur.

```bash
sed -i 's/^engine = .*/engine = "scrfd-arcface"/' /opt/rustface/config.toml
systemctl restart rustface
curl -s localhost:8001/api/v1/status    # dim berubah 512
```

### Backup

pgrust tidak menyertakan `pg_dump`, jadi pakai salah satu:

```bash
# opsi 1: ekspor tabel
/opt/rustface/pgrust/bin/psql -h /tmp -p 5433 -U rustface -d rustface \
  -c "copy (select * from faces) to '/tmp/faces.csv' csv header"

# opsi 2: snapshot direktori (stop dulu agar konsisten)
systemctl stop rustface pgrust
tar czf /backup/rustface-db-$(date +%F).tgz -C /opt/rustface/data pgdata
systemctl start pgrust rustface
```

### Upgrade aplikasi

```bash
cd /opt/rustface && git pull && cargo build --release && systemctl restart rustface
```

## 13. Troubleshooting

| Gejala | Sebab & solusi |
|---|---|
| `rust-lld: error: undefined symbol: __isoc23_strtol` | ONNX Runtime statis dari crate butuh glibc >= 2.38. Pakai `features = ["load-dynamic"]` + `.so` resmi (langkah 4) |
| `ort ... expected version >= '1.31.x', but got '1.22.0'` | Versi `.so` terlalu tua. Unduh 1.31.1 |
| `Got invalid dimensions for input: index 2 Got 320 Expected 640` | Model YuNet statis 640. Kode membaca ukuran dari model otomatis; jangan paksa `yunet_input = [320,320]` |
| Terdeteksi ratusan wajah palsu | Skor YuNet sudah berupa probabilitas. Jangan tambahkan sigmoid lagi; pakai `yunet_threshold = 0.85` |
| Wajah sama tapi similarity acak ke orang lain | Alignment 5-titik / urutan channel salah. Gunakan kode repo ini (SCRFD & ArcFace wajib RGB, `(x-127.5)/128`) |
| `"database":"down"`, HTTP 503 | pgrust mati. `systemctl start pgrust`, app pulih sendiri tanpa restart |
| `no face detected` pada foto HP | Cek orientasi; versi ini sudah membaca tag EXIF. Kalau tetap gagal, pastikan wajah >= 60 px |
| `psql: fe_sendauth: no password supplied` | Koneksi TCP butuh password; pakai socket untuk administrasi (`-h /tmp`) |
| `.so` not found saat start | `RF_ORT_LIB` salah. Pastikan `lib/libonnxruntime.so` ada dan bisa dibaca user `rustface` |

## 14. API singkat

Autentikasi: header `x-api-key` (API key per application) atau query `api_key`.

```
GET    /api/v1/status
GET    /api/v1/recognition/subjects
POST   /api/v1/recognition/subjects            {"subject":"nama"}
DELETE /api/v1/recognition/subjects/{subject}
GET    /api/v1/recognition/faces?page=0&size=20
POST   /api/v1/recognition/faces?subject=nama  (multipart field: file)
DELETE /api/v1/recognition/faces?subject=nama
DELETE /api/v1/recognition/faces/{image_id}
POST   /api/v1/recognition/recognize?limit=&prediction_count=&det_prob_threshold=
POST   /api/v1/recognition/faces/{image_id}/verify
POST   /api/v1/detection/detect
```

Admin/UI (header `x-admin-token`), di antaranya:

```
GET    /app/api/state
POST   /app/api/apps                           {"name":"app"}
DELETE /app/api/apps/{id}
POST   /app/api/apps/{id}/rotate
GET    /app/api/apps/{id}/subjects
POST   /app/api/apps/{id}/subjects             {"subject":"nama"}
GET    /app/api/apps/{id}/faces
POST   /app/api/analyze?app={id}&mode=recognize
GET    /app/api/health
```

## 15. Lisensi model

- **YuNet + SFace** (OpenCV Zoo): lisensi permissif, aman untuk produk komersial.
- **SCRFD + ArcFace** (InsightFace buffalo_l): non-komersial / research only.
  Gunakan hanya untuk evaluasi internal atau bila Anda punya lisensi komersial.
