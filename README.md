# TensorArt Fast Generate by Rekty — Versi Resmi (Access Key OpenAPI)

Alat CLI untuk generate massal di **Tensor.Art** memakai **Access Key resmi** (TensorArt OpenAPI). Tanpa browser, tanpa sesi login. Cukup Python 3 (tanpa `pip install`).

- Alur: `task/quote` (kredit + confirmation, 0 kredit) → `task` (dengan `confirmedQuote`) → poll `task/query` sampai `FINISH` → unduh gambar → catat di `out/tasks.json`.
- Base URL: `https://openapi.tensor.art/openworks/v1` (otomatis dari prefix key; `ak_tensor_` TensorArt, `ak_tensorhub_` TensorHub, `ak_tusi_` Tusi). Header: `Echo-Access-Key`.
- Kredit yang dipakai = kredit akun Tensor.Art kamu (sama dengan saldo di situs). Task yang dibuat muncul di tab **Tasks** situs Tensor.Art (`workspaceType: "SKILL"`).

> Versi loop browser (paste prompt → klik Generate) adalah versi personal terpisah (repo private), tidak ada di repo ini.

Isi repo:

```
generate.py                  script utama (Access Key OpenAPI)
config.api.example.json      contoh setting model/LoRA (salin jadi config.api.json)
.env.example                 contoh file access key (salin jadi .env)
tests/test_mock.py           tes dengan server OpenAPI tiruan (tanpa key asli)
README.md                    panduan ini
```

---

## Langkah 1 — Ambil Access Key

1. Buka **https://tensor.art/settings/access-key** (login dulu).
2. Buat / copy **Access Key** di halaman itu. Key TensorArt diawali `ak_tensor_`.
3. Salin file contoh lalu isi key-nya:
   ```bash
   cp .env.example .env
   ```
   Buka `.env`, isi:
   ```
   TENSORART_ACCESS_KEY=ak_tensor_...
   ```
   Alternatif: simpan key di file `~/.tensor_access_key` (satu baris key saja). `.env` sudah ada di `.gitignore`; jangan dibagikan atau di-commit.

## Langkah 2 — Ambil model ID (checkpoint dan LoRA)

1. Buka halaman model checkpoint di `https://tensor.art/models/...` (login dulu).
2. Angka di address bar = **checkpointModelId**. Contoh: `https://tensor.art/models/1027906253260603805` → `1027906253260603805` (KREA ANGEL / by Rekty V2).
3. LoRA juga berupa model: buka halaman LoRA-nya, angka di alamat = **modelId LoRA**.
4. Salin config contoh, lalu isi:
   ```bash
   cp config.api.example.json config.api.json
   ```
   Isi `config.api.json`:
   ```json
   {
     "tool": "community_text2image",
     "checkpointModelId": "<model ID checkpoint>",
     "checkpointModelFileId": "",
     "variants": 1,
     "useQuote": true,
     "options": {
       "width": 832,
       "height": 1536,
       "steps": 10,
       "cfgScale": 1,
       "sampler": "euler",
       "scheduler": "beta",
       "negativePrompt": "",
       "seed": -1,
       "loras": [ { "modelId": "<model ID LoRA>", "weight": 0.6 } ]
     }
   }
   ```
   - `tool`: `community_text2image` = text-to-image pakai checkpoint komunitas + LoRA (quote wajib; script mengurus quote + `confirmedQuote` otomatis).
   - `variants`: jumlah task (gambar) per prompt, 1–4. Contoh: `variants: 4` ≈ 4 gambar per prompt (biaya ≈ 4 × 0.98 = 3.92 kredit untuk setting contoh).
   - `width`/`height`: 64–4096, kelipatan 8. `steps`: 1–60. `cfgScale`: 1–30. `loras`: maks 6, `weight` -2..2; kosongkan `[]` kalau tanpa LoRA.
   - `sampler`/`scheduler`: contoh `euler`/`beta` (sudah dicek lewat quote untuk KREA_2). Nama yang valid mengikuti keluarga model dan divalidasi server saat quote; kalau salah, pesan error quote akan muncul.

Lihat tool lain, detail input satu tool, dan saldo:

```bash
python generate.py --check
python generate.py --tools
python generate.py --tool-info community_text2image
```

## Langkah 3 — Cek, quote, lalu jalankan

```bash
python generate.py --check                          # saldo + cek tool di config (read-only, 0 kredit)
python generate.py --dry-run --limit 2              # lihat payload JSON contoh (tanpa key, tanpa request; tanpa file prompt pakai 1 prompt contoh)
python generate.py --file prompts.txt --estimate --limit 1   # quote kredit per task + detail model (0 kredit)
python generate.py --file prompts.txt --from 515 --to 614 --concurrency 2 --max-credits 50
```

Opsi run:

| Opsi | Arti |
|---|---|
| `--file FILE` | file prompt `.txt`, satu prompt per baris (`NNN. teks` atau polos). Wajib diisi kalau `prompts_glamour_1000.txt` tidak ada di folder (default mengarah ke file itu); `--check`, `--tools`, `--tool-info`, dan `--dry-run` tetap jalan tanpa file prompt |
| `--from N` / `--to N` (alias `--start` / `--end`) | batasi nomor prompt |
| `--limit N` | batasi jumlah prompt |
| `--concurrency N` | task aktif sekaligus 1–5 (default 2) |
| `--poll DETIK` | jeda cek status task (default 3) |
| `--timeout DETIK` | batas tunggu per task (default 900) |
| `--max-credits N` | batas total kredit dari quote; 0 = tanpa batas. Kalau tercapai, sisa prompt tidak dikirim |
| `--out FOLDER` | folder hasil (default `out/`) |
| `--no-resume` | abaikan `out/tasks.json`, kirim ulang semua |
| `--key`, `--base`, `--config` | timpa access key / base URL / file config |

Alur per prompt: `task/quote` → `task` → poll `task/query` → unduh `outputs[].value` ke folder `out/`. Hasil: `out/prompt_0001_1.jpg` (atau `prompt_0001_v1_1.jpg` kalau `variants` > 1) dan peta tugas `out/tasks.json` (taskId, status, quoteCredits, files). Kalau berhenti di tengah, jalankan perintah sama: prompt SUCCESS dilewati otomatis.

Catatan:

- Task `EXCEPTION` diulang sekali otomatis; kalau tetap gagal ditandai FAILED (nomornya dilaporkan di ringkasan akhir).
- URL gambar dari task bersifat sementara, jadi script langsung mengunduhnya.
- Retry otomatis dengan jeda kalau kena 429/5xx; kredit tidak cukup (HTTP 402) menghentikan pengiriman.
- Saldo yang terbaca = kredit akun Tensor.Art yang sama dengan situs.
- Endpoint situs (tidak dipakai script, hanya info verifikasi): daftar task halaman Tasks memakai `POST https://api.tensor.art/works/v1/works/tasks/query` dengan body `{size, cursor, workspaceTypes, mediaTypes, returnAllTask:true, isSortAsc:false, startedAt:"0", endedAt:"0"}`; task per ID: `POST /works/v1/works/mget_task` body `{"ids":["<taskId>"]}`. Query lama `{page, pageSize}` tidak menampilkan task SKILL.

### Task muncul di tab Tasks situs

Task yang dibuat `generate.py` **muncul di tab Tasks halaman Tensor.Art** (panel Workspace → tab `Tasks`), berdampingan dengan task dari browser:

- Task dari access key tercatat dengan `workspaceType: "SKILL"`; task dari browser `workspaceType: "SDWEBUI"`. Keduanya di daftar task akun yang sama.
- Tidak perlu langkah tambahan dari `generate.py`. Kalau task belum terlihat setelah run, buka tab **Tasks** lalu klik **Reload** (daftar situs di-cache beberapa menit). Kalau tetap tidak muncul, cek `taskId` di `out/tasks.json` lalu cari lewat `mget_task`.

## Tes tanpa key

```bash
python tests/test_mock.py
```

Server OpenAPI tiruan di localhost menguji: dry-run tanpa key, tanpa key ditolak, `--check`, `--tools`, `--tool-info`, `--estimate`, run penuh (quote → task → poll → unduh), resume, `--max-credits`, key salah. Semua lulus.

Status uji dengan access key asli:

- `--check` → saldo terbaca, tool `community_text2image` ada (est. 1.00).
- `--tools` → 36 tool tampil. `--tool-info community_text2image` → schema input lengkap.
- `--estimate` dengan checkpoint KREA ANGEL / by Rekty V2, 832×1536, 10 steps, cfg 1, euler/beta → `0.98 kredit per task`, `baseModelFamily KREA_2`, `defaultsSource explicit`.
- Run asli 1 prompt (#517, checkpoint KREA ANGEL V2 + LoRA KREA BEUTY / Hyper detail 0.3) → task `1083541604976881624` FINISH, gambar `prompt_0517_1.png` (832×1536 PNG) terunduh, kredit turun 0.98, dan task tampil di tab Tasks situs.
