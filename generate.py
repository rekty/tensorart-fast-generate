#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""TensorArt Fast Generate by Rekty - versi Access Key resmi TensorArt OpenAPI.

Access Key diambil dari https://tensor.art/settings/access-key (diawali ak_tensor_).
Key dikirim di header Echo-Access-Key ke:
  ak_tensor_    -> https://openapi.tensor.art/openworks/v1
  ak_tensorhub_ -> https://api.tensorhub.art/openworks/v1
  ak_tusi_      -> https://openapi.tusiart.cn/openworks/v1

Alur (default tool community_text2image, sesuai skill resmi Tensor-Art):
  POST task/quote  -> kredit + confirmation (0 kredit, read-only)
  POST task        -> buat task dengan confirmedQuote -> data.task.id
  POST task/query  -> poll sampai status FINISH -> outputs[].value (URL gambar)
  unduh gambar ke folder out/

Contoh:
  python generate.py --check
  python generate.py --tools
  python generate.py --dry-run --limit 2
  python generate.py --file prompts.txt --estimate --limit 1
  python generate.py --file prompts.txt --from 515 --to 614 --concurrency 2

Hanya butuh Python 3 (tanpa pip install). Tidak memakai sesi browser.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
import uuid
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PLACEHOLDER_PREFIX = "ISI_"
STATE_NAME = "tasks.json"
KEY_FILE = Path(os.path.expanduser("~/.tensor_access_key"))

API_HOSTS = [
    ("ak_tensorhub_", "https://api.tensorhub.art/openworks/v1"),
    ("ak_tusi_", "https://openapi.tusiart.cn/openworks/v1"),
    ("ak_tensor_", "https://openapi.tensor.art/openworks/v1"),
]
DEFAULT_BASE = "https://openapi.tensor.art/openworks/v1"
TERMINAL_FAIL = {"EXCEPTION", "CANCELED"}
TERMINAL_OK = "FINISH"


# --------------------------------------------------------------------------
# util
# --------------------------------------------------------------------------
def now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def load_dotenv(path: Path) -> None:
    """.env sederhana: KEY=VALUE, baris # diabaikan. Tidak menimpa env yang sudah ada."""
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        k, v = line.split("=", 1)
        k, v = k.strip(), v.strip()
        if len(v) >= 2 and v[0] == v[-1] and v[0] in "\"'":
            v = v[1:-1]
        if k and k not in os.environ:
            os.environ[k] = v


class ApiError(Exception):
    def __init__(self, message: str, status=None, code=None):
        super().__init__(message)
        self.status = status
        self.code = code


# --------------------------------------------------------------------------
# prompt & config
# --------------------------------------------------------------------------
def parse_prompts(text: str):
    """'1. teks' / '2) teks' / baris polos -> [{'n': int, 'text': str}]"""
    out = []
    for line in text.splitlines():
        t = line.strip()
        if not t or t.startswith("#"):
            continue
        m = re.match(r"^(\d+)[\.\)]\s+(.+)$", t)
        if m:
            out.append({"n": int(m.group(1)), "text": m.group(2).strip()})
        elif not re.match(r"^\d+[\.\)]$", t):
            out.append({"n": None, "text": t})
    if out and all(p["n"] is None for p in out):
        for i, p in enumerate(out, 1):
            p["n"] = i
    return out


def load_config(path: Path) -> dict:
    if not path.exists():
        raise SystemExit(
            f"[x] Config tidak ditemukan: {path}\n"
            f"    Salin config.api.example.json menjadi config.api.json lalu isi model ID."
        )
    try:
        cfg = json.loads(path.read_text(encoding="utf-8"))
    except Exception as e:
        raise SystemExit(f"[x] Config {path} tidak bisa dibaca: {e}")
    if not isinstance(cfg, dict):
        raise SystemExit(f"[x] Config {path} harus berupa objek JSON.")
    return cfg


def is_placeholder(v) -> bool:
    return v is None or str(v).strip() == "" or str(v).strip().startswith(PLACEHOLDER_PREFIX)


def validate_config(cfg: dict):
    errs = []
    if not cfg.get("tool"):
        errs.append("tool kosong -> isi \"community_text2image\" (atau tool lain dari --tools).")
    if is_placeholder(cfg.get("checkpointModelId")):
        errs.append("checkpointModelId kosong -> isi model ID checkpoint (angka di alamat tensor.art/models/<ID>).")
    opts = cfg.get("options") or {}
    if not isinstance(opts, dict):
        return errs + ["options harus berupa objek JSON."]
    try:
        w = int(opts.get("width", 0))
        h = int(opts.get("height", 0))
        for name, v in (("width", w), ("height", h)):
            if v < 64 or v > 4096 or v % 8 != 0:
                errs.append(f"options.{name} harus 64..4096 dan kelipatan 8 (sekarang {v}).")
    except Exception:
        errs.append("options.width/height harus angka.")
    try:
        steps = int(opts.get("steps", 0))
        if not 1 <= steps <= 60:
            errs.append(f"options.steps harus 1..60 (sekarang {steps}).")
    except Exception:
        errs.append("options.steps harus angka 1..60.")
    try:
        if float(opts.get("cfgScale", 1)) > 30:
            errs.append("options.cfgScale maksimal 30.")
    except Exception:
        errs.append("options.cfgScale harus angka.")
    loras = opts.get("loras") or []
    if not isinstance(loras, list):
        errs.append("options.loras harus array.")
        loras = []
    if len(loras) > 6:
        errs.append("options.loras maksimal 6 item.")
    for i, l in enumerate(loras):
        if not isinstance(l, dict) or is_placeholder(l.get("modelId")):
            errs.append(f"options.loras[{i}].modelId kosong -> isi model ID LoRA atau hapus item ini.")
            continue
        try:
            if not -2 <= float(l.get("weight", 1.0)) <= 2:
                errs.append(f"options.loras[{i}].weight harus -2..2.")
        except Exception:
            errs.append(f"options.loras[{i}].weight harus angka.")
    try:
        variants = int(cfg.get("variants", 1))
        if not 1 <= variants <= 4:
            errs.append(f"variants harus 1..4 (sekarang {variants}).")
    except Exception:
        errs.append("variants harus angka 1..4.")
    return errs


def build_options(cfg: dict) -> dict:
    """Ambil options yang diizinkan untuk community_text2image dari config."""
    raw = cfg.get("options") or {}
    opts = {
        "width": int(raw.get("width", 832)),
        "height": int(raw.get("height", 1536)),
        "steps": int(raw.get("steps", 10)),
        "cfgScale": float(raw.get("cfgScale", 1)),
    }
    if raw.get("sampler"):
        opts["sampler"] = str(raw["sampler"])
    if raw.get("scheduler"):
        opts["scheduler"] = str(raw["scheduler"])
    if raw.get("negativePrompt"):
        opts["negativePrompt"] = str(raw["negativePrompt"])
    if raw.get("seed") is not None:
        try:
            opts["seed"] = int(raw["seed"])
        except Exception:
            pass
    if raw.get("modelSamplingShift") is not None:
        try:
            opts["modelSamplingShift"] = float(raw["modelSamplingShift"])
        except Exception:
            pass
    if cfg.get("checkpointModelFileId"):
        opts["checkpointModelFileId"] = str(cfg["checkpointModelFileId"])
    loras = []
    for l in raw.get("loras") or []:
        if isinstance(l, dict) and l.get("modelId") and not is_placeholder(l.get("modelId")):
            loras.append({"modelId": str(l["modelId"]), "weight": float(l.get("weight", 1.0))})
    if loras:
        opts["loras"] = loras
    return opts


def build_inputs(prompt_text: str, cfg: dict, variant: int = 1) -> list:
    """Input berurutan sesuai definisi tool community_text2image:
    [prompt STRING, checkpointModelId STRING, options OBJECT]."""
    opts = build_options(cfg)
    if variant > 1 and opts.get("seed", -1) >= 0:
        opts["seed"] = opts["seed"] + variant - 1
    return [
        {"type": "STRING", "value": prompt_text},
        {"type": "STRING", "value": str(cfg.get("checkpointModelId", ""))},
        {"type": "OBJECT", "value": opts},
    ]


# --------------------------------------------------------------------------
# HTTP (TensorArt OpenAPI: POST JSON + header Echo-Access-Key)
# --------------------------------------------------------------------------
def resolve_base(key: str, override=None) -> str:
    if override:
        return str(override).strip().rstrip("/")
    for prefix, url in sorted(API_HOSTS, key=lambda x: -len(x[0])):
        if key.startswith(prefix):
            return url
    return DEFAULT_BASE


def api_post_raw(base: str, path: str, data: dict, key: str, timeout=60):
    url = f"{base.rstrip('/')}/{path.lstrip('/')}"
    body = json.dumps(data).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "TensorArtFastGenerate/2.0",
            "Echo-Access-Key": key,
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", "replace")
            return json.loads(raw) if raw.strip() else {}
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", "replace")
        msg = raw.strip()[:400] or str(e.reason)
        try:
            j = json.loads(raw)
            if isinstance(j, dict) and j.get("message"):
                msg = str(j.get("message"))
        except Exception:
            pass
        raise ApiError(f"HTTP {e.code}: {msg}", status=e.code) from None
    except urllib.error.URLError as e:
        raise ApiError(f"koneksi gagal: {e.reason}") from None
    except TimeoutError:
        raise ApiError("timeout") from None


def api_call(base: str, path: str, data: dict, key: str, tries=5, label="api", timeout=60) -> dict:
    """POST + retry untuk 429/5xx/koneksi. Lalu cek code == 0."""
    delay = 4.0
    resp = None
    for attempt in range(1, tries + 1):
        try:
            resp = api_post_raw(base, path, data, key, timeout=timeout)
            break
        except ApiError as e:
            retryable = e.status in (429, 500, 502, 503, 504) or e.status is None
            if not retryable or attempt == tries:
                raise
            print(f"  [{label}] {e} -> coba lagi dalam {delay:.0f}s ({attempt}/{tries})", flush=True)
            time.sleep(delay)
            delay = min(delay * 2, 30.0)
    if str(resp.get("code")) != "0":
        msg = resp.get("message") or json.dumps(resp)[:300]
        if resp.get("code") == 402 or "Insufficient credits" in str(msg):
            raise ApiError(f"kredit tidak cukup: {msg}", code=resp.get("code"))
        raise ApiError(f"gagal ({path}): {msg}", code=resp.get("code"))
    return resp.get("data") or {}


def sniff_ext(data: bytes) -> str:
    if data[:3] == b"\xff\xd8\xff":
        return ".jpg"
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return ".png"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return ".webp"
    return ".jpg"


def download_image(url: str, dest_dir: Path, base_name: str) -> Path:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = resp.read()
    if not data:
        raise ApiError("file gambar kosong")
    path = dest_dir / (base_name + sniff_ext(data))
    path.write_bytes(data)
    return path


# --------------------------------------------------------------------------
# key
# --------------------------------------------------------------------------
def need_key(args) -> str:
    key = (args.key or os.environ.get("TENSORART_ACCESS_KEY") or "").strip()
    if key and not key.startswith(PLACEHOLDER_PREFIX):
        return key
    if KEY_FILE.exists():
        k = KEY_FILE.read_text(encoding="utf-8", errors="replace").strip()
        if k and not k.startswith(PLACEHOLDER_PREFIX):
            return k
    raise SystemExit(
        "[x] Access key belum ada.\n"
        "    1) Buka https://tensor.art/settings/access-key lalu buat/copy Access Key (diawali ak_tensor_)\n"
        "    2) Salin .env.example menjadi .env lalu isi TENSORART_ACCESS_KEY=ak_tensor_...\n"
        "    (alternatif: simpan key di file ~/.tensor_access_key, atau set env TENSORART_ACCESS_KEY)"
    )


# --------------------------------------------------------------------------
# state (map prompt -> task, untuk resume)
# --------------------------------------------------------------------------
def load_state(path: Path) -> dict:
    if path.exists():
        try:
            st = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(st, dict) and isinstance(st.get("prompts"), dict):
                return st
        except Exception:
            print(f"  [peringatan] {path.name} rusak, mulai peta baru.")
    return {"prompts": {}}


def save_state(path: Path, state: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(state, indent=1, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


# --------------------------------------------------------------------------
# perintah
# --------------------------------------------------------------------------
def cmd_check(base: str, key: str, cfg: dict) -> int:
    ok = True
    print(f"Endpoint : {base}")
    try:
        bal = api_call(base, "account/balance", {}, key, label="balance")
        print(
            "Saldo    : total {:.2f} kredit (harian {:.2f}, beli {:.2f}, aktivitas {:.2f})".format(
                float(bal.get("totalAvailableCredits") or 0),
                float(bal.get("dailyCredits") or 0),
                float(bal.get("purchasedCredits") or 0),
                float(bal.get("activityCredits") or 0),
            )
        )
    except ApiError as e:
        ok = False
        print(f"Saldo    : GAGAL -> {e}")
    tool = str(cfg.get("tool", ""))
    try:
        tools = extract_tools(api_call(base, "tool/list", {}, key, label="tool/list"))
        found = next((t for t in tools if t.get("name") == tool), None)
        if not found:
            ok = False
            print(f"Tool     : {tool} -> TIDAK ADA di daftar tool. Jalankan --tools untuk melihat daftar.")
        else:
            cost = found.get("estimatedCost")
            desc = str(found.get("description") or "")[:140]
            print(f"Tool     : {tool} OK | estimatedCost {cost} | {desc}")
    except ApiError as e:
        ok = False
        print(f"Tool     : GAGAL cek daftar tool -> {e}")
    print("Cek selesai:", "semua OK." if ok else "ada yang gagal, cek pesan di atas.")
    return 0 if ok else 1


def extract_tools(data) -> list:
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        for k in ("tools", "list", "items"):
            if isinstance(data.get(k), list):
                return data[k]
    return []


def cmd_tools(base: str, key: str, cfg: dict, want: str = None) -> int:
    tools = extract_tools(api_call(base, "tool/list", {}, key, label="tool/list"))
    if want:
        found = next((t for t in tools if t.get("name") == want), None)
        if not found:
            print(f"[x] Tool '{want}' tidak ada. Daftar: " + ", ".join(sorted(str(t.get('name')) for t in tools)))
            return 1
        print(json.dumps(found, indent=2, ensure_ascii=False))
        return 0
    cur = str(cfg.get("tool", ""))
    for t in sorted(tools, key=lambda x: str(x.get("name"))):
        mark = " *" if t.get("name") == cur else ""
        print(f"{t.get('name')}{mark}  |  est. {t.get('estimatedCost')}  |  {str(t.get('description') or '')[:90]}")
    print(f"\n{len(tools)} tool. Tanda * = tool di config. Detail input satu tool: --tool-info <nama>")
    return 0


def cmd_dry_run(cfg: dict, errs, work) -> int:
    print("== DRY RUN (tidak ada request ke TensorArt, tidak butuh access key) ==")
    for e in errs:
        print(f"  [perlu diisi] {e}")
    if not work:
        print("[x] Tidak ada prompt terbaca.")
        return 1
    w = work[0]
    payload = {"toolName": cfg.get("tool", "community_text2image"), "inputs": build_inputs(w["text"], cfg, w["v"])}
    print(f"Tugas dipilih: {len(work)} (contoh #{w['n']}: {w['text'][:80]}...)")
    print("Payload POST task (setelah task/quote):")
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


def quote_once(base: str, key: str, cfg: dict, prompt_text: str, variant: int):
    inputs = build_inputs(prompt_text, cfg, variant)
    quote = api_call(base, "task/quote", {"toolName": cfg.get("tool", "community_text2image"), "inputs": inputs}, key, label="quote")
    credits = quote.get("credits")
    confirmation = quote.get("confirmation")
    if credits is None or not confirmation:
        raise ApiError(f"task/quote tidak lengkap: {json.dumps(quote)[:300]}")
    return quote


def cmd_estimate(base: str, key: str, cfg: dict, work) -> int:
    if not work:
        print("[x] Tidak ada prompt terbaca.")
        return 1
    try:
        quote = quote_once(base, key, cfg, work[0]["text"], work[0]["v"])
    except ApiError as e:
        print(f"[x] Quote gagal: {e}")
        return 1
    credits = float(quote.get("credits") or 0)
    print(f"Quote prompt #{work[0]['n']}: {credits} kredit per task (0 kredit untuk quote).")
    print(f"Untuk {len(work)} tugas: ±{credits * len(work):.2f} kredit.")
    for k in ("imageDetail", "detail"):
        if quote.get(k):
            print(f"{k}: " + json.dumps(quote[k], ensure_ascii=False)[:500])
            break
    return 0


def select_prompts(prompts, args):
    if args.start is not None:
        prompts = [p for p in prompts if p["n"] >= args.start]
    if args.end is not None:
        prompts = [p for p in prompts if p["n"] <= args.end]
    if args.limit:
        prompts = prompts[: args.limit]
    return prompts


def expand_work(prompts, cfg: dict):
    variants = max(1, min(4, int(cfg.get("variants", 1) or 1)))
    work = []
    for p in prompts:
        for v in range(1, variants + 1):
            key = str(p["n"]) if variants == 1 else f"{p['n']}#{v}"
            work.append({"key": key, "n": p["n"], "v": v, "text": p["text"]})
    return work


def task_urls(task: dict):
    urls = []
    for o in task.get("outputs") or []:
        if isinstance(o, dict):
            val = o.get("value")
            if isinstance(val, str) and val.startswith("http"):
                urls.append(val)
    return urls


def task_reason(task: dict) -> str:
    for k in ("failedReason", "errorMessage", "message", "reason", "error"):
        v = task.get(k)
        if v:
            return str(v)[:300]
    return str(task.get("status"))


def cmd_run(args, base: str, key: str, cfg: dict, work) -> int:
    out_dir: Path = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    state_path = out_dir / STATE_NAME
    state = load_state(state_path)
    jobs = state["prompts"]
    concurrency = max(1, min(5, int(args.concurrency)))
    tool = str(cfg.get("tool", "community_text2image"))
    use_quote = bool(cfg.get("useQuote", True))
    variants = max(1, min(4, int(cfg.get("variants", 1) or 1)))

    try:
        bal = api_call(base, "account/balance", {}, key, label="balance")
        print(f"Saldo tersedia: {bal.get('totalAvailableCredits')} kredit.")
    except ApiError as e:
        print(f"[!] Gagal cek saldo: {e}")

    if args.no_resume:
        pending = list(work)
        for w in work:
            jobs.pop(w["key"], None)
    else:
        pending = [w for w in work if jobs.get(w["key"], {}).get("status") != "SUCCESS"]

    total = len(work)
    print(f"Tugas dipilih: {total}, sudah selesai: {total - len(pending)}, akan dikirim: {len(pending)}.")
    print(f"Tool: {tool} | concurrency: {concurrency} task aktif | output: {out_dir}")
    active = []
    quoted_total = 0.0
    stop_new = False

    def mark_failed(item, reason):
        rec = jobs.setdefault(item["key"], {"n": item["n"], "variant": item["v"]})
        if rec.get("attempts", 1) < 2:
            print(f"[#{item['key']}] gagal ({reason}) -> kirim ulang sekali.", flush=True)
            rec["status"] = "RETRY"
            save_state(state_path, state)
            pending.insert(0, item)
        else:
            rec.update({"status": "FAILED", "error": reason, "finishedAt": now_iso()})
            save_state(state_path, state)
            print(f"[#{item['key']}] GAGAL: {reason}", flush=True)

    while (pending and not stop_new) or active:
        # --- kirim tugas baru: quote lalu create ---
        while pending and len(active) < concurrency and not stop_new:
            w = pending.pop(0)
            inputs = build_inputs(w["text"], cfg, w["v"])
            payload = {"toolName": tool, "inputs": inputs}
            try:
                credits = None
                if use_quote:
                    quote = quote_once(base, key, cfg, w["text"], w["v"])
                    credits = float(quote.get("credits") or 0)
                    if args.max_credits and quoted_total + credits > args.max_credits:
                        print(
                            f"[!] Batas --max-credits {args.max_credits} tercapai "
                            f"({quoted_total:.2f} + {credits:.2f}). Sisa {len(pending) + 1} tugas tidak dikirim."
                        )
                        stop_new = True
                        pending.insert(0, w)
                        break
                    payload["confirmedQuote"] = quote["confirmation"]
                rec = jobs.setdefault(w["key"], {"n": w["n"], "variant": w["v"]})
                rec["attempts"] = int(rec.get("attempts", 0)) + 1
                if credits is not None:
                    rec["quoteCredits"] = credits
                data = api_call(base, "task", payload, key, label=f"task #{w['key']}")
                task = data.get("task") or {}
                tid = str(task.get("id") or "")
                if not tid:
                    raise ApiError(f"respons tanpa task id: {str(data)[:200]}")
                if credits is not None:
                    quoted_total += credits
                rec.update({"taskId": tid, "status": "PROCESSING", "submittedAt": now_iso()})
                rec.pop("error", None)
                save_state(state_path, state)
                active.append({"key": w["key"], "n": w["n"], "v": w["v"], "taskId": tid, "item": w, "started": time.time()})
                q = f", quote {rec.get('quoteCredits')} kredit" if rec.get("quoteCredits") is not None else ""
                print(f"[#{w['key']}] terkirim -> task {tid}{q}", flush=True)
            except ApiError as e:
                if "kredit tidak cukup" in str(e):
                    print(f"[!] {e}", flush=True)
                    stop_new = True
                    pending.insert(0, w)
                    break
                rec = jobs.setdefault(w["key"], {"n": w["n"], "variant": w["v"]})
                rec["attempts"] = 2
                mark_failed(w, str(e))
            time.sleep(0.3)

        # --- poll semua task aktif (satu panggilan task/query) ---
        if active:
            for item in list(active):
                if time.time() - item["started"] > args.timeout:
                    active.remove(item)
                    mark_failed(item["item"], f"timeout > {args.timeout:.0f}s")
            ids = [a["taskId"] for a in active]
            if ids:
                try:
                    data = api_call(base, "task/query", {"taskIds": ids}, key, label="task/query")
                    by_id = {str(t.get("id")): t for t in (data.get("tasks") or []) if isinstance(t, dict)}
                except ApiError as e:
                    print(f"  poll error: {e}", flush=True)
                    by_id = {}
                for item in list(active):
                    task = by_id.get(item["taskId"])
                    if not task:
                        continue
                    st = str(task.get("status") or "").upper()
                    if st in TERMINAL_OK or st in TERMINAL_FAIL:
                        active.remove(item)
                        rec = jobs[str(item["key"])]
                        if st == TERMINAL_OK:
                            urls = task_urls(task)
                            files, errors = [], []
                            prefix = f"prompt_{item['n']:04d}" + (f"_v{item['v']}" if variants > 1 else "")
                            for idx, url in enumerate(urls, 1):
                                try:
                                    path = download_image(url, out_dir, f"{prefix}_{idx}")
                                    files.append(path.name)
                                except Exception as e:  # noqa: BLE001 - lanjut ke gambar lain
                                    errors.append(f"gambar {idx}: {e}")
                            rec.update({"status": "SUCCESS", "finishedAt": now_iso(), "files": files})
                            if task.get("credits") is not None:
                                rec["credits"] = task.get("credits")
                            if errors:
                                rec["downloadErrors"] = errors
                            save_state(state_path, state)
                            extra = f", {len(errors)} gambar gagal diunduh" if errors else ""
                            print(f"[#{item['key']}] SELESAI -> {len(files)} gambar{extra}", flush=True)
                        else:
                            mark_failed(item["item"], task_reason(task))
        if pending or active:
            time.sleep(max(0.05, float(args.poll)))

    done = [w for w in work if jobs.get(w["key"], {}).get("status") == "SUCCESS"]
    failed = [w["key"] for w in work if jobs.get(w["key"], {}).get("status") == "FAILED"]
    left = [w["key"] for w in work if w["key"] not in failed and jobs.get(w["key"], {}).get("status") != "SUCCESS"]
    used = sum(float(jobs[w["key"]].get("quoteCredits") or 0) for w in work if w["key"] in jobs)
    print("-" * 60)
    print(f"Selesai: {len(done)}/{total} tugas sukses | gagal: {len(failed)} {failed if failed else ''}")
    if left:
        print(f"Belum dikirim (batas kredit / dihentikan): {len(left)} {left[:10]}{'...' if len(left) > 10 else ''}")
    print(f"Total kredit dari quote: {quoted_total:.2f}")
    print(f"Gambar & peta tugas: {out_dir} (peta: {state_path.name})")
    return 0 if (not failed and not left) else 2


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------
def main(argv=None) -> int:
    load_dotenv(ROOT / ".env")
    default_cfg = ROOT / "config.api.json"
    if not default_cfg.exists():
        default_cfg = ROOT / "config.api.example.json"

    ap = argparse.ArgumentParser(
        description="TensorArt Fast Generate by Rekty - Access Key OpenAPI version",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--file", default=str(ROOT / "prompts_glamour_1000.txt"), help="file prompt .txt (satu prompt per baris); wajib untuk --estimate/run kalau prompts_glamour_1000.txt tidak ada")
    ap.add_argument("--config", default=str(default_cfg), help="file config JSON")
    ap.add_argument("--key", default=None, help="Access Key (default: env TENSORART_ACCESS_KEY / .env / ~/.tensor_access_key)")
    ap.add_argument("--base", default=None, help="override base URL OpenAPI (default: ikut prefix key)")
    ap.add_argument("--from", "--start", dest="start", type=int, default=None, help="mulai dari nomor prompt ini")
    ap.add_argument("--to", "--end", dest="end", type=int, default=None, help="sampai nomor prompt ini")
    ap.add_argument("--limit", type=int, default=0, help="batasi jumlah prompt")
    ap.add_argument("--concurrency", type=int, default=2, help="task aktif sekaligus 1..5 (default 2)")
    ap.add_argument("--poll", type=float, default=3.0, help="jeda poll status dalam detik (default 3)")
    ap.add_argument("--timeout", type=float, default=900.0, help="batas tunggu per task dalam detik")
    ap.add_argument("--max-credits", type=float, default=0.0, help="batas total kredit dari quote (0 = tanpa batas)")
    ap.add_argument("--out", default=str(ROOT / "out"), help="folder hasil gambar + tasks.json")
    ap.add_argument("--no-resume", action="store_true", help="abaikan tasks.json, kirim ulang semua prompt")
    ap.add_argument("--dry-run", action="store_true", help="tampilkan payload contoh, tanpa request & tanpa key")
    ap.add_argument("--check", action="store_true", help="cek access key, saldo, dan tool di config")
    ap.add_argument("--tools", action="store_true", help="tampilkan daftar tool OpenAPI (butuh key)")
    ap.add_argument("--tool-info", default=None, help="tampilkan definisi lengkap satu tool (butuh key)")
    ap.add_argument("--estimate", action="store_true", help="quote kredit untuk prompt terpilih (0 kredit)")
    args = ap.parse_args(argv)

    cfg_path = Path(args.config)
    cfg = load_config(cfg_path)

    prompt_path = Path(args.file)
    if not prompt_path.is_absolute():
        prompt_path = (Path.cwd() / prompt_path) if (Path.cwd() / prompt_path).exists() else (ROOT / prompt_path)
    info_only = args.check or args.tools or args.tool_info
    if not prompt_path.exists() and not info_only and not args.dry_run:
        print(f"[x] File prompt tidak ditemukan: {args.file}")
        print("    Buat file prompt .txt (satu prompt per baris) lalu jalankan dengan --file FILE.")
        return 1
    if prompt_path.exists():
        prompts = select_prompts(parse_prompts(prompt_path.read_text(encoding="utf-8", errors="replace")), args)
    elif args.dry_run:
        prompts = [{"num": 1, "text": "contoh prompt (isi --file untuk memakai prompt asli)"}]
        print(f"[i] File prompt {args.file} tidak ada; --dry-run memakai 1 prompt contoh.")
    else:
        prompts = []
    errs = validate_config(cfg)
    work = expand_work(prompts, cfg) if not errs else []

    if args.dry_run:
        if errs:
            # tetap tampilkan payload contoh walau config masih placeholder
            work = expand_work(prompts, cfg)
        return cmd_dry_run(cfg, errs, work)

    key = need_key(args)
    base = resolve_base(key, args.base)

    if args.tools:
        return cmd_tools(base, key, cfg)
    if args.tool_info:
        return cmd_tools(base, key, cfg, want=args.tool_info)
    if args.check:
        return cmd_check(base, key, cfg)

    if errs:
        print("[x] Config belum benar:")
        for e in errs:
            print("    -", e)
        return 1
    if not work:
        print("[x] Tidak ada prompt terbaca.")
        return 1
    if args.estimate:
        return cmd_estimate(base, key, cfg, work)
    return cmd_run(args, base, key, cfg, work)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\nDihentikan. Jalankan lagi tanpa --no-resume untuk lanjut dari tasks.json.")
        sys.exit(130)
