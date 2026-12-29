#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Tes generate.py tanpa access key asli, pakai server TensorArt OpenAPI tiruan (localhost).

Jalankan:  python tests/test_mock.py

Yang diuji (endpoint ditiru: account/balance, tool/list, task/quote, task, task/query):
  - dry-run tanpa key & tanpa server
  - tanpa key -> pesan jelas
  - --check (saldo + tool ada di tool/list)
  - --tools / --tool-info
  - --estimate (task/quote)
  - run penuh: quote -> task (confirmedQuote) -> task/query -> unduh gambar -> out/tasks.json
  - resume: jalan kedua tidak mengirim ulang prompt yang sudah sukses
  - --max-credits: berhenti mengirim kalau batas kredit tercapai
"""
import json
import os
import stat
import subprocess
import sys
import tempfile
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GEN = ROOT / "generate.py"

# JPEG minimal (cukup untuk deteksi ekstensi .jpg)
JPEG = b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00\xff\xd9"
KEY = "ak_tensor_test123"
TOOLS = [
    {
        "name": "community_text2image",
        "description": "Community checkpoint text to image",
        "estimatedCost": 3.5,
        "inputs": [
            {"name": "prompt", "type": "STRING"},
            {"name": "checkpointModelId", "type": "STRING"},
            {"name": "options", "type": "OBJECT"},
        ],
        "outputs": [{"type": "FILE", "format": "image"}],
    },
    {"name": "text2image_krea_2", "description": "Krea 2 preset", "estimatedCost": 1.0},
]

STATE = {
    "next_task": 5000,
    "quotes": {},      # confirmation -> True
    "tasks": {},       # id -> {count, polls, prompt}
    "created": [],     # payload task yang diterima
    "quote_calls": 0,
    "keys_seen": [],
}


class Handler(BaseHTTPRequestHandler):
    server_version = "MockOpenAPI/1.0"

    def log_message(self, fmt, *args):
        pass

    def _send(self, code, obj=None, raw=None, ctype="application/json"):
        body = raw if raw is not None else json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = urllib.parse.urlparse(self.path).path
        if path.startswith("/img/"):
            return self._send(200, raw=JPEG, ctype="image/jpeg")
        return self._send(404, {"code": 404, "message": "not found"})

    def do_POST(self):
        path = urllib.parse.urlparse(self.path).path
        length = int(self.headers.get("Content-Length", "0") or 0)
        raw = self.rfile.read(length) if length else b"{}"
        try:
            body = json.loads(raw.decode("utf-8"))
        except Exception:
            return self._send(400, {"code": 400, "message": "invalid json"})
        key = self.headers.get("Echo-Access-Key", "")
        STATE["keys_seen"].append(key)
        if key != KEY:
            return self._send(401, {"code": 401, "message": "invalid access key"})
        if not path.startswith("/openworks/v1/"):
            return self._send(404, {"code": 404, "message": "not found"})
        ep = path[len("/openworks/v1/"):]

        if ep == "account/balance":
            return self._send(200, {"code": 0, "data": {
                "totalAvailableCredits": 100.5, "dailyCredits": 50, "dailyResetAt": 0,
                "purchasedCredits": 40, "activityCredits": 10.5}})

        if ep == "tool/list":
            return self._send(200, {"code": 0, "data": {"tools": TOOLS}})

        if ep == "task/quote":
            STATE["quote_calls"] += 1
            inputs = body.get("inputs")
            tool = body.get("toolName")
            if tool != "community_text2image" or not isinstance(inputs, list) or len(inputs) < 2:
                return self._send(200, {"code": 400, "message": "tool/inputs tidak valid"})
            if inputs[0].get("type") != "STRING" or not inputs[0].get("value"):
                return self._send(200, {"code": 400, "message": "prompt kosong"})
            ckpt = inputs[1].get("value")
            if not str(ckpt).isdigit():
                return self._send(200, {"code": 400, "message": "checkpointModelId harus angka"})
            conf = f"conf-{STATE['quote_calls']}"
            STATE["quotes"][conf] = True
            opts = (inputs[2].get("value") if len(inputs) > 2 else {}) or {}
            return self._send(200, {"code": 0, "data": {
                "credits": 3.5,
                "confirmation": conf,
                "imageDetail": {
                    "checkpoint": {"modelId": ckpt},
                    "width": opts.get("width"), "height": opts.get("height"),
                    "steps": opts.get("steps"), "cfgScale": opts.get("cfgScale"),
                    "sampler": opts.get("sampler"), "scheduler": opts.get("scheduler"),
                    "loras": opts.get("loras") or [],
                },
            }})

        if ep == "task":
            tool = body.get("toolName")
            inputs = body.get("inputs")
            conf = body.get("confirmedQuote")
            if tool != "community_text2image" or not isinstance(inputs, list):
                return self._send(200, {"code": 400, "message": "tool/inputs tidak valid"})
            if not conf or conf not in STATE["quotes"]:
                return self._send(200, {"code": 400, "message": "community_text2image wajib pakai confirmedQuote dari task/quote"})
            STATE["quotes"].pop(conf, None)  # sekali pakai
            tid = str(STATE["next_task"])
            STATE["next_task"] += 1
            STATE["tasks"][tid] = {"prompt": inputs[0].get("value"), "opts": inputs[2].get("value") if len(inputs) > 2 else {}, "polls": 0}
            STATE["created"].append(body)
            return self._send(200, {"code": 0, "data": {"task": {"id": tid, "status": "WAITING"}}})

        if ep == "task/query":
            ids = body.get("taskIds") or []
            out = []
            for tid in ids:
                t = STATE["tasks"].get(str(tid))
                if not t:
                    continue
                t["polls"] += 1
                if t["polls"] < 2:
                    out.append({"id": str(tid), "status": "PROCESSING"})
                else:
                    out.append({
                        "id": str(tid), "status": "FINISH", "credits": 3.5,
                        "outputs": [{"type": "STRING", "value": f"http://127.0.0.1:{self.server.server_port}/img/{tid}.jpg"}],
                    })
            return self._send(200, {"code": 0, "data": {"tasks": out}})

        return self._send(404, {"code": 404, "message": "not found"})


def run(args, env_extra=None):
    env = os.environ.copy()
    for k in ("TENSORART_ACCESS_KEY", "TENSORART_API_BASE"):
        env.pop(k, None)
    if env_extra:
        env.update(env_extra)
    return subprocess.run(
        [sys.executable, str(GEN)] + args,
        capture_output=True, text=True, env=env, cwd=str(ROOT), timeout=120,
    )


def expect(cond, msg):
    if not cond:
        print("FAIL:", msg)
        sys.exit(1)
    print("PASS:", msg)


def main():
    # Pastikan tidak memakai ~/.tensor_access_key asli (kalau ada) selama tes
    real_home = os.path.expanduser("~/.tensor_access_key")
    has_real = os.path.exists(real_home)
    if has_real:
        print("CATATAN: ~/.tensor_access_key ada; tes memakai --key / env jadi tidak tersentuh.")

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{port}/openworks/v1"

    tmp = Path(tempfile.mkdtemp(prefix="ta_openapi_mock_"))
    prompts = tmp / "prompts.txt"
    prompts.write_text("1. prompt satu\n2. prompt dua\n3. prompt tiga\n", encoding="utf-8")
    cfg = tmp / "config.json"
    cfg.write_text(json.dumps({
        "tool": "community_text2image",
        "checkpointModelId": "880925362073133739",
        "checkpointModelFileId": "",
        "variants": 1,
        "useQuote": True,
        "options": {
            "width": 832, "height": 1536, "steps": 10, "cfgScale": 1,
            "sampler": "euler", "scheduler": "beta", "negativePrompt": "", "seed": -1,
            "loras": [{"modelId": "915468323745963917", "weight": 0.6}],
        },
    }), encoding="utf-8")
    out = tmp / "out"
    key_env = {"TENSORART_ACCESS_KEY": KEY, "TENSORART_API_BASE": base}

    # 1. dry-run tanpa key & tanpa server
    p = run(["--file", str(prompts), "--config", str(cfg), "--dry-run", "--limit", "2", "--base", "http://127.0.0.1:1/openworks/v1"])
    expect(p.returncode == 0 and '"toolName": "community_text2image"' in p.stdout and '"confirmedQuote"' not in p.stdout,
           "dry-run jalan tanpa key, payload berisi toolName + inputs")
    expect('"modelId": "915468323745963917"' in p.stdout and '"weight": 0.6' in p.stdout and '"width": 832' in p.stdout,
           "dry-run menyusun options: LoRA + ukuran + sampler/scheduler")
    expect('"value": "880925362073133739"' in p.stdout and '"value": "prompt satu"' in p.stdout,
           "dry-run meneruskan prompt dan checkpointModelId sebagai STRING")

    # 2. dry-run config placeholder memberi peringatan tapi tetap cetak payload
    cfg_ph = tmp / "config_ph.json"
    cfg_ph.write_text((ROOT / "config.api.example.json").read_text(encoding="utf-8"), encoding="utf-8")
    p = run(["--file", str(prompts), "--config", str(cfg_ph), "--dry-run"])
    expect(p.returncode == 0 and "[perlu diisi] checkpointModelId kosong" in p.stdout,
           "dry-run menandai config contoh yang masih placeholder")

    # 3. tanpa key -> error jelas (pakai HOME sementara supaya ~/.tensor_access_key asli tidak terbaca)
    fake_home = tmp / "home"
    fake_home.mkdir()
    p = run(["--file", str(prompts), "--config", str(cfg), "--base", base],
            env_extra={"HOME": str(fake_home), "USERPROFILE": str(fake_home)})
    expect(p.returncode != 0 and "tensor.art/settings/access-key" in (p.stdout + p.stderr) and "ak_tensor_" in (p.stdout + p.stderr),
           "tanpa key ditolak dengan pesan + link ambil key")

    # 4. --check
    p = run(["--file", str(prompts), "--config", str(cfg), "--base", base, "--check"], env_extra=key_env)
    expect(p.returncode == 0 and "total 100.50 kredit" in p.stdout and "community_text2image OK" in p.stdout,
           "--check membaca saldo & menemukan tool di tool/list")
    expect(KEY not in p.stdout and KEY not in p.stderr, "access key tidak ikut tercetak")

    # 5. --tools / --tool-info
    p = run(["--file", str(prompts), "--config", str(cfg), "--base", base, "--tools"], env_extra=key_env)
    expect(p.returncode == 0 and "community_text2image *" in p.stdout and "text2image_krea_2" in p.stdout,
           "--tools menampilkan daftar tool + tanda tool aktif")
    p = run(["--file", str(prompts), "--config", str(cfg), "--base", base, "--tool-info", "text2image_krea_2"], env_extra=key_env)
    expect(p.returncode == 0 and '"name": "text2image_krea_2"' in p.stdout, "--tool-info mencetak definisi tool")
    p = run(["--file", str(prompts), "--config", str(cfg), "--base", base, "--tool-info", "ngawur"], env_extra=key_env)
    expect(p.returncode == 1 and "tidak ada" in p.stdout, "--tool-info gagal rapi untuk nama tool salah")

    # 6. --estimate
    p = run(["--file", str(prompts), "--config", str(cfg), "--base", base, "--estimate"], env_extra=key_env)
    expect(p.returncode == 0 and "3.5 kredit per task" in p.stdout and "10.50 kredit" in p.stdout,
           "--estimate menampilkan kredit per task dan total (lewat task/quote)")
    expect(STATE["quote_calls"] == 1 and not STATE["created"], "estimate hanya quote, tidak membuat task")

    # 7. run penuh
    p = run(["--file", str(prompts), "--config", str(cfg), "--base", base, "--out", str(out),
             "--concurrency", "2", "--poll", "0.05"], env_extra=key_env)
    expect(p.returncode == 0 and "Selesai: 3/3 tugas sukses" in p.stdout, "run penuh: 3/3 tugas sukses")
    expect(len(STATE["created"]) == 3 and all(b.get("confirmedQuote") for b in STATE["created"]),
           "3 task dibuat, semua membawa confirmedQuote dari task/quote")
    first = STATE["created"][0]
    expect(first["toolName"] == "community_text2image" and first["inputs"][0] == {"type": "STRING", "value": "prompt satu"}
           and first["inputs"][1]["value"] == "880925362073133739",
           "payload task sesuai urutan input tool (prompt, checkpointModelId, options)")
    state = json.loads((out / "tasks.json").read_text(encoding="utf-8"))["prompts"]
    expect(all(state[str(n)]["status"] == "SUCCESS" and state[str(n)]["files"] == [f"prompt_{n:04d}_1.jpg"] for n in (1, 2, 3)),
           "tasks.json mencatat 3 sukses + nama file")
    files = sorted(f.name for f in out.glob("prompt_*.jpg"))
    expect(files == ["prompt_0001_1.jpg", "prompt_0002_1.jpg", "prompt_0003_1.jpg"], "3 gambar .jpg terunduh")
    expect((out / "prompt_0001_1.jpg").read_bytes().startswith(b"\xff\xd8\xff"), "isi gambar tersimpan benar")
    expect(all(k == KEY for k in STATE["keys_seen"]) and STATE["keys_seen"], "semua request memakai header Echo-Access-Key")

    # 8. resume: run lagi tidak mengirim task baru
    before, qbefore = len(STATE["created"]), STATE["quote_calls"]
    p = run(["--file", str(prompts), "--config", str(cfg), "--base", base, "--out", str(out), "--poll", "0.05"], env_extra=key_env)
    expect(p.returncode == 0 and "sudah selesai: 3, akan dikirim: 0" in p.stdout
           and len(STATE["created"]) == before and STATE["quote_calls"] == qbefore,
           "resume melewati prompt sukses (tanpa quote/task baru)")

    # 9. --max-credits: hanya 1 task terkirim (3.5), sisanya belum
    out2 = tmp / "out2"
    p = run(["--file", str(prompts), "--config", str(cfg), "--base", base, "--out", str(out2),
             "--poll", "0.05", "--max-credits", "5"], env_extra=key_env)
    st2 = json.loads((out2 / "tasks.json").read_text(encoding="utf-8"))["prompts"]
    expect(p.returncode == 2 and "Batas --max-credits 5" in p.stdout and list(st2.keys()) == ["1"]
           and st2["1"]["status"] == "SUCCESS",
           "--max-credits menghentikan pengiriman setelah batas kredit")

    # 10. key salah -> error jelas
    p = run(["--file", str(prompts), "--config", str(cfg), "--base", base, "--check"], env_extra={"TENSORART_ACCESS_KEY": "ak_tensor_salah", "TENSORART_API_BASE": base})
    expect(p.returncode == 1 and "HTTP 401" in p.stdout, "key salah -> --check gagal dengan HTTP 401")

    srv.shutdown()
    print("\nSEMUA TES LULUS (server tiruan berhenti).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
