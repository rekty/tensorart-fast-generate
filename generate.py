#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""TensorArt Fast Generate by Rekty - official TensorArt OpenAPI Access Key version.

Get the Access Key from https://tensor.art/settings/access-key (starts with ak_tensor_).
The key is sent in the Echo-Access-Key header to:
  ak_tensor_    -> https://openapi.tensor.art/openworks/v1
  ak_tensorhub_ -> https://api.tensorhub.art/openworks/v1
  ak_tusi_      -> https://openapi.tusiart.cn/openworks/v1

Flow (default tool community_text2image, per the official Tensor-Art skill):
  POST task/quote  -> credits + confirmation (0 credits, read-only)
  POST task        -> create task with confirmedQuote -> data.task.id
  POST task/query  -> poll until status FINISH -> outputs[].value (image URLs)
  download images to the out/ folder

Examples:
  python generate.py --check
  python generate.py --tools
  python generate.py --dry-run --limit 2
  python generate.py --file prompts.txt --estimate --limit 1
  python generate.py --file prompts.txt --from 515 --to 614 --concurrency 2

Needs only Python 3 (no pip install). Does not use a browser session.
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
PLACEHOLDER_PREFIX = "FILL_"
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
    """Simple .env: KEY=VALUE, lines starting with # are ignored. Does not override existing env."""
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
    """'1. text' / '2) text' / plain line -> [{'n': int, 'text': str}]"""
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
            f"[x] Config not found: {path}\n"
            f"    Copy config.api.example.json to config.api.json and fill in the model IDs."
        )
    try:
        cfg = json.loads(path.read_text(encoding="utf-8"))
    except Exception as e:
        raise SystemExit(f"[x] Cannot read config {path}: {e}")
    if not isinstance(cfg, dict):
        raise SystemExit(f"[x] Config {path} must be a JSON object.")
    return cfg


def is_placeholder(v) -> bool:
    return v is None or str(v).strip() == "" or str(v).strip().startswith(PLACEHOLDER_PREFIX)


def validate_config(cfg: dict):
    errs = []
    if not cfg.get("tool"):
        errs.append("tool is empty -> set \"community_text2image\" (or another tool from --tools).")
    if is_placeholder(cfg.get("checkpointModelId")):
        errs.append("checkpointModelId is empty -> fill in the checkpoint model ID (number in the tensor.art/models/<ID> URL).")
    opts = cfg.get("options") or {}
    if not isinstance(opts, dict):
        return errs + ["options must be a JSON object."]
    try:
        w = int(opts.get("width", 0))
        h = int(opts.get("height", 0))
        for name, v in (("width", w), ("height", h)):
            if v < 64 or v > 4096 or v % 8 != 0:
                errs.append(f"options.{name} must be 64..4096 and a multiple of 8 (now {v}).")
    except Exception:
        errs.append("options.width/height must be numbers.")
    try:
        steps = int(opts.get("steps", 0))
        if not 1 <= steps <= 60:
            errs.append(f"options.steps must be 1..60 (now {steps}).")
    except Exception:
        errs.append("options.steps must be a number 1..60.")
    try:
        if float(opts.get("cfgScale", 1)) > 30:
            errs.append("options.cfgScale maximum is 30.")
    except Exception:
        errs.append("options.cfgScale must be a number.")
    loras = opts.get("loras") or []
    if not isinstance(loras, list):
        errs.append("options.loras must be an array.")
        loras = []
    if len(loras) > 6:
        errs.append("options.loras maximum is 6 items.")
    for i, l in enumerate(loras):
        if not isinstance(l, dict) or is_placeholder(l.get("modelId")):
            errs.append(f"options.loras[{i}].modelId is empty -> fill in the LoRA model ID or remove this item.")
            continue
        try:
            if not -2 <= float(l.get("weight", 1.0)) <= 2:
                errs.append(f"options.loras[{i}].weight must be -2..2.")
        except Exception:
            errs.append(f"options.loras[{i}].weight must be a number.")
    try:
        variants = int(cfg.get("variants", 1))
        if not 1 <= variants <= 4:
            errs.append(f"variants must be 1..4 (now {variants}).")
    except Exception:
        errs.append("variants must be a number 1..4.")
    return errs


def build_options(cfg: dict) -> dict:
    """Take the options allowed for community_text2image from the config."""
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
    """Inputs in order per the community_text2image tool definition:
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
        raise ApiError(f"connection failed: {e.reason}") from None
    except TimeoutError:
        raise ApiError("timeout") from None


def api_call(base: str, path: str, data: dict, key: str, tries=5, label="api", timeout=60) -> dict:
    """POST + retry on 429/5xx/connection errors. Then check code == 0."""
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
            print(f"  [{label}] {e} -> retrying in {delay:.0f}s ({attempt}/{tries})", flush=True)
            time.sleep(delay)
            delay = min(delay * 2, 30.0)
    if str(resp.get("code")) != "0":
        msg = resp.get("message") or json.dumps(resp)[:300]
        if resp.get("code") == 402 or "Insufficient credits" in str(msg):
            raise ApiError(f"insufficient credits: {msg}", code=resp.get("code"))
        raise ApiError(f"failed ({path}): {msg}", code=resp.get("code"))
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
        raise ApiError("empty image file")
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
        "[x] Access key is missing.\n"
        "    1) Open https://tensor.art/settings/access-key and create/copy an Access Key (starts with ak_tensor_)\n"
        "    2) Copy .env.example to .env and set TENSORART_ACCESS_KEY=ak_tensor_...\n"
        "    (alternative: save the key in ~/.tensor_access_key, or set the TENSORART_ACCESS_KEY env var)"
    )


# --------------------------------------------------------------------------
# state (map prompt -> task, for resume)
# --------------------------------------------------------------------------
def load_state(path: Path) -> dict:
    if path.exists():
        try:
            st = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(st, dict) and isinstance(st.get("prompts"), dict):
                return st
        except Exception:
            print(f"  [warning] {path.name} is corrupted, starting a new map.")
    return {"prompts": {}}


def save_state(path: Path, state: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(state, indent=1, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


# --------------------------------------------------------------------------
# commands
# --------------------------------------------------------------------------
def cmd_check(base: str, key: str, cfg: dict) -> int:
    ok = True
    print(f"Endpoint : {base}")
    try:
        bal = api_call(base, "account/balance", {}, key, label="balance")
        print(
            "Balance  : total {:.2f} credits (daily {:.2f}, purchased {:.2f}, activity {:.2f})".format(
                float(bal.get("totalAvailableCredits") or 0),
                float(bal.get("dailyCredits") or 0),
                float(bal.get("purchasedCredits") or 0),
                float(bal.get("activityCredits") or 0),
            )
        )
    except ApiError as e:
        ok = False
        print(f"Balance  : FAILED -> {e}")
    tool = str(cfg.get("tool", ""))
    try:
        tools = extract_tools(api_call(base, "tool/list", {}, key, label="tool/list"))
        found = next((t for t in tools if t.get("name") == tool), None)
        if not found:
            ok = False
            print(f"Tool     : {tool} -> NOT FOUND in the tool list. Run --tools to see the list.")
        else:
            cost = found.get("estimatedCost")
            desc = str(found.get("description") or "")[:140]
            print(f"Tool     : {tool} OK | estimatedCost {cost} | {desc}")
    except ApiError as e:
        ok = False
        print(f"Tool     : FAILED to check the tool list -> {e}")
    print("Check done:", "all OK." if ok else "some checks failed, see messages above.")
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
            print(f"[x] Tool '{want}' not found. List: " + ", ".join(sorted(str(t.get('name')) for t in tools)))
            return 1
        print(json.dumps(found, indent=2, ensure_ascii=False))
        return 0
    cur = str(cfg.get("tool", ""))
    for t in sorted(tools, key=lambda x: str(x.get("name"))):
        mark = " *" if t.get("name") == cur else ""
        print(f"{t.get('name')}{mark}  |  est. {t.get('estimatedCost')}  |  {str(t.get('description') or '')[:90]}")
    print(f"\n{len(tools)} tools. * marks the tool in the config. Input details for one tool: --tool-info <name>")
    return 0


def cmd_dry_run(cfg: dict, errs, work) -> int:
    print("== DRY RUN (no request to TensorArt, no access key needed) ==")
    for e in errs:
        print(f"  [needs value] {e}")
    if not work:
        print("[x] No prompts found.")
        return 1
    w = work[0]
    payload = {"toolName": cfg.get("tool", "community_text2image"), "inputs": build_inputs(w["text"], cfg, w["v"])}
    print(f"Selected jobs: {len(work)} (example #{w['n']}: {w['text'][:80]}...)")
    print("POST task payload (after task/quote):")
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


def quote_once(base: str, key: str, cfg: dict, prompt_text: str, variant: int):
    inputs = build_inputs(prompt_text, cfg, variant)
    quote = api_call(base, "task/quote", {"toolName": cfg.get("tool", "community_text2image"), "inputs": inputs}, key, label="quote")
    credits = quote.get("credits")
    confirmation = quote.get("confirmation")
    if credits is None or not confirmation:
        raise ApiError(f"incomplete task/quote: {json.dumps(quote)[:300]}")
    return quote


def cmd_estimate(base: str, key: str, cfg: dict, work) -> int:
    if not work:
        print("[x] No prompts found.")
        return 1
    try:
        quote = quote_once(base, key, cfg, work[0]["text"], work[0]["v"])
    except ApiError as e:
        print(f"[x] Quote failed: {e}")
        return 1
    credits = float(quote.get("credits") or 0)
    print(f"Quote prompt #{work[0]['n']}: {credits} credits per task (0 credits for the quote).")
    print(f"For {len(work)} jobs: ~{credits * len(work):.2f} credits.")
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
        print(f"Available balance: {bal.get('totalAvailableCredits')} credits.")
    except ApiError as e:
        print(f"[!] Failed to check balance: {e}")

    if args.no_resume:
        pending = list(work)
        for w in work:
            jobs.pop(w["key"], None)
    else:
        pending = [w for w in work if jobs.get(w["key"], {}).get("status") != "SUCCESS"]

    total = len(work)
    print(f"Selected jobs: {total}, already done: {total - len(pending)}, to send: {len(pending)}.")
    print(f"Tool: {tool} | concurrency: {concurrency} active tasks | output: {out_dir}")
    active = []
    quoted_total = 0.0
    stop_new = False

    def mark_failed(item, reason):
        rec = jobs.setdefault(item["key"], {"n": item["n"], "variant": item["v"]})
        if rec.get("attempts", 1) < 2:
            print(f"[#{item['key']}] failed ({reason}) -> retrying once.", flush=True)
            rec["status"] = "RETRY"
            save_state(state_path, state)
            pending.insert(0, item)
        else:
            rec.update({"status": "FAILED", "error": reason, "finishedAt": now_iso()})
            save_state(state_path, state)
            print(f"[#{item['key']}] FAILED: {reason}", flush=True)

    while (pending and not stop_new) or active:
        # --- send new tasks: quote then create ---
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
                            f"[!] --max-credits limit {args.max_credits} reached "
                            f"({quoted_total:.2f} + {credits:.2f}). {len(pending) + 1} remaining jobs not sent."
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
                    raise ApiError(f"response without task id: {str(data)[:200]}")
                if credits is not None:
                    quoted_total += credits
                rec.update({"taskId": tid, "status": "PROCESSING", "submittedAt": now_iso()})
                rec.pop("error", None)
                save_state(state_path, state)
                active.append({"key": w["key"], "n": w["n"], "v": w["v"], "taskId": tid, "item": w, "started": time.time()})
                q = f", quote {rec.get('quoteCredits')} credits" if rec.get("quoteCredits") is not None else ""
                print(f"[#{w['key']}] sent -> task {tid}{q}", flush=True)
            except ApiError as e:
                if "insufficient credits" in str(e):
                    print(f"[!] {e}", flush=True)
                    stop_new = True
                    pending.insert(0, w)
                    break
                rec = jobs.setdefault(w["key"], {"n": w["n"], "variant": w["v"]})
                rec["attempts"] = 2
                mark_failed(w, str(e))
            time.sleep(0.3)

        # --- poll all active tasks (one task/query call) ---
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
                                except Exception as e:  # noqa: BLE001 - continue with the other images
                                    errors.append(f"image {idx}: {e}")
                            rec.update({"status": "SUCCESS", "finishedAt": now_iso(), "files": files})
                            if task.get("credits") is not None:
                                rec["credits"] = task.get("credits")
                            if errors:
                                rec["downloadErrors"] = errors
                            save_state(state_path, state)
                            extra = f", {len(errors)} images failed to download" if errors else ""
                            print(f"[#{item['key']}] DONE -> {len(files)} images{extra}", flush=True)
                        else:
                            mark_failed(item["item"], task_reason(task))
        if pending or active:
            time.sleep(max(0.05, float(args.poll)))

    done = [w for w in work if jobs.get(w["key"], {}).get("status") == "SUCCESS"]
    failed = [w["key"] for w in work if jobs.get(w["key"], {}).get("status") == "FAILED"]
    left = [w["key"] for w in work if w["key"] not in failed and jobs.get(w["key"], {}).get("status") != "SUCCESS"]
    used = sum(float(jobs[w["key"]].get("quoteCredits") or 0) for w in work if w["key"] in jobs)
    print("-" * 60)
    print(f"Done: {len(done)}/{total} jobs succeeded | failed: {len(failed)} {failed if failed else ''}")
    if left:
        print(f"Not sent (credit limit / stopped): {len(left)} {left[:10]}{'...' if len(left) > 10 else ''}")
    print(f"Total credits from quotes: {quoted_total:.2f}")
    print(f"Images & task map: {out_dir} (map: {state_path.name})")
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
    ap.add_argument("--file", default=str(ROOT / "prompts_glamour_1000.txt"), help="prompt .txt file (one prompt per line); required for --estimate/run when prompts_glamour_1000.txt is not present")
    ap.add_argument("--config", default=str(default_cfg), help="JSON config file")
    ap.add_argument("--key", default=None, help="Access Key (default: env TENSORART_ACCESS_KEY / .env / ~/.tensor_access_key)")
    ap.add_argument("--base", default=None, help="override OpenAPI base URL (default: follows the key prefix)")
    ap.add_argument("--from", "--start", dest="start", type=int, default=None, help="start from this prompt number")
    ap.add_argument("--to", "--end", dest="end", type=int, default=None, help="end at this prompt number")
    ap.add_argument("--limit", type=int, default=0, help="limit the number of prompts")
    ap.add_argument("--concurrency", type=int, default=2, help="active tasks at once 1..5 (default 2)")
    ap.add_argument("--poll", type=float, default=3.0, help="status poll interval in seconds (default 3)")
    ap.add_argument("--timeout", type=float, default=900.0, help="wait limit per task in seconds")
    ap.add_argument("--max-credits", type=float, default=0.0, help="total credit cap from quotes (0 = no cap)")
    ap.add_argument("--out", default=str(ROOT / "out"), help="output folder for images + tasks.json")
    ap.add_argument("--no-resume", action="store_true", help="ignore tasks.json, send all prompts again")
    ap.add_argument("--dry-run", action="store_true", help="show an example payload, no request & no key")
    ap.add_argument("--check", action="store_true", help="check access key, balance, and the tool in config")
    ap.add_argument("--tools", action="store_true", help="list OpenAPI tools (needs key)")
    ap.add_argument("--tool-info", default=None, help="show the full definition of one tool (needs key)")
    ap.add_argument("--estimate", action="store_true", help="quote credits for the selected prompts (0 credits)")
    args = ap.parse_args(argv)

    cfg_path = Path(args.config)
    cfg = load_config(cfg_path)

    prompt_path = Path(args.file)
    if not prompt_path.is_absolute():
        prompt_path = (Path.cwd() / prompt_path) if (Path.cwd() / prompt_path).exists() else (ROOT / prompt_path)
    info_only = args.check or args.tools or args.tool_info
    if not prompt_path.exists() and not info_only and not args.dry_run:
        print(f"[x] Prompt file not found: {args.file}")
        print("    Create a .txt prompt file (one prompt per line), then run with --file FILE.")
        return 1
    if prompt_path.exists():
        prompts = select_prompts(parse_prompts(prompt_path.read_text(encoding="utf-8", errors="replace")), args)
    elif args.dry_run:
        prompts = [{"n": 1, "text": "sample prompt (pass --file to use your real prompts)"}]
        print(f"[i] Prompt file {args.file} not found; --dry-run uses 1 sample prompt.")
    else:
        prompts = []
    errs = validate_config(cfg)
    work = expand_work(prompts, cfg) if not errs else []

    if args.dry_run:
        if errs:
            # still show the example payload even if the config is placeholder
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
        print("[x] Config is not valid:")
        for e in errs:
            print("    -", e)
        return 1
    if not work:
        print("[x] No prompts found.")
        return 1
    if args.estimate:
        return cmd_estimate(base, key, cfg, work)
    return cmd_run(args, base, key, cfg, work)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\nStopped. Run again without --no-resume to continue from tasks.json.")
        sys.exit(130)
