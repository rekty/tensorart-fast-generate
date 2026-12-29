# TensorArt Fast Generate by Rekty — Official Version (Access Key OpenAPI)

CLI tool for mass generation on **Tensor.Art** using the **official Access Key** (TensorArt OpenAPI). No browser, no login session. Needs only Python 3 (no `pip install`).

- Flow: `task/quote` (credits + confirmation, 0 credits) → `task` (with `confirmedQuote`) → poll `task/query` until `FINISH` → download images → record in `out/tasks.json`.
- Base URL: `https://openapi.tensor.art/openworks/v1` (automatic from the key prefix; `ak_tensor_` TensorArt, `ak_tensorhub_` TensorHub, `ak_tusi_` Tusi). Header: `Echo-Access-Key`.
- Credits used = your Tensor.Art account credits (the same balance as the website). Created tasks appear in the **Tasks** tab of the Tensor.Art website (`workspaceType: "SKILL"`).

> The browser loop version (paste prompt → click Generate) is a separate personal version (private repo) and is not in this repo.

Repo contents:

```
generate.py                  main script (Access Key OpenAPI)
config.api.example.json      example model/LoRA settings (copy to config.api.json)
.env.example                 example access key file (copy to .env)
tests/test_mock.py           tests against a mock OpenAPI server (no real key)
README.md                    this guide
```

---

## Step 1 — Get an Access Key

1. Open **https://tensor.art/settings/access-key** (log in first).
2. Create / copy an **Access Key** on that page. TensorArt keys start with `ak_tensor_`.
3. Copy the example file and fill in your key:
   ```bash
   cp .env.example .env
   ```
   Open `.env` and set:
   ```
   TENSORART_ACCESS_KEY=ak_tensor_...
   ```
   Alternative: save the key in `~/.tensor_access_key` (one line with only the key). `.env` is already in `.gitignore`; do not share or commit it.

## Step 2 — Get model IDs (checkpoint and LoRA)

1. Open a checkpoint model page at `https://tensor.art/models/...` (log in first).
2. The number in the address bar is the **checkpointModelId**. Example: `https://tensor.art/models/1027906253260603805` → `1027906253260603805` (KREA ANGEL / by Rekty V2).
3. A LoRA is also a model: open its page, and the number in the address is the **LoRA modelId**.
4. Copy the example config and fill it in:
   ```bash
   cp config.api.example.json config.api.json
   ```
   Content of `config.api.json`:
   ```json
   {
     "tool": "community_text2image",
     "checkpointModelId": "<checkpoint model ID>",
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
       "loras": [ { "modelId": "<LoRA model ID>", "weight": 0.6 } ]
     }
   }
   ```
   - `tool`: `community_text2image` = text-to-image with community checkpoints + LoRA (quote required; the script handles quote + `confirmedQuote` automatically).
   - `variants`: number of tasks (images) per prompt, 1–4. Example: `variants: 4` ≈ 4 images per prompt (cost ≈ 4 × 0.98 = 3.92 credits for the example settings).
   - `width`/`height`: 64–4096, multiple of 8. `steps`: 1–60. `cfgScale`: 1–30. `loras`: max 6, `weight` -2..2; use `[]` for no LoRA.
   - `sampler`/`scheduler`: example `euler`/`beta` (verified via quote for KREA_2). Valid names depend on the model family and are validated by the server at quote time; a wrong value returns a quote error.

List other tools, one tool's input details, and the balance:

```bash
python generate.py --check
python generate.py --tools
python generate.py --tool-info community_text2image
```

## Step 3 — Check, quote, then run

```bash
python generate.py --check                          # balance + check tool in config (read-only, 0 credits)
python generate.py --dry-run --limit 2              # show example JSON payload (no key, no request; uses 1 sample prompt if no prompt file)
python generate.py --file prompts.txt --estimate --limit 1   # quote credits per task + model details (0 credits)
python generate.py --file prompts.txt --from 515 --to 614 --concurrency 2 --max-credits 50
```

Run options:

| Option | Meaning |
|---|---|
| `--file FILE` | prompt `.txt` file, one prompt per line (`NNN. text` or plain). Required when `prompts_glamour_1000.txt` is not in the folder (the default points to that file); `--check`, `--tools`, `--tool-info`, and `--dry-run` still work without a prompt file |
| `--from N` / `--to N` (aliases `--start` / `--end`) | limit prompt numbers |
| `--limit N` | limit the number of prompts |
| `--concurrency N` | active tasks at once, 1–5 (default 2) |
| `--poll SECONDS` | task status poll interval (default 3) |
| `--timeout SECONDS` | wait limit per task (default 900) |
| `--max-credits N` | total credit cap from the quote; 0 = no cap. When reached, remaining prompts are not sent |
| `--out FOLDER` | output folder (default `out/`) |
| `--no-resume` | ignore `out/tasks.json`, send all prompts again |
| `--key`, `--base`, `--config` | override access key / base URL / config file |

Flow per prompt: `task/quote` → `task` → poll `task/query` → download `outputs[].value` into `out/`. Output: `out/prompt_0001_1.jpg` (or `prompt_0001_v1_1.jpg` when `variants` > 1) and the task map `out/tasks.json` (taskId, status, quoteCredits, files). If a run stops midway, run the same command again: SUCCESS prompts are skipped automatically.

Notes:

- `EXCEPTION` tasks are retried once automatically; if they still fail they are marked FAILED (their numbers are reported in the final summary).
- Image URLs from a task are temporary, so the script downloads them right away.
- Automatic retry with backoff on 429/5xx; insufficient credits (HTTP 402) stops sending.
- The balance shown = the same Tensor.Art account credits as the website.
- Website endpoints (not used by the script, verification info only): the Tasks page list uses `POST https://api.tensor.art/works/v1/works/tasks/query` with body `{size, cursor, workspaceTypes, mediaTypes, returnAllTask:true, isSortAsc:false, startedAt:"0", endedAt:"0"}`; task by ID: `POST /works/v1/works/mget_task` with body `{"ids":["<taskId>"]}`. The old query `{page, pageSize}` does not show SKILL tasks.

### Tasks appear in the website Tasks tab

Tasks created by `generate.py` **appear in the Tasks tab of the Tensor.Art website** (Workspace panel → `Tasks` tab), next to browser tasks:

- Access-key tasks are stored with `workspaceType: "SKILL"`; browser tasks with `workspaceType: "SDWEBUI"`. Both are in the same account task list.
- No extra step is needed from `generate.py`. If a task is not visible after a run, open the **Tasks** tab and click **Reload** (the website list is cached for a few minutes). If it still does not appear, check the `taskId` in `out/tasks.json` and look it up with `mget_task`.

## Tests without a key

```bash
python tests/test_mock.py
```

A mock OpenAPI server on localhost tests: dry-run without key, missing key rejected, `--check`, `--tools`, `--tool-info`, `--estimate`, full run (quote → task → poll → download), resume, `--max-credits`, wrong key. All pass.

Test status with a real access key:

- `--check` → balance read, tool `community_text2image` present (est. 1.00).
- `--tools` → 36 tools listed. `--tool-info community_text2image` → full input schema.
- `--estimate` with checkpoint KREA ANGEL / by Rekty V2, 832×1536, 10 steps, cfg 1, euler/beta → `0.98 credits per task`, `baseModelFamily KREA_2`, `defaultsSource explicit`.
- Real run of 1 prompt (#517, checkpoint KREA ANGEL V2 + LoRA KREA BEUTY / Hyper detail 0.3) → task `1083541604976881624` FINISH, image `prompt_0517_1.png` (832×1536 PNG) downloaded, credits dropped by 0.98, and the task appears in the website Tasks tab.
