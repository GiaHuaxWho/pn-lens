# fidx — Agent Guide (v0.2, local-first)

`fidx` turns a folder of raw videos into a SQLite index of **shots** (virtual slices: file + start/end).
Agents search it in plain English and get back JSON with exact timecodes, then cut only the shots they use.

**Indexing is 100 % local.** No API key and no cloud calls: ffmpeg finds cuts, OpenCV measures quality,
and CLIP (ONNX) embeds a keyframe per shot. A vision API is used only when you ask for it, through `search --rerank`
or `tag-batch`.

Measured on 24 real Douyin clips (17.5 min of footage, 263 shots, GTX 1660 box, CPU only):

| step | time | API calls |
|---|---|---|
| `fidx ingest` (first run) | **68 s** (was 31 min in v0.1) | **0** (was 337) |
| `fidx ingest` (re-run, nothing changed) | 0.2 s | 0 |
| `fidx search` — vector part | 2 ms | 0 |
| `fidx search` — whole CLI call incl. model load | ~1.5–4 s | 0 |
| `fidx search-batch` — 10 beats in one call | **2.2 s** (vs 34.7 s as 10 separate calls) | 0 |
| `fidx search --rerank` (top 16 → 1 grid) | +5 s | **1** |
| `fidx tag-batch` (all 263 shots) | 144 s | 17 |

---

## 1. Rules for agents

1. **Always pass `--json`.** stdout is then pure JSON; logs go to stderr. Every response has `"ok"`.
   On failure: `{"ok": false, "error": "..."}` and exit code 1.
2. **Write queries as short ENGLISH visual descriptions**, the way you would caption the frame:
   `"hands stitching leather with needle, close-up"`, `"sparks from an angle grinder"`, `"finished wallet on a table"`.
   CLIP understands English and what is *visible*, not story context. Avoid `"the part where he explains"`, brand names,
   or Vietnamese (Vietnamese only matches text tags, if `tag-batch` has run). See **Visual Query Writing Rules** below.
3. **Use `--rerank` only for the final pick, or let `--auto-rerank` decide.** A rerank costs 1 vision API call
   (free tier: about 10/min). `--auto-rerank` spends it only where CLIP looks unsure; check `reranked` /
   `rerank_reason` in the JSON to see what was spent.
4. Shots are **virtual**. Use `start_sec` / `end_sec` directly in your edit decision list, or run `fidx cut` to get
   a physical clip.
5. **Several beats to fill? Use `search-batch`**, not a loop of `fidx search`. Every separate call reloads the CLIP model
   (~1.5–4 s). The batch call loads it once, then takes ~10 ms per query.
6. After a shot is used in a published video, run `fidx mark-used`, and search with `--exclude-recent-days` /
   `--exclude-channel` so channels don't reuse the same footage.

### Visual Query Writing Rules

CLIP was trained on web image captions. It knows **shapes, colours, materials, hands and motion**, not workshop
jargon or the name of a niche tool. Write what a person who has never seen the tool would *see* in the frame:

| ❌ niche / abstract | ✅ visible shapes, colours, hand actions |
|---|---|
| `"rotary cutter"` | `"round wheel blade cutting leather on green mat"` |
| `"dyeing leather edge"` | `"black liquid applicator painting leather edge"` |
| `"edge burnishing"` | `"hand rubbing leather edge with wooden stick, close-up"` |
| `"skiving"` | `"flat knife shaving thin strip off leather"` |
| `"saddle stitch"` | `"two needles pulling white thread through brown leather"` |
| `"the result"` | `"finished brown leather wallet held in hand"` |

* One subject + one action + 1–2 visual details (colour, material, framing): `"hands", "cutting", "brown leather", "close-up"`.
* Name the **colour** of the material and background when you know it; it is the strongest cue CLIP has.
* Say the framing if it matters: `close-up`, `top-down view`, `wide shot of workshop`.
* No story context, no brand names, no Vietnamese, no negations (`"without hands"` matches hands).
* 5–12 words. Longer prompts dilute the vector.
* If a beat's top result is wrong, **rewrite the query visually first** (free); rerank second (1 API call).

## 2. Setup (once)

```powershell
cd footage-indexer
python -m venv .venv; .venv\Scripts\pip install -e .
fidx init          # writes fidx.yaml (+ .env.example); edit taxonomy for the channel
```

* ffmpeg/ffprobe must be on PATH (or set `FIDX_FFMPEG_DIR`).
* The first ingest downloads the CLIP model once (~580 MB) into `FIDX_MODEL_DIR` (default `~/.cache/fidx/models`).
* An API key is needed only for `--rerank` / `tag-batch`. Put it in `.env` or `.env.local` (in the folder you run from):
  `GEMINI_API_KEY=...`, or a pool `GEMINI_API_KEYS=k1,k2`. `OPENAI_API_KEY` (+ `OPENAI_BASE_URL`) is the fallback.

Global options on every command: `--db <path>` (env `FIDX_DB`, default `footage.db`), `--config <fidx.yaml>`.
Keyframes are cached in `.fidx_cache/frames/` next to the DB.

## 3. Commands

### `fidx ingest <folder> --json`
Recursive. Resumable (Ctrl+C is safe; re-run continues). Unchanged files are skipped by fingerprint; changed files are
re-indexed; moved files are relocated without re-indexing.

| option | default | meaning |
|---|---|---|
| `--workers N` | 4 | videos decoded in parallel |
| `--threshold T` | 0.3 | ffmpeg scene score 0..1 (lower = more cuts) |
| `--min-shot S` / `--max-shot S` | 1.5 / 12 | merge shorter scenes / split longer ones |
| `--limit N` | – | at most N unfinished videos this run |
| `--retry-failed` | – | retry videos/shots that failed |
| `--force` | – | re-segment finished videos (after changing thresholds) |

Per shot it stores: keyframe (50 %), `sharpness_score` (Laplacian variance; `is_blurry` if < 60),
`brightness` dark/normal/bright, `motion_score` 0..1 (25 % vs 75 % frame difference), and the CLIP vector.
Report: `shots_created`, `shots_embedded`, `api_calls` (always 0), `complete`, `errors[]`.

### `fidx search "<english visual description>" --json`
Stage 1: local CLIP text→image cosine, blended with keyword match on cached text tags when present.

| filter | meaning |
|---|---|
| `--top K` | results (default 10) |
| `--min-sec` / `--max-sec` | shot duration |
| `--orientation vertical\|horizontal\|square` | |
| `--min-sharpness 150` / `--no-blurry` | sharpness floor / drop blurry shots |
| `--brightness dark\|normal\|bright` | |
| `--min-motion` / `--max-motion` | 0..1; `--max-motion 0.05` ≈ static shot |
| `--no-text` / `--no-watermark` | drop shots *tagged* with overlays (needs tag-batch/rerank) |
| `--min-quality 1-5` / `--shot-type close_up` | needs tags |
| `--exclude-channel X` / `--exclude-recent-days N` | skip used footage (both together = used by X within N days) |
| `--mode hybrid\|clip\|fts` | `fts` = keywords on cached Vietnamese/English tags only |
| `--rerank` | send the top 16 as ONE numbered 4×4 grid to the vision model (1 API call) |
| `--auto-rerank` | rerank **only** when CLIP looks unsure: top-1 `clip_similarity` < `--rerank-min-score` (default 0.24) → `low_score`, or top-1 − top-2 < `--rerank-min-margin` (default 0.015) → `close_margin` |

Each result includes `shot_id, file_path, start_sec, end_sec, duration_sec, score, clip_similarity, keyframe_path,
sharpness_score, is_blurry, brightness, motion_score, orientation, width, height, fps, description_vi/en, tags_vi/en,
quality_score, has_text_overlay, has_watermark, usage_count, last_used_at`.
Every response has `"reranked": true|false` and `"rerank_reason": "manual" | "low_score" | "close_margin" | null`.
With no vision key, a triggered rerank is skipped: `reranked` stays false, a warning goes to stderr and a line to `notes`.
With `--rerank` it also includes `rerank_fit` (true = the model says it fits the intent), `rerank_rank` and `rerank_match` (0–10).
The model's Vietnamese description and flags are **cached** on the shot, so later searches can filter on them for free.

`clip_similarity` for ViT-B/32 is typically 0.30–0.40 for a good match and under 0.25 for an unrelated one. Compare shots
from the same query against each other, not against a fixed bar. Empty query = browse by quality/sharpness.

**Tuning `--auto-rerank`.** On the real Douyin index (263 shots), the top-1 − top-2 margin was below 0.006 for 9 of 10
beats, because neighbouring shots of one video look almost the same to CLIP. So the default margin of 0.015 reranks
nearly every beat. To spend calls only on the truly ambiguous beats, use `--rerank-min-margin 0.003` (4/10 there).
A high top-1 is not proof: `"rotary cutter"` scored 0.40 with the widest margin and was still wrong (pliers).
Fix such beats with a visual rewrite (rules above).

```json
{"ok": true, "query": "hands stitching leather with needle and thread", "mode_used": "clip", "count": 5,
 "timing_ms": {"text_embed": 1385.6, "vector_search": 1.8, "total": 1422.0}, "api_calls": 1,
 "rerank": true, "rerank_pool": 16, "rerank_fits": 2,
 "results": [{"shot_id": 6, "file_path": "D:\\...\\douyin-....mp4", "start_sec": 8.378, "end_sec": 16.755,
   "duration_sec": 8.377, "clip_similarity": 0.3334, "sharpness_score": 217.8, "is_blurry": false,
   "brightness": "normal", "motion_score": 0.228, "rerank_fit": true, "rerank_rank": 1, "rerank_match": 10.0,
   "description_vi": "Thợ thủ công đang khâu tay đường viền sản phẩm da bằng kim và chỉ sáng màu.",
   "has_text_overlay": false, "has_watermark": false, "keyframe_path": "D:\\...\\.fidx_cache\\frames\\2_0001.jpg"}]}
```

### `fidx search-batch <file | -> [--unique] --json`
Runs many queries in one process; the CLIP model loads once. Input formats:
* plain text: one query per line (`#` = comment)
* JSON array (or `{"queries": [...]}`), or JSON Lines, of strings or objects:
  `{"id": "beat-3", "query": "...", "top": 5, "mode": "clip", "rerank": true, "auto_rerank": true, "max_sec": 4, ...}`.
  Any search filter can be a per-item key (`max-sec` and `max_sec` both work); unknown keys are an error.
  Informational keys `start_sec`, `end_sec`, `duration_sec`, `text_vi`, `text`, `note` (e.g. `balign align`
  `beats_draft.json`) are accepted, not used for search, and echoed back in each result entry. `min_sec` stays a filter.
* `-` reads from stdin.

The command-line options (`--top`, filters, `--mode`, `--rerank`, `--auto-rerank`) are the defaults that each item can
override.

`--unique` returns each shot for at most one query, so beats of one video don't share footage.
`--unique-strategy` decides who gets a shot that several beats want:
* `greedy` (default): stage 1 runs for **all** beats first (local, free), then shots are handed out globally, best
  (beat, shot) `clip_similarity` first. Ties go to the beat with the fewest candidates. A generic early beat
  (`"hands working on leather"`) can no longer take the one shot a later, specific beat (`"round wheel blade
  cutting leather"`) needs. Any rerank then works inside the beat's own share plus shots no beat claimed.
* `sequential`: legacy. Beats pick in input order; earlier beats win.

Output: `{"ok", "queries", "api_calls", "reranked", "unique_strategy", "timing_ms": {"model_load", "total"},
"results": [{"index", "id", "query", "count", "reranked", "rerank_reason", "results": [...same fields as search...],
"notes"}]}`. `api_calls` = number of beats actually reranked. An input that is not a list of queries (e.g. a saved
search-batch *output*) is rejected with an error.

```powershell
fidx search-batch beats.json --unique --no-blurry --orientation vertical --exclude-recent-days 30 --top 5 --json
fidx search-batch beats.json --unique --auto-rerank --rerank-min-margin 0.003 --top 1 --rpm 10 --json   # final pick
```

### `fidx tag-batch [--limit 160] [--rpm 10] --json`
Optional background job. Sends untagged shots 16 per request (a 4×4 grid) and stores Vietnamese/English descriptions,
tags, shot type, lighting, quality 1–5, and text/watermark flags. That makes `--mode fts` (including Vietnamese queries),
`--no-text`, `--no-watermark` and `--min-quality` work for the whole library. Resumable: re-run to continue.
It stops cleanly when every key is out of daily quota (`stopped_reason`).
Gemini keys from `GEMINI_API_KEYS` are rotated on HTTP 429. When all are exhausted it falls back to the OpenAI-compatible
endpoint if `OPENAI_API_KEY` is set. Report: `requests, shots_tagged, shots_missing, remaining_untagged, key_rotations`.

### Other commands
| command | what it does |
|---|---|
| `fidx show <shot_id> --json` | full metadata for one shot |
| `fidx cut <shot_id> --out clip.mp4 [--pad 0.3] [--reencode\|--nvenc\|--copy] [--no-audio] --json` | physical clip. Default is frame-accurate x264 ultrafast; `--copy` is instant but snaps to keyframes |
| `fidx mark-used <id> [<id>...] --project P --channel C --json` | log usage |
| `fidx stats --json` | counts, status, blurry/brightness, tagged shots, top tags |
| `fidx preview --out gallery.html [--query "..."] [--inline]` | static HTML gallery of keyframes and metrics for a human to check |

## 4. Recommended agent workflow

```text
1. fidx ingest <new footage folder> --json              # local, minutes; run after every crawl
2. (optional, idle time) fidx tag-batch --limit 160 --json
3. write every script beat as one English VISUAL query (Visual Query Writing Rules) -> beats.json
     fidx search-batch beats.json --unique --min-sec 2 --no-blurry --orientation vertical \
                 --exclude-recent-days 30 --top 10 --json     # all beats, ~2 s, free; greedy unique
   look at the results; rewrite weak queries visually and run again (free)
4. final pick: same command + --auto-rerank [--rerank-min-margin 0.003] --top 1
   (1 API call only per beat where CLIP is unsure; JSON "api_calls" / per-beat "rerank_reason" show the spend)
5. use start_sec/end_sec (or fidx cut) -> fidx mark-used <ids> --project <video> --channel <channel>
```

## 5. Exit codes & errors
`0` ok, `1` error (JSON `error` when `--json`), `130` interrupted (progress is saved).
If `--rerank` / `--auto-rerank` has no key or the call fails, you still get the stage-1 results, plus a line in `notes`.
