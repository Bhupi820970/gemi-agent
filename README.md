# gemi-agent

Legitimate **3-channel Telegram Bot API** video edit pipeline (`NO userbot`, `NO auto-filter scraping`, `NO hardcoded tokens`), engineered to replace `Bhupi820970/tg-edit-factory` with fast ~10–25 min CPU renders on GitHub Actions.

## Architecture (3 Channels + Optional Music Vault)

| Channel Secret | Role |
|---|---|
| `RAW_CHANNEL_ID` | Aap manually apni raw clips/videos yahan upload/forward karoge (20 MB se badi files ke liye optional `GDRIVE_RAW_FOLDER_ID` fallback). |
| `DATA_CHANNEL_ID` | Edit plan JSONs, `#state_done` / `#state_failed` state JSON, transcript caches, aur optionally tagged songs (`#song_m21`). |
| `OUTPUT_CHANNEL_ID` | Final rendered `.mp4` + `_qa.json` + `_qa.txt` report + failure alerts. |
| `MUSIC_CHANNEL_ID` *(optional)* | Existing `Music_Vault` channel reuse karne ke liye; blank chhodo toh songs `DATA_CHANNEL_ID` se fetch honge. |

## Key Fixes vs `tg-edit-factory`

- **Fast 2-stage FFmpeg render (`scripts/render_fast.py`)**: Stage 1 cuts use `-preset ultrafast -crf 14` with `bilinear` scaling; Stage 2 composite uses `-preset veryfast -crf 18` with `unsharp` **once** at the end. Default `1080x1920 @ 30fps` (optional `60fps`).
- **No slow `minterpolate` by default**: Clean `cut` mode default (optional `blend`), eliminating single-threaded optical-flow stalls.
- **Drift-free subtitle sync (`scripts/transcribe.py` + `scripts/captions.py`)**: `faster-whisper` (`base.en`, `int8`, `beam_size=1`, `vad_filter=True`) runs directly on the **cropped final clip's own audio**, burning `serif_keyword_glow` ASS captions anchored at `0.00s`.
- **Honored audio levels**: `audio.dialogue_vol_db` and `audio.montage_vol_db` apply exact dB gains — no hidden `BED_BOOST_DB = 5.0` or `-12 dB` override.
- **Strict schema (`schemas/plan_v2.schema.json`)**: Properly declares `mode: "music_only"`, `language_free`, conditional `season`/`episode` for `anime`/`series`, and `m01`–`m43` song IDs.
- **Honest failures (`scripts/plan_queue.py`)**: Logs exact `error_code`, posts a clear Telegram alert, writes `#state_failed`, and exits non-zero so GitHub Actions turns red instead of faking green `success`.

## 1. GitHub Secrets Setup

New private repo `Bhupi820970/gemi-agent` ke **Settings -> Secrets and variables -> Actions** me ye add karo:

**Required**
- `TELEGRAM_BOT_TOKEN` — BotFather se mila token (bot ko teeno channels me **Admin** bana dena).
- `RAW_CHANNEL_ID` — e.g. `-1001111111111`
- `DATA_CHANNEL_ID` — e.g. `-1002222222222`
- `OUTPUT_CHANNEL_ID` — e.g. `-1003333333333`

**Optional**
- `MUSIC_CHANNEL_ID` — agar alag `Music_Vault` channel reuse karna hai.
- `ALERT_CHAT_ID` — failure alerts ke liye alag chat/channel (blank = `OUTPUT_CHANNEL_ID`).
- `GDRIVE_RAW_FOLDER_ID` — >20 MB raw clips ke Drive fallback ke liye.
- `GOOGLE_SERVICE_ACCOUNT_JSON` — Drive fallback service account JSON string.

## 2. How to Run a Job

1. **Raw clip upload**: Apni clip `RAW_CHANNEL_ID` me upload karo (e.g. `sample_movie_2019.mp4`). 20 MB se badi clip ho toh Drive folder me daal kar plan me `sources[0].drive_file_id` set karo.
2. **Song upload (one-time per track)**: Song file ko `MUSIC_CHANNEL_ID` (ya `DATA_CHANNEL_ID`) me caption `#song_m21` ke saath upload karo.
3. **Edit plan drop**: Apna plan JSON (see `examples/sample_dialogue_plan.json` or `examples/sample_music_only_plan.json`) `DATA_CHANNEL_ID` me upload karo.
4. **Trigger**: Workflow har 20 min (`*/20 * * * *`) auto-run hoga, ya **Actions -> gemi-agent Edit Pipeline -> Run workflow** se manual trigger karo (`dry_run: true` se pehle schema check kar sakte ho).
5. **Output**: Rendered `.mp4`, `_qa.json`, aur `_qa.txt` automatically `OUTPUT_CHANNEL_ID` me aa jayenge.

## Local Dry-Run Check

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m py_compile scripts/*.py
python -m unittest discover -s tests -v
python -m scripts.plan_queue --plan-file examples/sample_dialogue_plan.json --dry-run
```
