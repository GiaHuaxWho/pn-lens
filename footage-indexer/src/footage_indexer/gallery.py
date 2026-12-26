"""Static, server-less HTML gallery for auditing the index by eye."""

from __future__ import annotations

import base64
import html
import json
import os
from pathlib import Path


def _img_src(sheet: str | None, out_dir: Path, inline: bool) -> str:
    if not sheet or not Path(sheet).is_file():
        return ""
    if inline:
        return "data:image/jpeg;base64," + base64.b64encode(Path(sheet).read_bytes()).decode()
    try:
        return Path(os.path.relpath(sheet, out_dir)).as_posix()
    except ValueError:  # different drive on Windows
        return Path(sheet).resolve().as_uri()


def _fmt(sec: float) -> str:
    m, s = divmod(sec or 0, 60)
    return f"{int(m):02d}:{s:05.2f}"


CSS = """
:root{--bg:#f6f5f2;--card:#fff;--ink:#1d1d1f;--mute:#6b6b70;--line:#e3e1dc;--acc:#3b5bdb;--warn:#c92a2a}
@media (prefers-color-scheme:dark){:root{--bg:#16171a;--card:#202227;--ink:#ececef;--mute:#9a9aa3;--line:#30323a;--acc:#7c94ff;--warn:#ff8787}}
*{box-sizing:border-box}body{margin:0;font:14px/1.45 system-ui,-apple-system,Segoe UI,Roboto,sans-serif;background:var(--bg);color:var(--ink)}
header{position:sticky;top:0;background:var(--bg);border-bottom:1px solid var(--line);padding:12px 20px;display:flex;gap:16px;align-items:center;flex-wrap:wrap;z-index:2}
h1{font-size:16px;margin:0}header .meta{color:var(--mute)}
input{font:inherit;padding:6px 10px;border:1px solid var(--line);border-radius:6px;background:var(--card);color:var(--ink);min-width:260px}
main{display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:14px;padding:16px 20px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;overflow:hidden;display:flex;flex-direction:column}
.card img{width:100%;aspect-ratio:auto;background:#000;display:block;max-height:360px;object-fit:contain}
.noimg{height:160px;display:grid;place-items:center;color:var(--mute);background:var(--line)}
.body{padding:10px 12px;display:flex;flex-direction:column;gap:6px}
.top{display:flex;justify-content:space-between;gap:8px;font-variant-numeric:tabular-nums}
.id{font-weight:600}.time{color:var(--mute)}
.desc{margin:0}.en{color:var(--mute);margin:0;font-size:13px}
.chips{display:flex;flex-wrap:wrap;gap:4px}.chip{border:1px solid var(--line);border-radius:999px;padding:1px 8px;font-size:12px;color:var(--mute)}
.chip.warn{color:var(--warn);border-color:var(--warn)}.chip.acc{color:var(--acc);border-color:var(--acc)}
.path{font-size:11px;color:var(--mute);word-break:break-all}
"""

JS = """
const q=document.getElementById('f');const cards=[...document.querySelectorAll('.card')];
const norm=s=>s.toLowerCase().normalize('NFD').replace(/[\\u0300-\\u036f]/g,'').replace(/đ/g,'d');
q.addEventListener('input',()=>{const t=norm(q.value).split(/\\s+/).filter(Boolean);let n=0;
cards.forEach(c=>{const ok=t.every(w=>c.dataset.s.includes(w));c.style.display=ok?'':'none';n+=ok});
document.getElementById('n').textContent=n;});
"""


def render_gallery(shots: list[dict], out_path: str | Path, *, title: str = "fidx gallery",
                   subtitle: str = "", inline: bool = False) -> Path:
    out_path = Path(out_path).resolve()
    out_dir = out_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    cards = []
    from .text_utils import normalize_vi

    for s in shots:
        src = _img_src(s.get("keyframe_path"), out_dir, inline)
        img = (f'<img loading="lazy" src="{html.escape(src)}" alt="shot {s["shot_id"]}">' if src
               else '<div class="noimg">no keyframe</div>')
        chips = [s.get("shot_type"), s.get("lighting"), s.get("brightness"), s.get("orientation")]
        chip_html = "".join(f'<span class="chip">{html.escape(str(c))}</span>' for c in chips if c)
        if s.get("sharpness_score") is not None:
            cls = "warn" if s.get("is_blurry") else ""
            chip_html += f'<span class="chip {cls}">sharp {s["sharpness_score"]:.0f}</span>'
        if s.get("motion_score") is not None:
            chip_html += f'<span class="chip">motion {s["motion_score"]:.2f}</span>'
        if s.get("quality_score") is not None:
            chip_html += f'<span class="chip acc">Q{s["quality_score"]}</span>'
        if s.get("has_text_overlay"):
            chip_html += '<span class="chip warn">text</span>'
        if s.get("has_watermark"):
            chip_html += '<span class="chip warn">watermark</span>'
        if s.get("usage_count"):
            chip_html += f'<span class="chip">used ×{s["usage_count"]}</span>'
        if s.get("rerank_match") is not None:
            chip_html += f'<span class="chip acc">match {s["rerank_match"]:.0f}/10</span>'
        if "score" in s:
            chip_html += f'<span class="chip acc">score {s["score"]:.3f}</span>'
        tags = s.get("tags_vi") or []
        tag_html = "".join(f'<span class="chip">#{html.escape(t)}</span>' for t in tags)
        search_blob = normalize_vi(" ".join(str(x) for x in [
            s["shot_id"], s.get("description_vi"), s.get("description_en"), s.get("action"), s.get("subject"),
            " ".join(tags), " ".join(s.get("tags_en") or []), s.get("shot_type"), Path(s["file_path"]).name]))
        cards.append(f"""<article class="card" data-s="{html.escape(search_blob)}">{img}<div class="body">
<div class="top"><span class="id">#{s['shot_id']}</span><span class="time">{_fmt(s['start_sec'])} → {_fmt(s['end_sec'])} · {s['duration_sec']:.1f}s</span></div>
<p class="desc">{html.escape(s.get('description_vi') or '(chưa gắn thẻ)')}</p>
<p class="en">{html.escape(s.get('description_en') or '')}{(' — <b>' + html.escape(s['action']) + '</b>') if s.get('action') else ''}</p>
<div class="chips">{chip_html}</div><div class="chips">{tag_html}</div>
<div class="path">{html.escape(s['file_path'])}</div></div></article>""")

    doc = f"""<!DOCTYPE html><html lang="vi"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>{html.escape(title)}</title>
<style>{CSS}</style></head><body>
<header><h1>{html.escape(title)}</h1><span class="meta"><span id="n">{len(shots)}</span> shots {html.escape(subtitle)}</span>
<input id="f" placeholder="Lọc nhanh (không dấu cũng được)…" autofocus></header>
<main>{''.join(cards) or '<p>No shots.</p>'}</main>
<script>{JS}</script>
<script type="application/json" id="data">{html.escape(json.dumps([s['shot_id'] for s in shots]))}</script>
</body></html>"""
    out_path.write_text(doc, encoding="utf-8")
    return out_path
