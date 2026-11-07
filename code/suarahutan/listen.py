"""Stage 2: a local listening page for the near-duplicate pairs, built from the laptop's own zips.

The page plays each pair (reference audio: mono, 44.1 kHz, 16-bit) and lets the listener mark
"copy", "different" or "unsure". Its "Save decisions" button downloads near_dup_decisions.csv,
which goes to results/01_meta/ and is read by `folds`."""
import html
import json

import pandas as pd
from scipy.io import wavfile

from . import audio
from . import config as C
from .common import write_text


def build(out_dir=None):
    out = (C.ROOT / "listen") if out_dir is None else out_dir
    clips = out / "clips"
    clips.mkdir(parents=True, exist_ok=True)
    pairs = pd.read_csv(C.META / "near_dup_pairs.csv", keep_default_na=False)
    pairs["cosine"] = pd.to_numeric(pairs.cosine, errors="coerce")
    if "reason" not in pairs:
        pairs["reason"] = "CLAP similarity"
    for uid in sorted(set(pairs.uid_a) | set(pairs.uid_b)):
        path = clips / (uid.replace(":", "_") + ".wav")
        if not path.is_file():
            ds, stem = uid.split(":")
            _, r16, _ = audio.reference(ds, stem + ".wav")
            wavfile.write(path, C.SR, r16)
    rows = []
    for p in pairs.itertuples():
        a, b = (f"clips/{u.replace(':', '_')}.wav" for u in (p.uid_a, p.uid_b))
        rows.append(f"""<tr data-rank="{p.rank}" data-a="{p.uid_a}" data-b="{p.uid_b}">
<td>{p.rank}</td><td>{p.cosine:.4f}</td><td>{p.pair_type}<br><small>{html.escape(p.reason)}</small></td>
<td>{html.escape(p.cls_a)}<br><small>{html.escape(p.file_a)}<br>{html.escape(p.recording_a)}</small><br><audio controls preload="none" src="{a}"></audio></td>
<td>{html.escape(p.cls_b)}<br><small>{html.escape(p.file_b)}<br>{html.escape(p.recording_b)}</small><br><audio controls preload="none" src="{b}"></audio></td>
<td class="d"><label><input type="radio" name="d{p.rank}" value="copy"> copy</label><br>
<label><input type="radio" name="d{p.rank}" value="different"> different</label><br>
<label><input type="radio" name="d{p.rank}" value="unsure"> unsure</label></td>
<td><input type="text" name="n{p.rank}" size="18"></td></tr>""")
    page = f"""<!doctype html><html><head><meta charset="utf-8"><title>Near-duplicate check</title>
<style>body{{font-family:sans-serif;margin:16px}}table{{border-collapse:collapse}}td,th{{border:1px solid #ccc;padding:6px;vertical-align:top}}
tr.done{{background:#eef7ee}}#bar{{position:sticky;top:0;background:#fff;padding:8px 0}}audio{{width:260px}}</style></head><body>
<div id="bar"><b>Near-duplicate check</b>: {len(pairs)} pairs of reference clips from different recordings, most similar first
(CLAP cosine), then pairs whose file names suggest one recording. Mark each pair, then <button onclick="save()">Save decisions</button> <span id="count"></span>.
Choices are kept in this browser until saved.</div>
<table><tr><th>Rank</th><th>Cosine</th><th>Pair</th><th>Clip A</th><th>Clip B</th><th>Decision</th><th>Note</th></tr>
{''.join(rows)}</table>
<script>
const KEY = "neardup:" + {json.dumps(str(C.META))};
let saved = {{}}; try {{ saved = JSON.parse(localStorage.getItem(KEY) || "{{}}"); }} catch (e) {{}}
function update() {{
  let n = 0;
  document.querySelectorAll("tr[data-rank]").forEach(tr => {{
    const r = tr.dataset.rank, c = tr.querySelector("input[type=radio]:checked");
    tr.classList.toggle("done", !!c); if (c) n++;
    saved[r] = {{d: c ? c.value : "", n: tr.querySelector("input[type=text]").value}};
  }});
  document.getElementById("count").textContent = n + " of {len(pairs)} marked";
  try {{ localStorage.setItem(KEY, JSON.stringify(saved)); }} catch (e) {{}}
}}
document.querySelectorAll("tr[data-rank]").forEach(tr => {{
  const s = saved[tr.dataset.rank]; if (!s) return;
  if (s.d) tr.querySelector(`input[value="${{s.d}}"]`).checked = true;
  tr.querySelector("input[type=text]").value = s.n || "";
}});
document.addEventListener("change", update); document.addEventListener("input", update); update();
function save() {{
  const q = v => '"' + String(v).replace(/"/g, '""') + '"';
  let csv = "rank,uid_a,uid_b,decision,note,decided_on\\n";
  const day = new Date().toISOString().slice(0, 10);
  document.querySelectorAll("tr[data-rank]").forEach(tr => {{
    const s = saved[tr.dataset.rank] || {{d: "", n: ""}};
    csv += [tr.dataset.rank, tr.dataset.a, tr.dataset.b, s.d, q(s.n), day].join(",") + "\\n";
  }});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([csv], {{type: "text/csv"}}));
  a.download = "near_dup_decisions.csv"; a.click();
}}
</script></body></html>"""
    write_text(out / "index.html", page)
    print(f"listening page: {out / 'index.html'} ({len(pairs)} pairs)")
    return out / "index.html"
