"""One self-contained HTML page: totals, evaluation results, and every pair with its evidence."""
import json
from html import escape
from pathlib import Path

from .pipeline import read_records

LABELS = {"judge_unsupported": "LLM judge: not supported", "evidence_not_found": "Quote not in source",
          "number_not_in_source": "Number not in source", "not_standalone": "Question needs the passage",
          "malformed": "Malformed", "duplicate": "Duplicate"}
CSS = """
:root{--bg:#f7f8f6;--card:#fff;--ink:#1d2621;--mute:#5d6a62;--line:#d9dfda;--ok:#1f7a4d;--no:#b0432f}
@media(prefers-color-scheme:dark){:root{--bg:#121613;--card:#1a201c;--ink:#e4ebe6;--mute:#98a69d;--line:#2d3630;--ok:#6cc997;--no:#ee907d}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.55 system-ui,sans-serif}
main{max-width:820px;margin:auto;padding:32px 16px 64px}h1{font-size:28px;margin:0 0 4px}h2{font-size:19px;margin:32px 0 8px}
p{margin:6px 0}.mute{color:var(--mute);font-size:14px}table{border-collapse:collapse;width:100%;font-size:15px}
td,th{text-align:left;padding:7px 10px 7px 0;border-bottom:1px solid var(--line)}td:last-child,th:last-child{text-align:right;font-variant-numeric:tabular-nums}
article{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:14px 16px;margin:10px 0}
.q{font-weight:600}.ok{color:var(--ok)}.no{color:var(--no)}blockquote{margin:8px 0;padding-left:12px;border-left:2px solid var(--line);color:var(--mute);font-size:14px}
summary{cursor:pointer;font-size:14px;color:var(--mute)}label{margin-right:16px}
body:has(#a:checked) .rej,body:has(#r:checked) .acc{display:none}
"""


def pct(r: dict) -> str:
    if r["rate"] is None:
        return "no cases"
    return f"{r['rate']:.0%} ({r['hits']}/{r['n']}; 95% CI {r['ci95'][0]:.0%}–{r['ci95'][1]:.0%})"


def table(rows: list[tuple[str, str]]) -> str:
    return "<table>" + "".join(f"<tr><td>{escape(a)}</td><td>{escape(b)}</td></tr>" for a, b in rows) + "</table>"


def write_report(out: Path) -> Path:
    def read(name):
        path = out / name
        return json.loads(path.read_text()) if path.exists() else None

    stats, human, stress, records = read("stats.json"), read("human_eval.json"), read("stress_test.json"), read_records(out)
    parts = [f"<h1>LLM QA Pipeline: results</h1><p class=mute>Model: {escape(stats['model'])}, running locally. Sources: "
             + ", ".join(escape(s) for s in stats["sources"]) + "</p><h2>Pipeline</h2>",
             table([("Passages read", str(stats["passages"])), ("Pairs generated", str(stats["generated"])),
                    ("Pairs accepted", str(stats["accepted"]))]
                   + [(f"Rejected: {LABELS.get(k, k)}", str(v)) for k, v in stats["rejected_by"].items()])]
    if human:
        parts.append("<h2>Filter compared with human labels</h2>" + table([
            ("Pairs labelled", str(human["labelled"])),
            ("Accepted pairs a human also called good", pct(human["accepted_pairs_that_are_good"])),
            ("Rejected pairs a human also called bad", pct(human["rejected_pairs_that_are_bad"]))]))
    if stress:
        parts.append("<h2>Planted errors caught</h2>" + table(
            [(kind.replace("_", " ").capitalize(), pct(v["caught_by_either"])) for kind, v in stress.items()]))
    parts.append("<h2>Every generated pair</h2><p><label><input type=radio name=f checked> All</label>"
                 "<label><input type=radio name=f id=a> Accepted</label><label><input type=radio name=f id=r> Rejected</label></p>")
    for r in records:
        status = "Accepted" if r.accepted else LABELS.get(r.rejected_by, r.rejected_by)
        parts.append(f"<article class={'acc' if r.accepted else 'rej'}><p class={'ok' if r.accepted else 'no'}>{escape(status)}</p>"
                     f"<p class=q>{escape(r.question)}</p><p>{escape(r.answer)}</p>"
                     f"<blockquote>{escape(r.evidence)}</blockquote>"
                     + (f"<p class=mute>Detail: {escape(r.detail)}</p>" if r.detail else "")
                     + f"<details><summary>Source passage</summary><p class=mute>{escape(r.passage)}</p></details></article>")
    path = out / "report.html"
    path.write_text("<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content='width=device-width,initial-scale=1'>"
                    f"<title>LLM QA Pipeline results</title><style>{CSS}</style><main>{''.join(parts)}</main></html>", encoding="utf-8")
    return path
