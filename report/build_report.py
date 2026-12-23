"""Build report/report.pdf and report/poster.pdf from the HTML sources in report/src and the tables in results/.

    python scripts/make_figures.py && python report/build_report.py

{{table:NAME}} and {{v:dataset|method|column}} in the sources are filled from results/tables, so the text and the
results cannot drift apart. Needs Chrome or Chromium (set CHROME to its path if it is not found).
"""
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
TABLES = HERE.parent / "results" / "tables"
PCT = {"top1", "recall@5", "mrr", "share", "accepted_known_at_5pct_false_alarms", "correct_and_accepted_at_5pct"}


def number(col, v):
    if pd.isna(v):
        return "n/a"
    if col in PCT:
        return f"{100 * v:.1f}"
    if col in ("auroc",):
        return f"{v:.2f}"
    return f"{v:,.0f}" if v >= 10 else f"{v:.1f}"


def table_main():
    d = pd.read_csv(TABLES / "e1_main.csv")
    out = []
    for name, g in d[d["dataset"] != "Controlled set"].groupby("dataset", sort=False):
        best = {c: g[c].max() for c in ("top1", "recall@5", "mrr", "auroc")}
        rows = []
        for _, r in g.iterrows():
            cells = [f"<td>{'<b>' if r[c] == best[c] else ''}{number(c, r[c])}{'</b>' if r[c] == best[c] else ''}</td>" for c in best]
            cells += [f"<td>{'' if 'no RANSAC' in r['method'] or r['method'] == 'Random' else number(c, r[c])}</td>" for c in ("query_ms", "mb_per_1k")]
            rows.append(f"<tr><th>{r['method']}</th>{''.join(cells)}</tr>")
        out.append(f"<table><caption>{name}: {int(g['n_known'].iloc[0])} known queries</caption><thead><tr><th>Method</th><th>Top-1 (%)</th>"
                   "<th>Recall@5 (%)</th><th>MRR (%)</th><th>AUROC</th><th>ms / query</th><th>MB / 1k images</th></tr></thead>"
                   f"<tbody>{''.join(rows)}</tbody></table>")
    return "".join(out)


def table_revisitop():
    d = pd.read_csv(TABLES / "revisitop.csv")
    cols = ["roxf_E", "roxf_M", "roxf_H", "rpar_E", "rpar_M", "rpar_H"]
    best = d[cols].max()
    rows = "".join(f"<tr><th>{r['method']}</th>" + "".join(
        "<td>n/a</td>" if pd.isna(r[c]) else f"<td>{'<b>' if r[c] == best[c] else ''}{100 * r[c]:.1f}{'</b>' if r[c] == best[c] else ''}</td>"
        for c in cols) + "</tr>" for _, r in d.iterrows())
    head = "".join(f"<th>{s} {p}</th>" for s in ("ROxford", "RParis") for p in ("Easy", "Medium", "Hard"))
    return ("<table><caption>mAP (%) on the Revisited benchmarks, 70 queries each</caption><thead><tr><th>Method</th>"
            f"{head}</tr></thead><tbody>{rows}</tbody></table>")


def table_generic(name):
    d = pd.read_csv(TABLES / f"{name}.csv")
    head = "".join(f"<th>{c}</th>" for c in d.columns)
    body = "".join("<tr>" + "".join(f"<{'th' if i == 0 else 'td'}>{v if isinstance(v, str) else number(c, v)}</{'th' if i == 0 else 'td'}>"
                                    for i, (c, v) in enumerate(r.items())) + "</tr>" for _, r in d.iterrows())
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def value(spec):
    dataset, method, col = (spec.split("|") + ["top1"])[:3]
    if dataset == "roxpar":                              # {{v:roxpar|method|roxf_M}}
        d = pd.read_csv(TABLES / "revisitop.csv")
        return f"{100 * d[d['method'] == method][col].iloc[0]:.1f}"
    if dataset == "e5":
        d = pd.read_csv(TABLES / "e5_rejection.csv")
        return number(col, d[(d["dataset"] == "Landmarks (GLDv2 subset)") & (d["method"] == method)][col].iloc[0])
    if dataset == "e4":
        m, n = method.split("@")
        d = pd.read_csv(TABLES / "e4_scaling.csv")
        v = d[(d["method"] == m) & (d["n_refs"] == int(n))][col].iloc[0]
        return f"{v:.0f}" if col == "top1" else number(col, v)
    if dataset == "e2":
        m, c, lev = method.split("@")
        d = pd.read_csv(TABLES / "e2_robustness.csv")
        return f"{100 * d[(d['condition'] == c) & (d['level'] == float(lev))][m].iloc[0]:.0f}"
    if dataset == "e3":
        m, p, x = method.split("@")
        d = pd.read_csv(TABLES / "e3_sweeps.csv", dtype={"value": str})
        return number(col, d[(d["method"] == m) & (d["parameter"] == p) & (d["value"] == x)][col].iloc[0])
    if dataset.startswith("complementarity"):
        d = pd.read_csv(TABLES / f"{dataset}.csv")
        v = d[d["outcome"].str.startswith(method)][col].iloc[0]
        return str(int(v)) if col == "n" else number(col, v)
    d = pd.read_csv(TABLES / "e1_main.csv")
    return number(col, d[d["dataset"].str.startswith(dataset) & (d["method"] == method)][col].iloc[0])


def fill(html):
    html = re.sub(r"\{\{table:(\w+)\}\}", lambda m: table_main() if m[1] == "main" else table_revisitop() if m[1] == "revisitop" else table_generic(m[1]), html)
    return re.sub(r"\{\{v:([^}]+)\}\}", lambda m: value(m[1]), html)


def chrome():
    for c in [os.environ.get("CHROME"), "google-chrome", "chromium", "chromium-browser", "chrome",
              "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome", r"C:\Program Files\Google\Chrome\Application\chrome.exe"]:
        if c and (shutil.which(c) or Path(c).exists()):
            return c
    raise SystemExit("Chrome / Chromium not found: set the CHROME environment variable")


def main():
    for name in ("summary", "report", "poster"):
        src = HERE / "src" / f"{name}.html"
        if not src.exists():
            continue
        built = HERE / "src" / f"_{name}.html"
        built.write_text(fill(src.read_text(encoding="utf-8")), encoding="utf-8")
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run([chrome(), "--headless", "--no-sandbox", "--disable-gpu", f"--user-data-dir={tmp}", "--no-pdf-header-footer",
                            f"--print-to-pdf={HERE / (name + '.pdf')}", built.as_uri()], check=True, capture_output=True)
        built.unlink()
        print("wrote", HERE / f"{name}.pdf")


if __name__ == "__main__":
    main()
