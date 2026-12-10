"""page_numbers.py - reads a rendered PDF of the report and finds the printed page number of
every heading, figure caption and table caption, for the contents lists."""
import json, re, subprocess, sys

pdf, ids = sys.argv[1], json.load(open(sys.argv[2]))
pages = subprocess.run(["pdftotext", "-layout", pdf, "-"], capture_output=True, text=True).stdout.split("\f")
norm = lambda s: re.sub(r"\s+", " ", s).strip()
body = []  # (printed number, lines) for pages with an arabic page number
for p in pages:
    lines = [norm(l) for l in p.splitlines() if l.strip()]
    if lines and lines[-1].isdigit():
        body.append((int(lines[-1]), lines[:-1]))
out, missing = {}, []
for e in ids["toc"]:
    hit = next((n for n, ls in body if norm(e["text"]) in ls), None)
    (out.__setitem__(e["id"], hit) if hit else missing.append(e["text"]))
for e in ids["figs"] + ids["tabs"]:
    hit = next((n for n, ls in body if any(l == e["text"] or l.startswith(e["text"] + " ") for l in ls)), None)
    (out.__setitem__(e["id"], hit) if hit else missing.append(e["text"]))
if missing:
    sys.exit("not found: " + "; ".join(missing))
print(json.dumps(out))
