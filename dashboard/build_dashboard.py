"""Build a self-contained dashboard.html by injecting the data bundle into the
template. Run after `run_demo.py`. Keeps the dashboard fully offline-capable
(no fetch, no backend needed) — critical for a reliable live demo.

    python dashboard/build_dashboard.py
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
TEMPLATE = os.path.join(HERE, "dashboard.template.html")
BUNDLE = os.path.join(ROOT, "outputs", "dashboard_data.json")
OUT = os.path.join(HERE, "dashboard.html")

MARKER = "/*__DATA__*/ null"


def main():
    with open(TEMPLATE) as f:
        html = f.read()
    with open(BUNDLE) as f:
        data = json.load(f)
    payload = json.dumps(data, separators=(",", ":"))
    if MARKER not in html:
        raise SystemExit("data marker not found in template")
    html = html.replace(MARKER, payload, 1)
    with open(OUT, "w") as f:
        f.write(html)
    kb = os.path.getsize(OUT) / 1024
    print(f"built {OUT} ({kb:.0f} KB, self-contained)")


if __name__ == "__main__":
    main()
