"""Write page/compare/scene<N>/timeline.js next to each timeline.json, so the page also opens from disk.

Browsers block fetch() on file:// pages; a script tag still loads. Rerun after any timeline.json changes:
    python scripts/page_timeline_js.py
"""
import json
import pathlib

for src in sorted((pathlib.Path(__file__).resolve().parent.parent / "page" / "compare").glob("scene*/timeline.json")):
    n = int(src.parent.name.removeprefix("scene"))
    data = json.dumps(json.loads(src.read_text()), separators=(",", ":"))
    out = src.with_suffix(".js")
    out.write_text(f"(window.PAGE_TIMELINES = window.PAGE_TIMELINES || {{}})[{n}] = {data};\n")
    print(out)
