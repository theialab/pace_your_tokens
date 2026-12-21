"""Export the dashboard as a self-contained page.

Each page is one HTML file: the app's script, its stylesheet, and one episode's data inlined
into the markup. It opens from ``file://`` with no server, no socket and no other file beside
it.

    python scripts/export_site.py --out site
    python scripts/export_site.py --out site --limit 20
    python scripts/export_site.py --episode <episode_id>

The script comes from ``frontend/scripts/build-standalone.mjs``, which bundles the same
components the served app renders while aliasing away the Next runtime and the socket client.
Next's own chunk loader reads each script element's ``src`` and requires it to name a file
under ``/_next/``, so a page built by ``next build`` cannot have its scripts inlined; the
standalone bundle exists for that reason. To host the app instead, run it as a server: ``npm
run build`` then ``npm start``, with ``a11 serve scripts/serve.py --ws`` behind it.

An exported page carries what the dashboard reads: the record, the conversation and the
replay its archived captures rebuild.
"""

from __future__ import annotations

import argparse
import asyncio
import html as html_escape
import json
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import a11  # noqa: E402
from a11 import status as a11_status  # noqa: E402

from agent import engine
from agent.records import replay  # noqa: E402
from agent.actions import turn  # noqa: E402
from agent.state import load_episode  # noqa: E402
from agent.records import store  # noqa: E402
from agent.records.store import EpisodeRow, EpisodeStore  # noqa: E402

FRONTEND = REPO_ROOT / "frontend"
BUNDLE = FRONTEND / "dist-standalone"


def as_json(value: object) -> object:
    """``value`` as the JSON an A11 port carries it in, bytes such as an image block's
    ``data`` in base64, so the baked page reads what the served one does."""
    return json.loads(bytes(a11.to_chunk(value).data))


async def episode_bundle(episode_id: str) -> dict[str, object]:
    """One episode's dashboard and replay, as one value."""
    episode = load_episode(episode_id)
    records = EpisodeStore()
    history = await records.conversation(episode_id)
    dashboard = await records.dashboard(episode_id, history)
    dashboard.marks = turn.marks(history)
    return {
        "dashboard": as_json(dashboard),
        "replay": as_json(
            replay.build(episode_id, episode.state, calls=store.calls_of(history))
        ),
    }


def build_bundle() -> None:
    """Build the page's script and stylesheet into ``frontend/dist-standalone``."""
    try:
        subprocess.run(
            ["node", "scripts/build-standalone.mjs"],
            cwd=FRONTEND, check=True, capture_output=True, text=True,
        )
    except FileNotFoundError as exc:
        raise a11.Status(
            code=a11.StatusCode.FAILED_PRECONDITION,
            message="node is not on PATH; the export needs it to build the page",
        ).to_exception() from exc
    except subprocess.CalledProcessError as exc:
        raise a11.Status(
            code=a11.StatusCode.INTERNAL,
            message=f"the page bundle failed to build:\n{exc.stderr or exc.stdout}",
        ).to_exception() from exc
    for name in ("app.js", "app.css"):
        if not (BUNDLE / name).is_file():
            raise a11.Status(
                code=a11.StatusCode.INTERNAL, message=f"the bundle wrote no {name}"
            ).to_exception()


def page(title: str, payload: dict[str, object], episode_id: str | None) -> str:
    """One self-contained page: the data, the stylesheet and the script, in that order."""
    script = (BUNDLE / "app.js").read_text()
    style = (BUNDLE / "app.css").read_text()
    # `</script` inside a script element ends it, so both the data and the bundle are escaped
    # against a category name or a room label that happens to contain one.
    data = json.dumps(payload, separators=(",", ":")).replace("</", "<\\/")
    selected = "undefined" if episode_id is None else json.dumps(episode_id)
    bundle = script.replace("</script", "<\\/script")
    return (
        "<!DOCTYPE html>\n"
        '<html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>{html_escape.escape(title)}</title>"
        f"<style>{style}</style>"
        f"<script>globalThis.__A11_BAKED__={data};globalThis.__A11_PAGE__={selected};</script>"
        '</head><body><div id="root"></div>'
        f"<script>{bundle}</script>"
        "</body></html>\n"
    )


def write_pages(destination: Path, rows: list[EpisodeRow], bundles: dict[str, dict[str, object]]) -> list[Path]:
    """Write the index and one page per episode. Returns what was written.

    ``destination/episodes`` is cleared first, so a page from an earlier export with a
    different episode set does not survive beside this one.
    """
    if (destination / "episodes").exists():
        shutil.rmtree(destination / "episodes")
    destination.mkdir(parents=True, exist_ok=True)
    index = [json.loads(row.model_dump_json()) for row in rows]
    written = [destination / "index.html"]
    written[0].write_text(page("episodes", {"index": index}, None))
    for row in rows:
        target = destination / "episodes" / f"{row.episode_id}.html"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            page(row.episode_id, {"index": index, row.episode_id: bundles[row.episode_id]}, row.episode_id)
        )
        written.append(target)
    return written


async def gather(episode_ids: list[str]) -> tuple[list[EpisodeRow], dict[str, dict[str, object]]]:
    """The rows to list and the data to bake, for the episodes named."""
    wanted = set(episode_ids)
    rows = [row for row in await EpisodeStore().list_episodes() if row.episode_id in wanted]
    bundles = {row.episode_id: await episode_bundle(row.episode_id) for row in rows}
    return rows, bundles


def _chosen(args: argparse.Namespace) -> list[str]:
    """The episode ids to export, from the flags given."""
    if args.episode:
        return list(args.episode)
    rows = asyncio.run(EpisodeStore().list_episodes())
    kept = [
        row.episode_id
        for row in rows
        if args.dataset is None or row.dataset == args.dataset
    ]
    return kept[: args.limit]


def main(argv: list[str]) -> int:
    """Export the dashboard. Returns a process exit code."""
    parser = argparse.ArgumentParser(prog="python scripts/export_site.py", description=__doc__)
    parser.add_argument("--out", default="site", help="Where to write the pages.")
    parser.add_argument("--episode", action="append", default=[], help="Export this episode; repeatable.")
    parser.add_argument("--dataset", default=None, help="Keep only episodes from this dataset.")
    parser.add_argument("--limit", type=int, default=25, help="Stop after this many episodes.")
    args = parser.parse_args(argv[1:])

    try:
        episode_ids = _chosen(args)
        if not episode_ids:
            print("no episodes matched", file=sys.stderr)
            return 1
        for episode_id in episode_ids:
            engine.load_state(episode_id)  # raises NOT_FOUND before anything is built
        rows, bundles = asyncio.run(gather(episode_ids))
        build_bundle()
        written = write_pages(Path(args.out).expanduser(), rows, bundles)
    except a11_status.StatusException as exc:
        print(f"{exc.status.code.name}: {exc.status.message}", file=sys.stderr)
        return 1
    for target in written:
        print(f"{target}  {target.stat().st_size / 1_000_000:.1f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
