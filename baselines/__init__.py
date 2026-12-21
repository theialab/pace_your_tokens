"""Benchmark methods kept outside the importable agent package.

`Method` names a containerised baseline for `baselines.container`. It imports nothing from
`agent`, whose import reaches the runners that build one.
"""

from __future__ import annotations

import dataclasses
import fcntl
import re
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from agent.state import ClosedBy

#: The ``stop_reason`` of a task that spends its steps without a stop.
BUDGET_REASON = "step budget"

#: The ``stop_reason`` of a task a runner stops at `metrics.MAX_ACTIONS` robot actions.
ACTION_LIMIT_REASON = "action limit"


@dataclasses.dataclass(frozen=True)
class Method:
    """One containerised baseline.

    ``name`` names its log entries, ``<name>_step``, and prefixes its work directory,
    container and endpoint variables (``<NAME>_BASE_URL``); ``label`` names it in reasons.
    ``source`` mounts at ``/opt/<name>``, where `baselines.container.SCRIPT` runs.
    ``stop_reason`` is the method's own stop. ``caps_actions`` says its runner stops a task at
    `metrics.MAX_ACTIONS` robot actions, as the replay counts them, so its episode plays under
    that limit; any other plays to its own step budget.
    """

    name: str
    label: str
    source: Path
    stop_reason: str
    caps_actions: bool = False

    def closed_by(self, stop_reason: str) -> ClosedBy:
        """Who ended a task the method stopped on ``stop_reason``: the method itself, its step
        budget or action limit, or a failure that stalled it."""
        if stop_reason == self.stop_reason:
            return "model"
        return "budget" if stop_reason in (BUDGET_REASON, ACTION_LIMIT_REASON) else "stall"


def apply_patch(source: Path) -> None:
    """Apply the patch beside submodule ``source`` (``msgnav.patch`` for ``MSGNav``,
    ``3d-mem.patch`` for ``3D-Mem``) to its checkout unless it is applied already.

    Upstream MSGNav hardcodes an API key that the patch removes; the patch names it
    ``YOUR_OPENAI_KEY``, so the key is first replaced by that placeholder in an unpatched checkout.
    Concurrent callers take turns on a lock over the patch file. `scripts/setup_baselines.py`
    fetches the submodules.
    """
    patch = source.parent / f"{source.name.lower()}.patch"
    if not (source / ".git").exists():
        raise RuntimeError(f"{source} is not checked out; run scripts/setup_baselines.py")
    with patch.open() as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        git = ["git", "-C", str(source), "apply"]
        if subprocess.run([*git, "--reverse", "--check", str(patch)], capture_output=True).returncode:
            _redact_key(source / "src" / "explore_utils_concept.py")
            subprocess.run([*git, str(patch)], check=True)


def _redact_key(path: Path) -> None:
    """Replace a hardcoded ``OPENAI_KEY = "sk-..."`` in ``path`` with ``YOUR_OPENAI_KEY``."""
    if path.exists():
        text = path.read_text()
        redacted = re.sub(r'^OPENAI_KEY = "sk-[^"]*"$', 'OPENAI_KEY = "YOUR_OPENAI_KEY"', text,
                          flags=re.MULTILINE)
        if redacted != text:
            path.write_text(redacted)
