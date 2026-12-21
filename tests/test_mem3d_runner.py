"""3D-Mem plays benchmark episodes as GOAT-Bench tasks through the shared container."""

import json
from types import SimpleNamespace

import pytest

from baselines import container
from baselines.mem3d import runner
from baselines.msgnav import runner as msgnav
from agent import benchmarks
from agent.state import BenchmarkEpisode, EpisodeState, GraphState, LiveState


def _state() -> EpisodeState:
    return EpisodeState(
        dataset="HM3D-Live",
        house="00001-fakehouse",
        seed=1,
        benchmark_episode=BenchmarkEpisode(split="val_unseen", index=3),
        live=LiveState(),
        graph=GraphState(location=""),
    )


@pytest.mark.parametrize(("reason", "closer"), [
    ("snapshot reached", "model"), ("step budget", "budget"), ("action limit", "budget"),
    ("query_vlm_for_response failed", "stall"),
])
def test_a_3d_mem_stop_names_who_closed_the_task(reason, closer) -> None:
    assert runner.METHOD.closed_by(reason) == closer


def test_3d_mem_plays_under_the_action_limit_and_msgnav_to_its_own_budget() -> None:
    assert runner.METHOD.caps_actions and not msgnav.METHOD.caps_actions


def test_3d_mem_runs_its_own_source_against_the_bridge(monkeypatch, tmp_path) -> None:
    state = _state()
    root = tmp_path / "hm3d"
    downloads, assets, mirror = tmp_path / "downloads", tmp_path / "assets", root / "val"
    for folder in (downloads, assets, mirror):
        folder.mkdir(parents=True)
    linked = {}
    for key in container.backface.LINKED:
        (downloads / key).touch()
        (assets / key).symlink_to(downloads / key)
        (mirror / key).symlink_to(assets / key)
        linked[key] = str(mirror / key)
    monkeypatch.setattr(container.backface, "ROOT", root)
    monkeypatch.setattr(container.backface, "patched_paths", lambda _house: {
        **linked,
        "glb": str(root / "val" / state.house / "TEEsavR23oF.basis.glb"),
        "scene_dataset_config": str(root / "hm3d.scene_dataset_config.json"),
    })
    monkeypatch.setattr(container.world, "scene_id", lambda *_args: "scene")
    monkeypatch.setattr(
        container.sim, "body_navmesh_path", lambda *_args: SimpleNamespace(name="body.navmesh"),
    )
    monkeypatch.setattr(container, "CACHE", tmp_path / "cache")

    command = container.docker_command(
        runner.METHOD, state, tmp_path, "run", "http://127.0.0.1:9/v1", "model", '"device=2"',
    )

    assert "MEM3D_BASE_URL=http://127.0.0.1:9/v1" in command
    assert command[command.index("--gpus") + 1] == '"device=2"'
    assert f"{runner.SOURCE}:/opt/mem3d:ro" in command
    assert f"{downloads.resolve()}:{downloads.resolve()}:ro" in command
    assert command[command.index("-w") + 1] == "/opt/mem3d"
    assert "GOAL_PICTURES=/goal_pictures" not in command
    assert command[-6:] == [
        "python", "run_goatbench_evaluation.py", "-cf", "cfg/eval_goatbench.yaml",
        "-o", "/work/override.yaml",
    ]
    settings = json.loads((tmp_path / "override.yaml").read_text())
    assert settings["planner"] == {"final_observe_distance": benchmarks.APPROACH_STANDOFF_M}
    assert settings["scene_dir"] == f"/hm3d/val/{state.house}"
    assert settings["navmesh_path"] == "/navmesh/body.navmesh"

    state.benchmark_episode = BenchmarkEpisode(benchmark="goat", split="val_unseen", index=2)
    command = container.docker_command(
        runner.METHOD, state, tmp_path, "run", "http://127.0.0.1:9/v1", "model", '"device=2"',
    )
    assert f"{container.chains.GOAL_PICTURES / 'val_unseen'}:/goal_pictures:ro" in command
    assert "GOAL_PICTURES=/goal_pictures" in command
