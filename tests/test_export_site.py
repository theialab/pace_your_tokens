"""`scripts/export_site.py`: an episode bundle bakes a conversation carrying images."""

import base64
import json

from a11.sdk import presentation

from agent.state import load_episode
from agent.records.store import Dashboard
from scripts import export_site
from test_reveal import EPISODE, detected  # noqa: F401 -- the fixture

PNG = bytes([137, 80, 78, 71, 13, 10, 26, 10, 0, 255])


class _Store:
    """An `EpisodeStore` holding one round turn whose map is a PNG."""

    async def dashboard(self, episode_id: str, _history: list) -> Dashboard:
        turn = presentation.PresentationTurn(blocks=[
            presentation.PresentationBlock(kind=presentation.BlockKind.TEXT, text="F1@(0.0,1.0)"),
            presentation.PresentationBlock(
                kind=presentation.BlockKind.IMAGE, mime_type="image/png", data=PNG,
            ),
        ])
        return Dashboard(episode=load_episode(episode_id), conversation=[turn])

    async def conversation(self, _episode_id: str) -> list:
        return []

    async def tool_calls(self, _episode_id: str) -> list:
        return []


async def test_a_bundle_bakes_an_image_bearing_conversation(detected, monkeypatch):  # noqa: F811
    monkeypatch.setattr(export_site, "EpisodeStore", _Store)

    bundle = await export_site.episode_bundle(EPISODE)

    image = bundle["dashboard"]["conversation"][0]["blocks"][1]
    assert image["mime_type"] == "image/png"
    assert base64.b64decode(image["data"]) == PNG
    assert bundle["replay"]["episode_id"] == EPISODE
    json.dumps(bundle)
