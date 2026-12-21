"""Bind one episode to the actions that play it.

An `EpisodeSession` holds an episode id, its action registry, and its native conversation store.
`agent.actions.play_episode` gives one to a model; tests and scripts drive one
directly.

```python
session = await EpisodeSession.open(NewEpisode(dataset="HM3D-Live", house="<scene_id>"))
outcome = await session.call("move", request={"face": "left", "reason": "survey"})
print(outcome.report)
```

`call` runs one action to completion and returns the value on its first output port. It closes
unspecified input ports, allowing optional empty streams to complete.

Every call runs inside
`agent.engine.pinned`, so a call naming another episode is refused with
``PERMISSION_DENIED`` in `engine.episode_dir`, including model calls. A request's
``episode_id`` defaults to the pinned episode, so `EpisodeSession.tool_definitions` leaves it
out and a model call omits it; `call` fills it for a direct caller.

An action whose one model-filled input is a model port, as every playable action's
``request``, is offered flat: its definition is that model's schema, and a call sending the
fields beside the port reaches it nested, as `flat_params` maps it.

A playing model receives `move` and
`finish`, beside the `recall`, `path` and `reveal` its `EpisodeState.settings` offers;
`reveal` only where the episode reveals. A setting leaving ``notes`` out withholds `note`, and `engine.note` refuses notes sent
there.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import logging
from collections.abc import Sequence
from typing import Any

import a11
import pydantic
from a11.sdk import llm
from a11.sdk.llm_tools import runner

from agent import engine, types
# Aliased: `actions` is also this class's own parameter name.
from agent import actions as action_registry
from agent.actions.skills import finish as finish_action
from agent.episode import queries
from agent.records.store import Dashboard, EpisodeStore


#: Where a substituted episode id is reported. A11 routes an action's own log through its port;
#: this is the session's own bookkeeping, before any action runs.
_log = logging.getLogger(__name__)


class EpisodeSession:
    """One episode, its action registry, and its durable log.

    ``model_views`` keeps typed views out of model results. Direct callers can still read the
    typed projection from its port.

    ``taking`` names the actions the turn in play takes, or None for every one offered. A turn
    offers the same tools throughout a conversation, so a provider resumes its thread and its
    cached prefix, and a call outside ``taking`` is refused instead.
    """

    def __init__(
        self,
        episode_id: str,
        store: EpisodeStore | None = None,
        actions: Sequence[str] = action_registry.PLAYABLE,
        model_views: bool = False,
    ) -> None:
        engine.episode_dir(episode_id)  # a session over an episode that is not there is an error
        self.episode_id = episode_id
        self.store = store or EpisodeStore()
        # The withheld actions are left out whoever asked for them: the registry a tool call
        # runs on has no handler for them either.
        state = engine.load_state(episode_id)
        setting = state.setting
        withheld = (*setting.withheld(), "move" if setting.steps else "step")
        if "notes" in withheld:
            withheld = (*withheld, *action_registry.NOTES_ONLY)
        if not queries.verifies(state):
            withheld = (*withheld, *action_registry.REVEAL_ONLY)
        if state.live.perception != "detector":
            withheld = (*withheld, *action_registry.DETECTOR_ONLY)
        self.action_names = [name for name in actions if name not in withheld]
        self.hidden_fields = (
            "episode_id", *withheld, *(("answer",) if setting.steps else ()))
        self.answer_text = (
            None if state.setting.accepts("object") else finish_action.ANSWER_POINT
        )
        self.finish_text = finish_action.walks_text(state.setting)
        self.taking: list[str] | None = None
        self.registry = action_registry.build_episode_registry(
            episode_id,
            self.action_names,
            topdown=model_views,
            taking=lambda: self.taking,
        )
        self.offered = list(self.action_names)

    @classmethod
    async def open(
        cls,
        spec: types.NewEpisode,
        store: EpisodeStore | None = None,
        actions: Sequence[str] = action_registry.PLAYABLE,
    ) -> "EpisodeSession":
        """Start a fresh episode and take a session on it."""
        opened = engine.open_episode(spec)
        return cls(opened.episode_id, store=store, actions=actions)

    def tool_definitions(self, names: Sequence[str] | None = None) -> list[dict[str, Any]]:
        """Everything this session offers, as a model sees it.

        Each definition omits ``episode_id``: `types.EpisodeId` defaults it to the episode the
        registry is bound to, so a model sends nothing the session already holds. Each
        omits ``notes`` too where the setting leaves notes out.

        An input port carrying a frame is left out. A model reads an image as a picture and
        holds no bytes to send back, so a definition asking for one can only be filled with
        something invented. Such a port renders its own frame when left empty, and a page, which
        holds the bytes, still fills it.

        A streaming input port is left out as well: a tool call fills each port once, and
        walk's ``control_events`` is the dashboard's. An action left with one port that
        `model_port` names reads as that port's model, its fields at the top level. Every
        ``title`` is dropped, since each repeats its property's name, and so is a ``$defs``
        entry nothing else references.
        """
        offered = self.offered if names is None else names
        definitions = runner.get_tool_definitions(self.registry, offered)
        return [
            _compact(self._described(self._flat(types.without_fields(
                self._without_unfilled_ports(item), self.hidden_fields,
            ))))
            for item in definitions
        ]

    def _described(self, definition: dict[str, Any]) -> dict[str, Any]:
        """``definition`` with `finish`'s ``answer`` described as a point where the setting
        takes no object target, and `finish` as walking to an object answer where it takes
        object targets, `finish_action.walks_text`."""
        if definition["name"] == "finish":
            definition = {**definition, "description": self.finish_text}
        properties = definition["input_schema"]["properties"]
        if self.answer_text and definition["name"] == "finish" and "answer" in properties:
            properties["answer"] = {**properties["answer"], "description": self.answer_text}
        return definition

    def _flat(self, definition: dict[str, Any]) -> dict[str, Any]:
        """``definition`` with its `model_port` model as the whole input schema."""
        port = model_port(self.registry.get_schema(definition["name"]))
        inputs = definition.get("input_schema") or {}
        if port is None or list(inputs.get("properties") or {}) != [port.name]:
            return definition
        definitions = inputs.get("$defs") or {}
        model = inputs["properties"][port.name]
        if "$ref" in model:
            model = definitions[model["$ref"].rsplit("/", 1)[-1]]
        if port.name in (model.get("properties") or {}):
            return definition
        flat = {**model, "$defs": definitions} if definitions else dict(model)
        return {**definition, "input_schema": flat}

    def _without_unfilled_ports(self, definition: dict[str, Any]) -> dict[str, Any]:
        """``definition`` with every ``image/*`` and streaming input port dropped."""
        try:
            schema = self.registry.get_schema(definition["name"])
        except Exception:  # noqa: BLE001 -- a name without a schema keeps its definition
            return definition
        frames = {name for name, port in schema.inputs.items() if not _model_fills(port)}
        if not frames:
            return definition
        inputs = dict(definition.get("input_schema") or {})
        inputs["properties"] = {
            name: value
            for name, value in (inputs.get("properties") or {}).items()
            if name not in frames
        }
        required = [name for name in inputs.get("required", []) if name not in frames]
        if required:
            inputs["required"] = required
        else:
            inputs.pop("required", None)
        return {**definition, "input_schema": inputs}

    def allowed_actions(self, names: Sequence[str] | None = None) -> str:
        """The ``x-a11-allowed-llm-actions`` value authorising exactly what this session
        offers."""
        return "|".join(self.offered if names is None else names)

    async def call(self, action_name: str, **inputs: Any) -> Any:
        """Run one action and return the value on its first *required* unary output port.

        `look` answers on four unary ports, but only `outcome` is required. `call_ports` returns
        every port for callers that need the frames.
        """
        ports = await self.call_ports(action_name, **inputs)
        schema = self.registry.get_schema(action_name)
        for name, value in ports.items():
            port = schema.outputs.get(name)
            if port is not None and port.required and port.unary:
                return value
        return next(iter(ports.values()))

    async def call_ports(self, action_name: str, **inputs: Any) -> dict[str, Any]:
        """Run one action and return every output port's value, unary ports first.

        ``inputs`` are written to the ports named by their keys; a sequence goes onto a
        streaming port one value at a time. Every other declared input is closed empty.
        Each output is drained as it fills, since an undrained port stalls its producer.
        """
        if action_name not in self.action_names:
            raise a11.Status(
                code=a11.StatusCode.PERMISSION_DENIED,
                message=(
                    f"{action_name!r} is not among this session's actions:"
                    f" {', '.join(self.action_names)}"
                ),
            ).to_exception()
        action = self.registry.make_action(action_name)
        schema = action.get_schema()
        unknown = [name for name in inputs if name not in schema.inputs]
        if unknown:
            raise a11.Status(
                code=a11.StatusCode.INVALID_ARGUMENT,
                message=f"{action_name} takes no {', '.join(unknown)}",
            ).to_exception()
        inputs = self._addressed(schema, inputs)

        with engine.pinned(self.episode_id):
            return await self._drive(action, schema, inputs, action_name)

    def _addressed(self, schema: a11.ActionSchema, inputs: dict[str, Any]) -> dict[str, Any]:
        """``inputs`` with this session's episode named on the port that carries it.

        The port is ``request``. A port with no Python model to build from reads a plain
        mapping.
        """
        port = schema.inputs.get("request")
        if port is None:
            return inputs
        given = inputs.get(port.name)
        if given is None:
            named = (
                port.typeinfo(episode_id=self.episode_id)
                if port.typeinfo is not None
                else {"episode_id": self.episode_id}
            )
            return {**inputs, port.name: named}
        if isinstance(given, dict):
            self._note_other_episode(str(given.get("episode_id") or ""))
            return {**inputs, port.name: {**given, "episode_id": self.episode_id}}
        self._note_other_episode(str(getattr(given, "episode_id", "") or ""))
        return {
            **inputs,
            port.name: given.model_copy(update={"episode_id": self.episode_id}),
        }

    def _note_other_episode(self, named: str) -> None:
        """Log a call that named another episode, since this session played its own."""
        if named and named != self.episode_id:
            _log.warning(
                "a call named episode %r; this session plays %r and played that",
                named,
                self.episode_id,
            )

    async def _drive(
        self,
        action: a11.Action,
        schema: a11.ActionSchema,
        inputs: dict[str, Any],
        action_name: str,
    ) -> dict[str, Any]:
        """Feed every input, read every output, and wait for the call."""
        action.run()
        try:
            for name, port in schema.inputs.items():
                if port.autofills:
                    continue
                node = action[name]
                value = inputs.get(name)
                if value is None:
                    await node.close()
                elif port.unary:
                    await node.finalize(value)
                else:
                    for item in value:
                        await node.put(item)
                    await node.finalize()
        except Exception as exc:
            raise a11.Status(
                code=a11.StatusCode.INTERNAL, message=f"cannot feed {action_name}: {exc}"
            ).to_exception() from exc

        names = sorted(schema.outputs, key=lambda name: not schema.outputs[name].unary)
        # One read per output port, so each gathered coroutine owns a different node.
        values = await asyncio.gather(*(self._read(action, schema, name) for name in names))
        await action.wait()
        return dict(zip(names, values))

    @staticmethod
    async def _read(action: a11.Action, schema: a11.ActionSchema, name: str) -> Any:
        """One output port's whole value: the single value of a unary port, the list of a
        stream.

        A closed optional unary port reads as ``None``. `look` closes ``view_cone`` and
        ``capture`` where it captured nothing new.
        """
        port = schema.outputs[name]
        node = action[name]
        if port.unary:
            return await node.consume(port.typeinfo, allow_none=not port.required)
        if port.typeinfo is not None:
            # Empty patterns accept writer mimetypes for model ports.
            node.set_expected_types("", port.typeinfo)
        return [value async for value in node.iter_values()]

    async def record(self, interactions: Sequence[llm.Interaction]) -> str | None:
        """Record this episode's model conversation. Replaying the whole history appends only
        what is new."""
        return await self.store.record_conversation(self.episode_id, interactions)

    async def dashboard(self) -> Dashboard:
        """The episode's record, view, steps and conversation, as one serialisable value."""
        return await self.store.dashboard(self.episode_id)


def _model_fills(port: a11.ActionPortSchema) -> bool:
    """Whether a model's tool call fills ``port``: a unary port carrying no frame."""
    return port.unary and not str(getattr(port, "type", "") or "").startswith("image/")


def model_port(schema: a11.ActionSchema) -> a11.ActionPortSchema | None:
    """The one input port a model fills in ``schema``, where its type is a pydantic model.

    ``None`` where a model fills several ports, or one carrying no model.
    """
    filled = [port for port in schema.inputs.values()
              if not port.autofills and _model_fills(port)]
    if len(filled) != 1:
        return None
    typeinfo = filled[0].typeinfo
    if isinstance(typeinfo, type) and issubclass(typeinfo, pydantic.BaseModel):
        return filled[0]
    return None


def flat_params(params: Any, schema: a11.ActionSchema) -> Any:
    """A tool call's ``params`` with every name that is not an input port nested under
    `model_port`.

    A call that names the port beside such names has them joined into it, the port's own
    fields kept where both name one. ``params`` stay as given where the action has no such
    port, where they name only ports, unless the port is required and absent, and where the
    port's value is not an object.
    """
    port = model_port(schema)
    if port is None or not isinstance(params, dict):
        return params
    fields = {name: value for name, value in params.items() if name not in schema.inputs}
    if port.name in params:
        given = params[port.name]
        if not fields or not isinstance(given, dict):
            return params
        fields = {**fields, **given}
    elif not fields and not port.required:
        return params
    ports = {
        name: value for name, value in params.items()
        if name in schema.inputs and name != port.name
    }
    return {**ports, port.name: fields}


_create_call = llm.ActionCallAdapter.create


def _create_flat_call(tool_call: llm.ToolCall, schema: a11.ActionSchema) -> llm.ActionCallAdapter:
    # A11 maps a call's params onto ports by name; until it maps a flat call onto a
    # sole model port itself (draft issue "Offer an action with one unary model
    # input as a flat tool"), every provider's calls pass through `flat_params` here.
    params = flat_params(tool_call.params, schema)
    if params is not tool_call.params:
        tool_call = dataclasses.replace(tool_call, params=params)
    return _create_call(tool_call, schema)


llm.ActionCallAdapter.create = staticmethod(_create_flat_call)


def _compact(value: Any, names: bool = False) -> Any:
    """A tool definition without ``title`` keys or unreferenced ``$defs`` entries.

    ``names`` marks a ``properties`` mapping, whose keys are field names, ``title`` included.
    """
    if isinstance(value, list):
        return [_compact(item) for item in value]
    if not isinstance(value, dict):
        return value
    kept = {key: _compact(item, key == "properties" and not names)
            for key, item in value.items() if names or key != "title"}
    if isinstance(kept.get("$defs"), dict):
        rest = json.dumps({key: item for key, item in kept.items() if key != "$defs"})
        definitions = kept["$defs"]
        used = {name for name in definitions if f'"#/$defs/{name}"' in rest}
        # A kept definition may reference another one.
        while extra := {name for name in definitions if name not in used and any(
                f'"#/$defs/{name}"' in json.dumps(definitions[other]) for other in used)}:
            used |= extra
        kept["$defs"] = {name: item for name, item in definitions.items() if name in used}
        if not kept["$defs"]:
            del kept["$defs"]
    return kept
