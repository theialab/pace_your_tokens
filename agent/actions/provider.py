"""Resolve the model provider headers and pass them to nested actions.

Two actions nest an `a11.sdk.interact_with_llm` call -- `play_episode` and
`get_next_waypoint` -- and each needs the same four values: the provider, the model, and the
two credentials only one provider apiece reads. A11 gives a nested action every ``x-a11-``
header of its parent, so a caller that set them once reaches both; `resolve` is for the
caller that set none.

`HEADER_ENVIRONMENT` names the environment variable each header reads when the caller sets
none. A call naming no provider plays `DEFAULT_PROVIDER`; a call naming no model plays its
provider's `DEFAULT_MODELS` entry, and is refused for a provider that has none.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import a11
from a11.sdk import llm

from agent import state

#: The environment variable each provider header reads when the caller sets none. The API key
#: is not here: one variable cannot stand for every service, and `PROVIDER_KEYS` names them per
#: provider.
HEADER_ENVIRONMENT = {
    llm.LlmHeaders.PROVIDER.value: "A11_LLM_PROVIDER",
    llm.LlmHeaders.MODEL.value: "A11_LLM_MODEL",
    llm.LlmHeaders.BASE_URL.value: "A11_LLM_BASE_URL",
}

#: The provider a call naming none plays.
DEFAULT_PROVIDER = "claude_code"

#: The model a call naming none plays, by provider; other providers need the model named.
DEFAULT_MODELS = {"claude_code": "claude-opus-5-5"}

#: Environment variables holding each provider's own API key, in the order they are read.
#: A11's header is one value whatever the provider, so a key for the wrong service reads to that
#: service as an invalid key: with `gemini` selected and no key typed, an Anthropic key went to
#: Google and the run died on ``API key not valid``. `A11_LLM_API_KEY` names the key for
#: whichever provider is configured, and a provider needing none has no variable at all.
PROVIDER_KEYS = {
    "codex": (),
    "claude": ("A11_LLM_API_KEY", "ANTHROPIC_API_KEY"),
    "claude_code": ("A11_LLM_API_KEY", "ANTHROPIC_API_KEY"),
    "gpt": ("A11_LLM_API_KEY", "OPENAI_API_KEY"),
    "openai": ("A11_LLM_API_KEY", "OPENAI_API_KEY"),
    "gemini": ("A11_LLM_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY"),
    "ollama": (),
}


def header(action: a11.Action, name: str) -> str:
    """One provider header as the caller set it, what its environment variable holds, or the
    default: `DEFAULT_PROVIDER` for the provider, the provider's `DEFAULT_MODELS` entry for the
    model.

    Raises:
        StatusException: ``INVALID_ARGUMENT`` for a model neither names whose provider has no
            default model.
    """
    value = action.get_header(name, decode=True) or environment(name)
    if value:
        return value
    if name == llm.LlmHeaders.PROVIDER.value:
        return DEFAULT_PROVIDER
    if name == llm.LlmHeaders.MODEL.value:
        value = DEFAULT_MODELS.get(header(action, llm.LlmHeaders.PROVIDER.value), "")
        if not value:
            raise a11.Status(
                code=a11.StatusCode.INVALID_ARGUMENT,
                message=f"name the model {name}: set the {name} header or ${HEADER_ENVIRONMENT[name]}",
            ).to_exception()
    return value


def environment(name: str) -> str:
    """What the environment variable of header ``name`` holds, or an empty string."""
    return os.environ.get(HEADER_ENVIRONMENT[name], "")


def api_key(action: a11.Action, provider: str) -> str:
    """The API key for ``provider``: the caller's, or the first its own variables hold.

    A provider absent from `PROVIDER_KEYS` reads `A11_LLM_API_KEY` alone, so a new backend
    works from one variable without a key for another service being handed to it.
    """
    value = action.get_header(llm.LlmHeaders.API_KEY.value, decode=True)
    if value:
        return value
    for variable in PROVIDER_KEYS.get(provider, ("A11_LLM_API_KEY",)):
        found = os.environ.get(variable, "")
        if found:
            return found
    return ""


def resolved_headers(action: a11.Action) -> dict[str, str]:
    """The complete model configuration one local runner inherits from an action."""
    chosen = header(action, llm.LlmHeaders.PROVIDER.value)
    return {
        llm.LlmHeaders.PROVIDER.value: chosen,
        llm.LlmHeaders.MODEL.value: header(action, llm.LlmHeaders.MODEL.value),
        llm.LlmHeaders.API_KEY.value: api_key(action, chosen),
        llm.LlmHeaders.BASE_URL.value: header(action, llm.LlmHeaders.BASE_URL.value),
    }


def pass_down(action: a11.Action, nested: a11.Action) -> tuple[str, str]:
    """Set the four provider headers on ``nested``, and report the provider and model.

    Credentials are provider-specific: hosted backends use the API key, and custom endpoints
    use the base URL. Only non-empty credential headers are set, and the key comes from the
    resolved provider's own variables through `api_key`.
    """
    provider = header(action, llm.LlmHeaders.PROVIDER.value)
    model = header(action, llm.LlmHeaders.MODEL.value)
    nested.set_header(llm.LlmHeaders.PROVIDER.value, provider)
    nested.set_header(llm.LlmHeaders.MODEL.value, model)
    credentials = {
        llm.LlmHeaders.API_KEY.value: api_key(action, provider),
        llm.LlmHeaders.BASE_URL.value: header(action, llm.LlmHeaders.BASE_URL.value),
    }
    for name, value in credentials.items():
        if value:
            nested.set_header(name, value)
    return provider, model


#: Codex features whose tools or instructions a turn carries and no play reads, and `memories`,
#: which would carry what one thread learnt into another. Code mode stays: under the stock
#: model catalog it is how the provider's dynamic tools reach the model.
CODEX_FEATURES_OFF = (
    "apps", "browser_use", "browser_use_external", "computer_use", "goals", "hooks",
    "image_generation", "in_app_browser", "memories", "multi_agent", "plugins",
    "shell_snapshot", "shell_tool", "skill_search", "sleep_tool", "tool_suggest",
    "unified_exec", "view_image",
)

#: Codex instruction blocks a turn carries and no play reads; ``skills.include_instructions``
#: drops the list of Codex's own skills.
CODEX_INSTRUCTIONS_OFF = (
    "include_apps_instructions", "include_apps_usage_instructions",
    "include_collaboration_mode_instructions", "include_environment_context",
    "include_permissions_instructions", "include_plugin_usage_instructions",
    "include_skills_usage_instructions", "skills.include_instructions",
)

#: Model catalog fields that add Codex's own tools: code mode's exec and wait, tool search, the
#: multi-agent tools, the experimental ones and `apply_patch`. With them cleared the dynamic
#: tools reach the model as plain functions. A cached catalog entry omits
#: ``supports_parallel_tool_calls``, which Codex's bundled catalog sets; set, a request lets
#: the model make several calls a reply.
CODEX_CATALOG_TRIM = {
    "tool_mode": None, "supports_search_tool": False, "multi_agent_version": None,
    "experimental_supported_tools": [], "shell_type": "disabled",
    "apply_patch_tool_type": None, "supports_parallel_tool_calls": True,
}

#: Where `codex_catalog` writes the trimmed catalog.
CODEX_CATALOG_PATH = state.DATA_ROOT / "codex" / "model_catalog.json"

#: The empty directory Codex runs in, so no project file beside the server reaches a turn.
CODEX_CWD = state.DATA_ROOT / "codex" / "cwd"

#: The base instructions Codex runs under in place of its coding-agent prompt. A request's
#: system prompt reaches the model as developer instructions beneath them.
CODEX_BASE_INSTRUCTIONS = "You are a helpful assistant. Follow the developer instructions.\n"

#: Where `codex_config` writes `CODEX_BASE_INSTRUCTIONS`.
CODEX_INSTRUCTIONS_PATH = state.DATA_ROOT / "codex" / "base_instructions.md"


def _write_codex_file(path: Path, text: str) -> Path:
    """Write ``text`` to ``path`` atomically where it differs, and return ``path``."""
    if not path.exists() or path.read_text() != text:
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(f".{os.getpid()}.part")
        part.write_text(text)
        part.replace(path)
    return path


def codex_catalog() -> Path | None:
    """Codex's cached model catalog with `CODEX_CATALOG_TRIM` applied to every model, written
    to `CODEX_CATALOG_PATH`, or None where Codex has cached no catalog."""
    home = Path(os.environ.get("CODEX_HOME") or "~/.codex").expanduser()
    try:
        cached = json.loads((home / "models_cache.json").read_text())
        models = [{**model, **CODEX_CATALOG_TRIM} for model in cached["models"]]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return _write_codex_file(CODEX_CATALOG_PATH, json.dumps({"models": models}, indent=1))


def codex_config() -> dict[str, object]:
    """Medium reasoning in `CODEX_CWD` under `CODEX_BASE_INSTRUCTIONS`, and Codex's built-in
    tools, web search, instruction blocks and project documents off.

    The app-server takes base instructions on ``thread/start`` alone, which
    `a11.sdk.openai.interact_with_codex` does not set, so ``model_instructions_file`` names them.
    """
    overrides: dict[str, object] = {f"features.{name}": False for name in CODEX_FEATURES_OFF}
    overrides.update({name: False for name in CODEX_INSTRUCTIONS_OFF})
    overrides["web_search"] = "disabled"
    # Codex reads AGENTS.md from its working directory, the repository root a server runs in.
    overrides["project_doc_max_bytes"] = 0
    overrides["model_instructions_file"] = str(
        _write_codex_file(CODEX_INSTRUCTIONS_PATH, CODEX_BASE_INSTRUCTIONS)
    )
    if (catalog := codex_catalog()) is not None:
        overrides["model_catalog_json"] = str(catalog)
    CODEX_CWD.mkdir(parents=True, exist_ok=True)
    return {"reasoning_effort": "medium", "cwd": str(CODEX_CWD.resolve()),
            "config_overrides": overrides}


#: Claude Code's environment with the requests a session sends beside its turns, such as its
#: session-title request, turned off, and the A11 tools named as the play names them: under
#: their server's ``mcp__a11__`` prefix, a model calling `move` finds no such tool.
CLAUDE_CODE_ENV = {
    "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
    "CLAUDE_AGENT_SDK_MCP_NO_PREFIX": "1",
}

#: Claude Code session settings every gameplay call shares. A11's permission gate admits
#: prefixed names alone; the session offers no built-in tool and no server but A11's, so
#: approving every call admits the A11 tools and nothing else.
CLAUDE_CODE_CONFIG = {
    "max_turns": 1, "env": CLAUDE_CODE_ENV, "permission_mode": "bypassPermissions",
}


#: OpenRouter gameplay requests: Qwen3.8's thinking-mode sampling (its min_p 0 and presence
#: penalty 0 are the defaults), a cap of 16384 tokens on a reply (a reply repeating one call
#: runs to the provider's 131072), and routing to the cheapest provider serving an fp8 build.
OPENROUTER_PLAY = {
    "temperature": 1.0, "top_p": 0.95, "top_k": 20, "max_completion_tokens": 16384,
    "provider": {"require_parameters": True, "quantizations": ["fp8"], "sort": "price"},
}


def thinking_config(provider: str) -> dict[str, object]:
    """Reasoning settings for gameplay decisions: medium for Codex, the OpenAI API, Claude and
    OpenRouter, low for the others.

    An OpenRouter request also carries `OPENROUTER_PLAY`; `reasoning_config` leaves the
    single structured calls on the provider's defaults.

    The OpenAI API answers at low verbosity, the `default_verbosity` Codex's catalog gives
    its models, and a request names ``parallel_tool_calls`` so a reply may carry several calls,
    as `CODEX_CATALOG_TRIM` lets Codex's. A Claude Code call runs one model turn: the CLI runs that turn's tool calls and ends the
    call with its usage roll-up, where `turn.run` reads it, instead of asking the model again.
    """
    if provider == "codex":
        return codex_config()
    if provider in {"gpt", "openai"}:
        return {"reasoning_effort": "medium", "extra_body": {
            "text": {"verbosity": "low"}, "parallel_tool_calls": True,
        }}
    if provider == "claude_code":
        return {
            "thinking": True, "thinking_summaries": False, "effort": "medium", **CLAUDE_CODE_CONFIG,
        }
    if provider == "claude":
        return {"thinking": True, "thinking_summaries": False, "effort": "medium"}
    if provider == "gemini":
        return {"thinking_level": "low", "thinking_summaries": False}
    if provider == "ollama":
        return {"think": "medium"}
    if provider == "openrouter":
        return {"reasoning": {"effort": "medium"}, **OPENROUTER_PLAY}
    return {}


def reasoning_config(provider: str, max_tokens: int) -> dict[str, object]:
    """Limit a short structured decision without requesting extended reasoning.

    The OpenAI API and Claude take medium effort, named so a run records it.
    """
    if provider == "codex":
        return codex_config()
    if provider == "claude_code":
        return {"effort": "medium", **CLAUDE_CODE_CONFIG}
    if provider in {"gpt", "openai"}:
        return {"max_completion_tokens": max_tokens, "reasoning_effort": "medium"}
    if provider == "claude":
        return {"max_tokens": max_tokens, "effort": "medium"}
    if provider == "gemini":
        return {"max_output_tokens": max_tokens}
    if provider == "ollama":
        return {"think": "medium"}
    if provider == "openrouter":
        return {"max_completion_tokens": max_tokens, "reasoning": {"effort": "medium"}}
    return {}
