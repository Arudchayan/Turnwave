"""Route a transcribed turn without adding another acoustic model.

LFM3 remains the voice. Deterministic local tools stay in front of this
router. A turn that asks for web search or a harder answer can go to the
pluggable underneath client. When that client is missing, has no
credentials, or does not answer, the caller speaks one fixed notice and
does not ask LFM3 to invent the reply.
"""
from __future__ import annotations

import os
import re
from typing import Mapping

from agent import AgentClient, AgentError


UNDERNEATH_NOTICE = "No underneath model is configured."
UNDERNEATH_FAILURE_NOTICE = (
    "The underneath model did not answer, so I will not invent one."
)

_SEARCH_REQUEST = re.compile(
    r"\b(?:"
    r"search(?:\s+the\s+web|\s+online|\s+for)?"
    r"|look\s+(?:this\s+|that\s+|it\s+)?up"
    r"|google"
    r"|browse(?:\s+the\s+web)?"
    r"|web\s+search"
    r"|latest\s+news"
    r"|news\s+about"
    r"|current\s+events"
    r"|who\s+won"
    r"|stock\s+price"
    r"|share\s+price"
    r")\b",
    re.IGNORECASE,
)
_HARDER_REQUEST = re.compile(
    r"\b(?:"
    r"write\s+(?:me\s+)?(?:a|an|the)\s+(?:function|script|program|class|parser|api)"
    r"|debug\s+(?:this|the|my)"
    r"|prove\s+that"
    r"|step[\s-]by[\s-]step\s+proof"
    r"|design\s+(?:a|an|the)\s+(?:system|architecture|api|schema)"
    r"|software\s+architecture"
    r"|reason\s+(?:carefully|through)"
    r"|think\s+(?:carefully|step\s+by\s+step)"
    r"|consult\s+(?:an?\s+)?expert"
    r"|in[\s-]depth\s+(?:analysis|answer|explanation)"
    r"|harder\s+(?:answer|question|problem)"
    r")\b",
    re.IGNORECASE,
)

_ABSENT = ("", "0", "false", "no", "off", "none", "local")


def needs_underneath(text: str) -> bool:
    """True when the transcript asks for search or a harder answer.

    Ordinary conversation and the deterministic tool phrases stay False.
    This is a keyword gate, not a second model.
    """
    cleaned = " ".join(str(text or "").split())
    if not cleaned:
        return False
    return bool(_SEARCH_REQUEST.search(cleaned) or _HARDER_REQUEST.search(cleaned))


def underneath_notice(client) -> str:
    """One spoken sentence when no usable underneath model is configured.

    A missing client and a client whose credentials are absent share this
    sentence. It is not an API-key instruction, and it does not promise
    that the voice model will answer the question.
    """
    if client is None or not callable(getattr(client, "respond", None)):
        return UNDERNEATH_NOTICE
    if getattr(client, "configuration_error", None):
        return UNDERNEATH_NOTICE
    return UNDERNEATH_NOTICE


def failure_notice(exc: BaseException) -> str:
    """Plain sentence when a configured underneath call does not answer."""
    if isinstance(exc, AgentError):
        detail = " ".join(str(exc).split()).strip().rstrip(".")
        if detail and len(detail) <= 180:
            return (
                "The underneath model did not answer ("
                + detail
                + "), so I will not invent one."
            )
    return UNDERNEATH_FAILURE_NOTICE


def build_underneath_client(environ: Mapping[str, str] | None = None,
                            memory_path=None):
    """Build the optional thinker from LOCALVOICE_UNDERNEATH.

    Returns None when the variable is unset. A named provider with no API
    key still returns a client. That configuration error is not spoken;
    the voice says the fixed local notice and does not call the network.
    """
    env = os.environ if environ is None else environ
    raw = str(env.get("LOCALVOICE_UNDERNEATH") or "").strip().lower()
    if raw in _ABSENT:
        return None
    if raw in ("opencode", "opencode-go", "go"):
        provider = "go"
        key_name = "OPENCODE_GO_API_KEY"
    elif raw in ("opencode-zen", "zen"):
        provider = "zen"
        key_name = "OPENCODE_ZEN_API_KEY"
    elif raw == "custom":
        provider = "custom"
        key_name = "LOCALVOICE_CUSTOM_API_KEY"
    else:
        raise ValueError(
            "LOCALVOICE_UNDERNEATH must be opencode-go, opencode-zen, or custom")
    model = str(env.get("LOCALVOICE_AGENT_MODEL") or "").strip()
    if not model:
        model = "local-model" if provider == "custom" else "kimi-k3"
    search_key = env.get("BRAVE_SEARCH_API_KEY") or None
    search_raw = str(env.get("LOCALVOICE_SEARCH") or "").strip().lower()
    if not search_raw:
        search_provider = "brave" if search_key else "ddg"
    else:
        search_provider = search_raw
    endpoint = str(env.get("LOCALVOICE_CUSTOM_ENDPOINT") or "").strip()
    if not endpoint:
        endpoint = "http://127.0.0.1:8081/v1/chat/completions"
    return AgentClient(
        env.get(key_name), provider=provider, model=model,
        search_key=search_key, search_provider=search_provider,
        local_tools=True, persona="jarvis", memory_path=memory_path,
        custom_endpoint=endpoint,
    )
