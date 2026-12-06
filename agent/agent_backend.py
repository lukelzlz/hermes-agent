"""Agent Backend ABC.

An agent backend replaces the built-in LLM + tool-calling loop in
``agent/conversation_loop.py`` with an external runtime (for example, an ACP
agent subprocess such as ``agy acp``). Providers register via
:meth:`PluginContext.register_agent_backend`; ``agent.backend`` in config.yaml
selects the active one (unset or ``native`` = built-in conversation loop).

Core keeps turn admission, durable session leases, relay/accounting scopes,
system prompt construction, and SessionDB persistence; the backend executes the
turn and returns the standard ``run_conversation`` result dictionary.
"""

from __future__ import annotations

import abc
from typing import Any, Mapping, Optional

from agent.provider_base import ProviderBase


class AgentBackend(ProviderBase):
    """Abstract base class for pluggable agent loop backends."""

    @property
    def summary(self) -> str:
        """One user-facing line describing this backend."""
        return ""

    def settings(self, config: Mapping[str, Any]) -> Mapping[str, Any]:
        """This backend's settings: ``agent.backends.<name>`` (empty when unset)."""
        agent_cfg = config.get("agent") if isinstance(config, Mapping) else None
        backends = agent_cfg.get("backends") if isinstance(agent_cfg, Mapping) else None
        own = backends.get(self.name) if isinstance(backends, Mapping) else None
        return own if isinstance(own, Mapping) else {}

    def is_available(self) -> bool:
        """Whether this backend can run in the current environment."""
        return True

    @abc.abstractmethod
    def run_turn(
        self,
        agent: Any,
        *,
        user_message: Any,
        original_user_message: Any,
        system_message: str,
        messages: list[dict[str, Any]],
        effective_task_id: str,
        stream_callback: Optional[Any] = None,
        turn_id: Any = None,
        config: Optional[Mapping[str, Any]] = None,
        memory_context: str = "",
        plugin_user_context: str = "",
    ) -> Optional[dict[str, Any]]:
        """Execute one conversation turn and return a ``run_conversation`` result dict.

        Returning ``None`` falls back to the built-in conversation loop.
        """
