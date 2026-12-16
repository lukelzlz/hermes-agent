"""Agent backend registry.

Populated by plugins via :meth:`PluginContext.register_agent_backend`;
``agent/conversation_loop.py`` consults :func:`maybe_run_backend_turn` before
entering the built-in LLM loop. Selection is ``agent.backend`` in config.yaml
(or ``HERMES_AGENT_BACKEND`` env var); ``native`` / unset uses the built-in loop.
"""

from __future__ import annotations

import logging
import os
import re
from typing import Any, Mapping, Optional

from agent.agent_backend import AgentBackend
from agent.provider_registry import ProviderRegistry, is_available_safe, lower_key

logger = logging.getLogger(__name__)

DEFAULT_BACKEND = "native"
BUILTIN_BACKENDS = frozenset({"native", "default"})
NATIVE_DEFAULT_PLATFORMS = frozenset({"subagent", "cron", "webhook"})

_registry: ProviderRegistry[AgentBackend] = ProviderRegistry(
    label="AgentBackend",
    provider_cls=AgentBackend,
    logger=logger,
    normalize=lower_key,
)
_registry.export(globals())

_BUNDLED_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
_first_use: dict[str, AgentBackend] = {}


class _BundledRegistrar:
    """Minimal ctx shim when loading a bundled ``plugins/agent_backend/<name>`` on demand."""

    def __init__(self, name: str) -> None:
        self.name = name

    def register_agent_backend(self, backend: AgentBackend) -> None:
        _first_use[self.name] = backend


def _load_config_safe() -> dict[str, Any]:
    try:
        from hermes_cli.config import load_config_readonly
        cfg = load_config_readonly()
        return cfg if isinstance(cfg, dict) else {}
    except Exception:
        return {}


def configured_backend(agent: Any = None, config: Optional[Mapping[str, Any]] = None) -> str:
    """Resolve the active backend name (agent attr > subagent guard > env > config.yaml > native)."""
    raw = getattr(agent, "backend", None) if agent is not None else None
    if isinstance(raw, str) and raw.strip():
        return lower_key(raw)
    # Hermes subagents, background cron jobs, and webhook triggers inherit the native loop
    # (e.g. configured DeepSeek model/delegation) unless explicitly overridden.
    if agent is not None and getattr(agent, "platform", None) in NATIVE_DEFAULT_PLATFORMS:
        return DEFAULT_BACKEND
    raw = os.environ.get("HERMES_AGENT_BACKEND")
    if not (isinstance(raw, str) and raw.strip()):
        cfg = config if isinstance(config, Mapping) else _load_config_safe()
        agent_cfg = cfg.get("agent") if isinstance(cfg, Mapping) else None
        raw = agent_cfg.get("backend") if isinstance(agent_cfg, Mapping) else None
    if isinstance(raw, str) and raw.strip():
        return lower_key(raw)
    return DEFAULT_BACKEND


def _bundled_disabled(name: str) -> bool:
    try:
        from hermes_cli.plugins_discovery import _get_disabled_plugins
        return bool({name, f"agent_backend/{name}"} & _get_disabled_plugins())
    except Exception:
        return False


def _load_bundled(name: str) -> Optional[AgentBackend]:
    """Load ``plugins/agent_backend/<name>/`` on demand if not yet registered."""
    from hermes_cli.plugins import get_bundled_plugins_dir
    from plugins import plugin_loader

    dir_name = name.replace("-", "_")
    if not _BUNDLED_NAME_RE.match(name) or _bundled_disabled(name):
        return None
    if name in _first_use:
        return _first_use[name]
    plugin_dir = get_bundled_plugins_dir() / "agent_backend" / dir_name
    if not (plugin_dir / "plugin.yaml").is_file():
        plugin_dir = get_bundled_plugins_dir() / "agent_backend" / name
        if not (plugin_dir / "plugin.yaml").is_file():
            return None
    package = f"{plugin_loader.__package__}.agent_backend"
    try:
        module = plugin_loader.load_plugin_module(
            f"{package}.{dir_name}",
            plugin_dir,
            parents=(plugin_loader.__package__, package),
            logger=logger,
        )
    except Exception as exc:
        logger.warning("Bundled agent backend '%s' failed to import: %s", name, exc)
        return None
    if module is None:
        return None
    module.register(_BundledRegistrar(name))
    return _first_use.get(name)


def _available(backend: Optional[AgentBackend]) -> bool:
    return backend is not None and is_available_safe(
        backend, logger, "agent backend %s.is_available() raised %s"
    )


def get_active_backend(name: str) -> Optional[AgentBackend]:
    """Return an available registered or bundled backend for ``name``, else None."""
    norm = lower_key(name)
    if norm in BUILTIN_BACKENDS:
        return None
    registered = _registry.get_provider(norm)
    if _available(registered):
        return registered
    bundled = _load_bundled(norm)
    if _available(bundled):
        return bundled
    try:
        from hermes_cli.plugins import discover_plugins
        discover_plugins()
    except Exception:
        pass
    registered = _registry.get_provider(norm)
    return registered if _available(registered) else None


def maybe_run_backend_turn(
    agent: Any,
    loop_state: Any,
    *,
    stream_callback: Optional[Any] = None,
) -> Optional[dict[str, Any]]:
    """Run the turn via the configured ``AgentBackend`` if one is active, else return None."""
    name = configured_backend(agent)
    if name in BUILTIN_BACKENDS:
        return None
    backend = get_active_backend(name)
    if backend is None:
        raise RuntimeError(
            f"Configured agent.backend '{name}' is not registered or not available. "
            f"Check that the '{name}' plugin is installed/enabled and its runtime is on PATH."
        )
    cfg = _load_config_safe()
    return backend.run_turn(
        agent,
        user_message=loop_state.user_message,
        original_user_message=loop_state.original_user_message,
        system_message=loop_state.active_system_prompt or "",
        messages=loop_state.messages,
        effective_task_id=loop_state.effective_task_id,
        stream_callback=stream_callback,
        turn_id=getattr(loop_state, "turn_id", None),
        config=cfg,
        memory_context=str(getattr(loop_state, "_ext_prefetch_cache", "") or ""),
        plugin_user_context=str(getattr(loop_state, "_plugin_user_context", "") or ""),
    )
