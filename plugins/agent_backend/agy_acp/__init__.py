"""AGY ACP AgentBackend plugin entry point."""

from __future__ import annotations

from plugins.agent_backend.agy_acp.backend import AgyAcpBackend


def register(ctx) -> None:
    ctx.register_agent_backend(AgyAcpBackend())
