"""Fork regression tests: closing the OAuth auth flow early must not leak the SDK's lock.

Moved here from tests/tools/test_mcp_oauth_bidirectional.py, which upstream dissolved into the
journey suites (2026-12-04); the provider it drives moved to tools/mcp/auth/coordinator.py.

The SDK holds ``async with self.context.lock`` across its yields. httpx closes an auth_flow that
never ran to completion, which raises GeneratorExit at the wrapper's ``yield outgoing``. If the
wrapper does not close the inner generator in its own task, the inner one is finalized later by
the GC on a *different* task and the lock stays held until then, so the next flow blocks until
the connect timeout. Observed 2026-08-27: every cron session failed to connect to the
`consensus` MCP server with ``CancelledError`` after exactly the 60 s ``connect_timeout``.

``context.lock`` is ``anyio.Semaphore(1, max_value=1)`` (hold state reads off ``.value``: 0 held,
1 free), and the wrapper deliberately releases it around resource I/O, so it is free while
suspended at the resource yield. What these tests pin is the invariant the fork patch exists
for: however the flow is torn down, the lock comes back free.
"""
from __future__ import annotations

import asyncio

import pytest

pytest.importorskip("mcp.client.auth.oauth2", reason="MCP SDK 1.26.0+ required")


async def _noop_redirect(_url: str) -> None:
    return


async def _noop_callback() -> tuple[str, str | None]:
    raise AssertionError("callback handler should not be invoked in these tests")


async def _build_provider():
    """Seed storage with a valid token pair and build the Hermes provider."""
    from mcp.shared.auth import OAuthClientInformationFull, OAuthClientMetadata, OAuthToken
    from pydantic import AnyUrl

    from tools.mcp.auth.coordinator import _HERMES_PROVIDER_CLS
    from tools.mcp.auth.storage import HermesTokenStorage

    storage = HermesTokenStorage("srv")
    await storage.set_tokens(OAuthToken(
        access_token="old_access", token_type="Bearer", expires_in=3600, refresh_token="old_refresh"))
    await storage.set_client_info(OAuthClientInformationFull(
        client_id="test-client",
        redirect_uris=[AnyUrl("http://127.0.0.1:12345/callback")],
        grant_types=["authorization_code", "refresh_token"],
        response_types=["code"],
        token_endpoint_auth_method="none",
    ))
    return _HERMES_PROVIDER_CLS(
        server_name="srv",
        server_url="https://example.com/mcp",
        client_metadata=OAuthClientMetadata(
            redirect_uris=[AnyUrl("http://127.0.0.1:12345/callback")], client_name="Hermes Agent"),
        storage=storage,
        redirect_handler=_noop_redirect,
        callback_handler=_noop_callback,
    )


@pytest.fixture
def provider_env(tmp_path, monkeypatch):
    from tools.mcp.auth.coordinator import reset_manager_for_tests

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    reset_manager_for_tests()
    yield
    reset_manager_for_tests()


@pytest.mark.asyncio
async def test_early_close_releases_sdk_auth_lock(provider_env):
    from tools.mcp.connection import sdk_httpx
    httpx = sdk_httpx()
    provider = await _build_provider()

    lock = provider.context.lock
    assert lock.value == lock.max_value, "precondition: lock starts free"

    flow = provider.async_auth_flow(httpx.Request("POST", "https://example.com/mcp"))
    await flow.__anext__()
    await flow.aclose()

    assert lock.value == lock.max_value, (
        "closing the wrapper must unwind the inner generator's `async with "
        "self.context.lock`; a leaked lock deadlocks every later auth flow"
    )


@pytest.mark.asyncio
async def test_flow_after_early_close_does_not_deadlock(provider_env):
    from tools.mcp.connection import sdk_httpx
    httpx = sdk_httpx()
    provider = await _build_provider()

    first = provider.async_auth_flow(httpx.Request("POST", "https://example.com/mcp"))
    await first.__anext__()
    await first.aclose()

    second = provider.async_auth_flow(httpx.Request("POST", "https://example.com/mcp"))
    try:
        outbound = await asyncio.wait_for(second.__anext__(), timeout=5)
    except TimeoutError:
        pytest.fail("second auth flow blocked on context.lock — the first flow leaked it")
    assert isinstance(outbound, httpx.Request)
    await second.aclose()
