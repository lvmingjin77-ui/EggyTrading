from __future__ import annotations

from dataclasses import replace

from app.services.llm_client import LlmClient


class _FakeResponse:
    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self) -> None:
        return None

    def json(self):
        return self._payload


class _FakeSession:
    def __init__(self) -> None:
        self.headers = {}
        self.mounts = {}
        self.post_calls = []
        self.get_calls = []
        self.closed = False

    def mount(self, prefix: str, adapter) -> None:
        self.mounts[prefix] = adapter

    def post(self, url: str, *, json, timeout: int):
        self.post_calls.append({"url": url, "json": json, "timeout": timeout})
        return _FakeResponse({"choices": [{"message": {"content": "first answer"}}]})

    def get(self, url: str, *, timeout: int):
        self.get_calls.append({"url": url, "timeout": timeout})
        return _FakeResponse({"data": [{"id": "deepseek-chat"}]})

    def close(self) -> None:
        self.closed = True


def test_llm_client_reuses_session_within_thread(test_settings, monkeypatch):
    created_sessions = []

    def _session_factory():
        session = _FakeSession()
        created_sessions.append(session)
        return session

    monkeypatch.setattr("app.services.llm_client.requests.Session", _session_factory)

    client = LlmClient(replace(test_settings, deepseek_api_key="test-key"))
    first = client.create_chat_completion(
        system_prompt="system",
        user_prompt="user",
    )
    second = client.create_chat_completion(
        system_prompt="system-2",
        user_prompt="user-2",
    )
    health = client.connectivity_check()

    assert first["content"] == "first answer"
    assert second["content"] == "first answer"
    assert health["status"] == "ok"
    assert len(created_sessions) == 1
    assert len(created_sessions[0].post_calls) == 2
    assert len(created_sessions[0].get_calls) == 1
    assert created_sessions[0].headers["Authorization"] == "Bearer test-key"
    assert "http://" in created_sessions[0].mounts
    assert "https://" in created_sessions[0].mounts

    client.close()

    assert created_sessions[0].closed is True
