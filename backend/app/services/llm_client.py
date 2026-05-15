from __future__ import annotations

import threading
from typing import Any, Dict, List, Optional

import requests
from requests.adapters import HTTPAdapter
from requests import RequestException

from ..config import Settings


class LlmClient:
    DEFAULT_TIMEOUT_SECONDS = 180
    DEFAULT_MAX_TOKENS = 1800
    DEFAULT_POOL_SIZE = 8

    def __init__(self, settings: Settings) -> None:
        self.api_key = settings.deepseek_api_key
        self.base_url = settings.deepseek_base_url.rstrip("/")
        self.default_model = settings.deepseek_model
        self._default_headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        self._session_local = threading.local()
        self._session_registry: list[requests.Session] = []
        self._session_registry_lock = threading.Lock()

    @property
    def enabled(self) -> bool:
        return bool(self.api_key)

    def create_chat_completion(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        model: str | None = None,
        temperature: float = 0.1,
        max_tokens: int | None = None,
        response_format: Dict[str, Any] | None = None,
        seed: Optional[int] = None,
    ) -> Dict[str, Any]:
        if not self.enabled:
            raise ValueError("未配置 DEEPSEEK_API_KEY，当前无法调用 LLM。")

        try:
            session = self._get_session()
            payload: Dict[str, Any] = {
                "model": model or self.default_model,
                "temperature": temperature,
                "max_tokens": max_tokens or self.DEFAULT_MAX_TOKENS,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            }
            if response_format:
                payload["response_format"] = response_format
            if seed is not None:
                # DeepSeek / OpenAI 兼容 `seed` 字段；配合 temperature=0 可把单次调用压成
                # 近似确定性（服务端 system_fingerprint 一致则完全可复现）。
                payload["seed"] = int(seed)

            response = session.post(
                f"{self.base_url}/chat/completions",
                json=payload,
                timeout=self.DEFAULT_TIMEOUT_SECONDS,
            )
            response.raise_for_status()
        except RequestException as exc:
            raise ValueError(self._format_request_exception(exc)) from exc
        payload = response.json()
        choices: List[Dict[str, Any]] = payload.get("choices") or []
        if not choices:
            raise ValueError("LLM 未返回可用 choices。")
        message = choices[0].get("message") or {}
        content = message.get("content")
        if not content:
            raise ValueError("LLM 返回内容为空。")
        return {"content": content, "raw": payload}

    def connectivity_check(self) -> Dict[str, Any]:
        if not self.enabled:
            return {
                "enabled": False,
                "base_url": self.base_url,
                "model": self.default_model,
                "status": "not_configured",
                "detail": "未配置 DEEPSEEK_API_KEY。",
            }
        try:
            response = self._get_session().get(
                f"{self.base_url}/models",
                timeout=20,
            )
            response.raise_for_status()
            payload = response.json()
            model_count = len(payload.get("data") or []) if isinstance(payload, dict) else 0
            return {
                "enabled": True,
                "base_url": self.base_url,
                "model": self.default_model,
                "status": "ok",
                "detail": f"/models 可访问，返回 {model_count} 个模型。",
            }
        except RequestException as exc:
            return {
                "enabled": True,
                "base_url": self.base_url,
                "model": self.default_model,
                "status": "error",
                "detail": self._format_request_exception(exc),
            }

    def _format_request_exception(self, exc: RequestException) -> str:
        text = str(exc)
        if "Failed to resolve" in text or "NameResolutionError" in text:
            return (
                f"LLM 网络请求失败：无法解析域名 {self.base_url}。"
                "这通常不是模型或 API Key 问题，而是当前运行环境没有可用的 DNS/外网访问权限。"
            )
        if "ConnectTimeout" in text or "ReadTimeout" in text:
            return f"LLM 网络请求超时：{self.base_url} 在当前环境下响应过慢或不可达。"
        return f"LLM 请求失败：{text}"

    def close(self) -> None:
        with self._session_registry_lock:
            sessions = list(self._session_registry)
            self._session_registry.clear()
        for session in sessions:
            session.close()
        if hasattr(self._session_local, "session"):
            delattr(self._session_local, "session")

    def _get_session(self) -> requests.Session:
        session = getattr(self._session_local, "session", None)
        if session is not None:
            return session

        session = requests.Session()
        adapter = HTTPAdapter(
            pool_connections=self.DEFAULT_POOL_SIZE,
            pool_maxsize=self.DEFAULT_POOL_SIZE,
            max_retries=0,
        )
        session.mount("http://", adapter)
        session.mount("https://", adapter)
        session.headers.update(self._default_headers)
        self._session_local.session = session
        with self._session_registry_lock:
            self._session_registry.append(session)
        return session
