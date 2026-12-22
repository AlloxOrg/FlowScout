from __future__ import annotations

import logging
import random
import threading
import time
from typing import Any, Dict, List, Optional, Tuple, Type

from config.settings import settings, resolve_model
from .cost_tracker import get_tracker

_logger = logging.getLogger(__name__)

_MOCK_GENERIC_RESPONSE = "This is a mock LLM response. Set MOCK_MODE=false and configure OPENAI_API_KEY to use the real API."

# LLM call defaults
_DEFAULT_MAX_TOKENS = 2000
_DEFAULT_TIMEOUT = 120.0


class LLMConnectionError(RuntimeError):
    """LLM call failed after exhausting retries on connection/network causes
    (timeout, 5xx, rate limiting).

    Distinguished from model/content errors so the caller can treat it as an infra
    failure (exclude from MCTS reward stats) rather than a legitimate reward=0.0.
    """


class LLMCircuitOpenError(LLMConnectionError):
    """Raised immediately while the circuit breaker is open (no real API call made)."""


def _transient_exc_types() -> Tuple[Type[BaseException], ...]:
    """Collect retriable connection/transient error types (empty tuple if openai is absent)."""
    types: list = []
    try:
        from openai import (
            APIConnectionError,
            APITimeoutError,
            InternalServerError,
            RateLimitError,
        )
        types.extend(
            [APIConnectionError, APITimeoutError, InternalServerError, RateLimitError]
        )
    except ImportError:  # pragma: no cover - openai is required; defensive only
        pass
    return tuple(types)


class _ConnectionCircuitBreaker:
    """Process-level connection circuit breaker (thread-safe).

    Opens once consecutive failures reach ``threshold``; while open, calls within
    ``cooldown`` raise ``LLMCircuitOpenError`` to avoid hammering a dead proxy. After
    cooldown it goes half-open (one probe), closing on success. Any success resets the count.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._consecutive_failures = 0
        self._opened_at: Optional[float] = None

    def before_call(self, threshold: int, cooldown: float) -> None:
        if threshold <= 0:
            return
        with self._lock:
            if self._opened_at is None:
                return
            elapsed = time.time() - self._opened_at
            if elapsed < cooldown:
                raise LLMCircuitOpenError(
                    f"LLM connection circuit open: {self._consecutive_failures} consecutive "
                    f"connection failures; retrying in {cooldown - elapsed:.0f}s "
                    f"(probe proxy, e.g. {settings.openai_base_url})"
                )
            # Cooldown elapsed -> half-open: allow this probe call
            _logger.warning("LLM circuit half-open: allowing one probe call")

    def record_success(self) -> None:
        with self._lock:
            if self._opened_at is not None:
                _logger.warning("LLM circuit closed after successful probe")
            self._consecutive_failures = 0
            self._opened_at = None

    def record_failure(self, threshold: int) -> None:
        if threshold <= 0:
            return
        with self._lock:
            self._consecutive_failures += 1
            if self._consecutive_failures >= threshold and self._opened_at is None:
                self._opened_at = time.time()
                _logger.error(
                    "LLM circuit OPENED after %d consecutive connection failures",
                    self._consecutive_failures,
                )


_circuit = _ConnectionCircuitBreaker()


class LLMClient:
    """LLM client supporting real OpenAI API calls and Mock mode (no API key)."""

    def __init__(self, mock_mode: Optional[bool] = None):
        self.mock_mode = mock_mode if mock_mode is not None else settings.mock_mode
        self._client = None
        self._model_clients = {}
        self._model_clients_lock = threading.Lock()

        if not self.mock_mode:
            self._init_real_client()

    def _init_real_client(self) -> None:
        try:
            from openai import OpenAI
        except ImportError:
            raise ImportError("Please install openai: pip install openai")
        api_key = (settings.openai_api_key or "").strip()
        base_url = (settings.openai_base_url or "").strip()
        self._client = OpenAI(api_key=api_key, base_url=base_url or None)

    def _client_for_model(self, model: str):
        from config.settings import model_connection
        from openai import OpenAI
        with self._model_clients_lock:
            if model not in self._model_clients:
                connection = model_connection(model)
                self._model_clients[model] = OpenAI(**connection)
            return self._model_clients[model]

    def chat(
        self,
        messages: List[Dict[str, str]],
        model: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = _DEFAULT_MAX_TOKENS,
        timeout: float = _DEFAULT_TIMEOUT,
    ) -> str:
        """Send a chat request; returns the model's reply text. model defaults to the
        configured value; timeout in seconds."""
        if self.mock_mode:
            print("[LLM] chat -> Mock (API not called, using preset response)")
            return self._mock_chat(messages)

        resolved = resolve_model(model)
        print(f"[LLM] chat -> API model={resolved}")
        t0 = time.time()
        response = self._chat_with_resilience(
            model=resolved,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=timeout,
        )
        # Record into cost_tracker (bucketed by model x tag)
        try:
            usage = getattr(response, "usage", None)
            pt = getattr(usage, "prompt_tokens", 0) if usage is not None else 0
            ct = getattr(usage, "completion_tokens", 0) if usage is not None else 0
            get_tracker().record(
                model=resolved,
                prompt_tokens=pt,
                completion_tokens=ct,
                latency_s=time.time() - t0,
            )
        except Exception as exc:  # noqa: BLE001  tracker failures must never affect the call
            _logger.warning("cost_tracker record failed (non-fatal): %s", exc)
        return response.choices[0].message.content or ""

    def _chat_with_resilience(
        self,
        *,
        model: str,
        messages: List[Dict[str, str]],
        temperature: float,
        max_tokens: int,
        timeout: float,
    ) -> Any:
        """Low-level API call with exponential-backoff retries + circuit breaking.

        Retries only connection/transient errors; content/auth errors re-raise
        immediately. Raises ``LLMConnectionError`` once retries are exhausted, or
        ``LLMCircuitOpenError`` (without hitting the API) while the circuit is open.
        """
        max_retries = max(0, int(settings.llm_max_retries))
        base_delay = float(settings.llm_retry_base_delay)
        max_delay = float(settings.llm_retry_max_delay)
        threshold = int(settings.llm_circuit_threshold)
        cooldown = float(settings.llm_circuit_cooldown)
        transient = _transient_exc_types()

        _circuit.before_call(threshold, cooldown)

        # Disable thinking mode: Qwen3 non-streaming returns 400 if left on; DeepSeek-V3.2
        # otherwise defaults to a slow internal CoT (unneeded here). Both via the
        # OpenAI-compatible gateway's extra_body.enable_thinking=false.
        extra_kwargs: Dict[str, Any] = {}
        _ml = (model or "").lower()
        if "qwen" in _ml or "deepseek" in _ml:
            extra_kwargs["extra_body"] = {"enable_thinking": False}

        last_exc: Optional[BaseException] = None
        for attempt in range(max_retries + 1):
            try:
                response = self._client_for_model(model).chat.completions.create(
                    model=model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    timeout=timeout,
                    **extra_kwargs,
                )
                _circuit.record_success()
                return response
            except transient as exc:  # type: ignore[misc]  connection/transient: retry
                last_exc = exc
                if attempt < max_retries:
                    delay = min(max_delay, base_delay * (2 ** attempt))
                    delay += random.uniform(0, delay * 0.25)  # jitter to avoid synchronized retries
                    _logger.warning(
                        "LLM transient error (attempt %d/%d): %s; retrying in %.1fs",
                        attempt + 1, max_retries + 1, exc, delay,
                    )
                    time.sleep(delay)
                    continue
                # Retries exhausted -> count toward circuit and raise infra error
                _circuit.record_failure(threshold)
                raise LLMConnectionError(
                    f"LLM call failed after {max_retries + 1} attempts: {exc}"
                ) from exc
            # Non-transient errors (content/auth, etc.): no retry, no circuit count, re-raise as-is

        # Theoretically unreachable (loop either returns or raises)
        raise LLMConnectionError(f"LLM call failed: {last_exc}")

    def _mock_chat(self, messages: List[Dict[str, str]]) -> str:
        return _MOCK_GENERIC_RESPONSE


_client: Optional[LLMClient] = None
_client_lock = threading.Lock()


def get_llm_client() -> LLMClient:
    """Get the global LLM client singleton (double-checked locking, thread-safe)"""
    global _client
    if _client is None:
        with _client_lock:
            if _client is None:
                _client = LLMClient()
    return _client
