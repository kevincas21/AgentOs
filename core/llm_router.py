"""
AgentOS — llm_router.py
Routes LLM requests to the right provider: Anthropic, OpenAI, or Ollama (local).

Decision logic:
  complexity=low    → local Ollama (fast, free)
  complexity=medium → Cloud Sonnet / GPT-4o-mini
  complexity=high   → Cloud Opus / GPT-4o

Overrides:
  - If local is not available → fall back to cloud
  - If cloud key is missing → fall back to local
  - Provider can be forced per-call
"""

import os
import json
import asyncio
import logging
import aiohttp
from typing import Optional, Literal
from enum import Enum

logger = logging.getLogger(__name__)

Provider = Literal["anthropic", "openai", "ollama"]
Complexity = Literal["low", "medium", "high"]


class LLMRouter:
    """
    Single interface to talk to any LLM.

    Usage:
        router = LLMRouter.from_env()
        response = await router.ask(
            prompt="Refactor this function...",
            task_type="code",
            complexity="high"
        )
    """

    # Model mappings per provider and complexity
    # (override any of these with env vars, e.g. AGENTOS_ANTHROPIC_MEDIUM=claude-sonnet-4-6)
    MODELS = {
        "anthropic": {
            "low":    os.getenv("AGENTOS_ANTHROPIC_LOW",    "claude-haiku-4-5-20251001"),
            "medium": os.getenv("AGENTOS_ANTHROPIC_MEDIUM", "claude-sonnet-4-6"),
            "high":   os.getenv("AGENTOS_ANTHROPIC_HIGH",   "claude-opus-4-8"),
        },
        "openai": {
            "low":    "gpt-4o-mini",
            "medium": "gpt-4o-mini",
            "high":   "gpt-4o",
        },
        "ollama": {
            "low":    "llama3.2",
            "medium": "llama3.1",
            "high":   "llama3.1:70b",
        },
    }

    # Which tasks prefer which provider
    TASK_PREFERENCES = {
        "code":          "anthropic",
        "analysis":      "anthropic",
        "creative":      "anthropic",
        "search":        "openai",
        "classification":"ollama",
        "summarize":     "ollama",
        "general":       "anthropic",
    }

    # Reliability tuning
    MAX_RETRIES      = 2      # extra attempts on transient errors per provider
    RETRY_BASE_DELAY = 1.0    # seconds (exponential: 1s, 2s)
    REQUEST_TIMEOUT  = 120    # hard cap per request — no more hanging calls

    def __init__(
        self,
        primary_provider: Provider = "anthropic",
        anthropic_api_key: Optional[str] = None,
        openai_api_key: Optional[str] = None,
        ollama_url: str = "http://localhost:11434",
        fallback_enabled: bool = True,
    ):
        self.primary_provider = primary_provider
        self.anthropic_api_key = anthropic_api_key or os.getenv("ANTHROPIC_API_KEY")
        self.openai_api_key = openai_api_key or os.getenv("OPENAI_API_KEY")
        self.ollama_url = ollama_url
        self.fallback_enabled = fallback_enabled

        self._stats = {"anthropic": 0, "openai": 0, "ollama": 0, "errors": 0}
        self._session: Optional[aiohttp.ClientSession] = None

    def _get_session(self) -> aiohttp.ClientSession:
        """Lazily create ONE shared session (connection pooling = less latency
        and fewer TLS handshakes than a new session per call)."""
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=self.REQUEST_TIMEOUT)
            )
        return self._session

    async def close(self):
        """Close the shared HTTP session (call on shutdown)."""
        if self._session and not self._session.closed:
            await self._session.close()

    @staticmethod
    async def _raise_with_body(resp: aiohttp.ClientResponse):
        """raise_for_status() but keeping the API's error body — without this,
        all you ever saw was '400 Bad Request' with zero context."""
        if resp.status >= 400:
            body = (await resp.text())[:500]
            raise aiohttp.ClientResponseError(
                resp.request_info, resp.history,
                status=resp.status,
                message=f"{resp.reason} — {body}",
                headers=resp.headers,
            )

    @classmethod
    def from_env(cls) -> "LLMRouter":
        """Create a router reading all config from environment variables."""
        return cls(
            primary_provider=os.getenv("AGENTOS_LLM_PROVIDER", "anthropic"),
            anthropic_api_key=os.getenv("ANTHROPIC_API_KEY"),
            openai_api_key=os.getenv("OPENAI_API_KEY"),
            ollama_url=os.getenv("OLLAMA_URL", "http://localhost:11434"),
            fallback_enabled=os.getenv("AGENTOS_LLM_FALLBACK", "true").lower() == "true",
        )

    # ------------------------------------------------------------------ #
    #  Main entry point                                                    #
    # ------------------------------------------------------------------ #

    async def ask(
        self,
        prompt: str,
        task_type: str = "general",
        complexity: Complexity = "medium",
        system_prompt: Optional[str] = None,
        agent_name: str = "unknown",
        force_provider: Optional[Provider] = None,
    ) -> str:
        """
        Route the prompt to the best available LLM and return the response.
        Retries transient failures (429 / 5xx / network) with exponential
        backoff before falling back to another provider.
        """
        provider = force_provider or self._choose_provider(task_type, complexity)
        model = self.MODELS[provider][complexity]

        logger.debug(f"[Router] agent={agent_name} task={task_type} "
                     f"complexity={complexity} → {provider}/{model}")

        last_error: Optional[Exception] = None
        for attempt in range(self.MAX_RETRIES + 1):
            try:
                result = await self._dispatch(provider, prompt, system_prompt, model)
                self._stats[provider] += 1
                return result
            except Exception as e:
                last_error = e
                if attempt < self.MAX_RETRIES and self._is_transient(e):
                    delay = self.RETRY_BASE_DELAY * (2 ** attempt)
                    logger.warning(f"[Router] {provider} transient error "
                                   f"(attempt {attempt+1}/{self.MAX_RETRIES+1}), "
                                   f"retrying in {delay:.1f}s: {e}")
                    await asyncio.sleep(delay)
                    continue
                break

        self._stats["errors"] += 1
        logger.error(f"[Router] {provider} failed: {last_error}")

        if self.fallback_enabled:
            return await self._fallback(prompt, system_prompt, complexity, provider, last_error)
        raise last_error

    async def _dispatch(self, provider, prompt, system_prompt, model) -> str:
        if provider == "anthropic":
            return await self._call_anthropic(prompt, system_prompt, model)
        if provider == "openai":
            return await self._call_openai(prompt, system_prompt, model)
        if provider == "ollama":
            return await self._call_ollama(prompt, system_prompt, model)
        raise ValueError(f"Unknown provider: {provider}")

    @staticmethod
    def _is_transient(e: Exception) -> bool:
        """429, 5xx and network-level errors are worth retrying."""
        if isinstance(e, aiohttp.ClientResponseError):
            return e.status == 429 or e.status >= 500
        return isinstance(e, (aiohttp.ClientConnectionError, asyncio.TimeoutError))

    # ------------------------------------------------------------------ #
    #  Provider selection logic                                            #
    # ------------------------------------------------------------------ #

    def _choose_provider(self, task_type: str, complexity: Complexity) -> Provider:
        """Decide which provider to use based on task and complexity."""
        # Low complexity → prefer local ONLY if the user actually chose ollama.
        # (Before: any low-complexity call went to ollama just because the
        # default URL was set, even with no Ollama installed → guaranteed
        # network error + fallback round-trip on every cheap call.)
        if complexity == "low" and self.primary_provider == "ollama":
            return "ollama"

        # Use task preference if defined
        preferred = self.TASK_PREFERENCES.get(task_type, self.primary_provider)

        # Never route to a provider we don't have credentials/config for
        if preferred == "anthropic" and self.anthropic_api_key:
            return "anthropic"
        if preferred == "openai" and self.openai_api_key:
            return "openai"
        if preferred == "ollama" and self.primary_provider == "ollama":
            return "ollama"

        # Fall back to primary provider
        return self.primary_provider

    def _ollama_available(self) -> bool:
        """Quick check if Ollama URL is configured (not a live ping)."""
        return bool(self.ollama_url)

    # ------------------------------------------------------------------ #
    #  Fallback logic                                                      #
    # ------------------------------------------------------------------ #

    async def _fallback(
        self, prompt, system_prompt, complexity, failed_provider, original_error
    ) -> str:
        order = ["anthropic", "openai", "ollama"]
        order = [p for p in order if p != failed_provider]

        for provider in order:
            if provider == "anthropic" and not self.anthropic_api_key:
                continue
            if provider == "openai" and not self.openai_api_key:
                continue
            if provider == "ollama" and self.primary_provider != "ollama":
                continue  # don't probe an Ollama nobody configured

            try:
                logger.info(f"[Router] Falling back to {provider}")
                model = self.MODELS[provider][complexity]
                result = await self._dispatch(provider, prompt, system_prompt, model)
                self._stats[provider] += 1
                return result
            except Exception as e:
                logger.warning(f"[Router] Fallback {provider} also failed: {e}")

        raise RuntimeError(
            f"All LLM providers failed. Original error: {original_error}"
        )

    # ------------------------------------------------------------------ #
    #  Provider implementations                                            #
    # ------------------------------------------------------------------ #

    async def _call_anthropic(
        self, prompt: str, system_prompt: Optional[str], model: str
    ) -> str:
        headers = {
            "x-api-key": self.anthropic_api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }
        body = {
            "model": model,
            "max_tokens": 4096,
            "messages": [{"role": "user", "content": prompt}],
        }
        if system_prompt:
            body["system"] = system_prompt

        session = self._get_session()
        async with session.post(
            "https://api.anthropic.com/v1/messages",
            headers=headers,
            json=body,
        ) as resp:
            await self._raise_with_body(resp)
            data = await resp.json()
            return data["content"][0]["text"]

    async def _call_openai(
        self, prompt: str, system_prompt: Optional[str], model: str
    ) -> str:
        headers = {
            "Authorization": f"Bearer {self.openai_api_key}",
            "Content-Type": "application/json",
        }
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        body = {"model": model, "messages": messages, "max_tokens": 4096}

        session = self._get_session()
        async with session.post(
            "https://api.openai.com/v1/chat/completions",
            headers=headers,
            json=body,
        ) as resp:
            await self._raise_with_body(resp)
            data = await resp.json()
            return data["choices"][0]["message"]["content"]

    async def _call_ollama(
        self, prompt: str, system_prompt: Optional[str], model: str
    ) -> str:
        full_prompt = f"{system_prompt}\n\n{prompt}" if system_prompt else prompt
        body = {
            "model": model,
            "prompt": full_prompt,
            "stream": False,
        }

        session = self._get_session()
        async with session.post(
            f"{self.ollama_url}/api/generate",
            json=body,
        ) as resp:
            await self._raise_with_body(resp)
            data = await resp.json()
            return data["response"]

    # ------------------------------------------------------------------ #
    #  Introspection                                                       #
    # ------------------------------------------------------------------ #

    def stats(self) -> dict:
        return {**self._stats, "primary_provider": self.primary_provider}

    def available_providers(self) -> list[str]:
        available = []
        if self.anthropic_api_key:
            available.append("anthropic")
        if self.openai_api_key:
            available.append("openai")
        if self.ollama_url:
            available.append("ollama (local)")
        return available

    def __repr__(self):
        return (
            f"<LLMRouter primary={self.primary_provider} "
            f"providers={self.available_providers()}>"
        )
