"""Remote agent support via A2A protocol."""

from __future__ import annotations

import asyncio
import logging
from typing import Any

import httpx

from scratch_agents.context import AgentResult, ExecutionContext


logger = logging.getLogger(__name__)


class RemoteAgent:
    """Client for interacting with remote agents via A2A protocol."""

    def __init__(self, base_url: str):
        self.base_url = base_url.rstrip("/")
        self.name = ""
        self.description = ""
        self.request_timeout = 120.0
        self.max_retries = 2
        self._load_agent_info()

    def _load_agent_info(self) -> None:
        """Load agent info from the remote server's agent card."""
        self.name = "remote_agent"
        self.description = ""
        try:
            response = httpx.get(
                f"{self.base_url}/.well-known/agent.json",
                timeout=10.0,
            )
            if response.status_code == 200:
                info = response.json()
                self.name = info.get("name", "remote_agent")
                self.description = info.get("description", "")
            else:
                logger.warning(
                    "Failed to fetch remote agent card from %s (status %s)",
                    self.base_url,
                    response.status_code,
                )
        except Exception as e:
            logger.warning(
                "Failed to load remote agent info from %s: %s",
                self.base_url,
                e,
            )

    async def run(
        self,
        user_input: str,
        context: ExecutionContext | None = None,
        verbose: bool = False,
    ) -> AgentResult:
        """Send a request to the remote agent."""
        if context is None:
            context = ExecutionContext()

        async with httpx.AsyncClient() as client:
            payload = {
                "jsonrpc": "2.0",
                "method": "tasks/send",
                "params": {
                    "message": {
                        "role": "user",
                        "parts": [{"type": "text", "text": user_input}],
                    }
                },
            }

            response = None
            last_error: Exception | None = None
            for attempt in range(self.max_retries + 1):
                try:
                    response = await client.post(
                        f"{self.base_url}/tasks/send",
                        json=payload,
                        timeout=self.request_timeout,
                    )

                    if response.status_code >= 500 or response.status_code == 429:
                        if attempt < self.max_retries:
                            await asyncio.sleep(0.2 * (attempt + 1))
                            continue

                    response.raise_for_status()
                    break
                except (httpx.TimeoutException, httpx.RequestError, httpx.HTTPStatusError) as e:
                    last_error = e
                    if isinstance(e, httpx.HTTPStatusError):
                        status_code = e.response.status_code
                        if status_code < 500 and status_code != 429:
                            break
                    if attempt < self.max_retries:
                        await asyncio.sleep(0.2 * (attempt + 1))
                        continue
                    break

            if response is None:
                raise RuntimeError(
                    f"Remote agent request failed after {self.max_retries + 1} attempts"
                ) from last_error

            try:
                result = response.json()
            except ValueError as e:
                raise RuntimeError("Remote agent returned invalid JSON response") from e
            output = ""

            if "result" in result:
                task_result = result["result"]
                if "artifacts" in task_result:
                    parts = []
                    for artifact in task_result["artifacts"]:
                        for part in artifact.get("parts", []):
                            if part.get("type") == "text":
                                parts.append(part["text"])
                    output = "\n".join(parts)

            return AgentResult(output=output, context=context)
