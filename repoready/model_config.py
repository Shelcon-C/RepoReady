"""Shared control-plane configuration and secret-free model audit metadata."""

from __future__ import annotations

import json
import os
import uuid
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlsplit

from dotenv import dotenv_values


def load_model_environment(path=None):
    """Read only this application's .env, never the target repository's file."""
    path = Path(path) if path else Path(__file__).resolve().parents[1] / ".env"
    if not path.is_file():
        return
    for key, value in dotenv_values(path).items():
        if (
            key
            in {
                "OPENAI_API_KEY",
                "OPENAI_BASE_URL",
                "REPOREADY_MODEL",
                "CORECODER_MODEL",
                "REPOREADY_TEMPERATURE",
            }
            and value is not None
        ):
            os.environ.setdefault(key, value)


def api_host(base_url):
    try:
        url = urlsplit(base_url or "https://api.openai.com/v1")
        return url.hostname if url.scheme in {"http", "https"} else None
    except ValueError:
        return None


def model_metadata(runtime, prompt_version=None):
    factory = runtime.model_factory
    return {
        "model_name": runtime.model_name,
        "api_host": api_host(factory.base_url) if hasattr(factory, "base_url") else None,
        "prompt_version": prompt_version,
        "temperature": getattr(factory, "temperature", None),
        "max_tokens": runtime.limits.max_output_tokens,
    }


def record_model_trace(path, result, prompt_version=None):
    metadata = {
        **result.model_metadata,
        "prompt_version": prompt_version or result.model_metadata.get("prompt_version"),
    }
    path = Path(path)
    with path.open("a", encoding="utf-8") as stream:
        for request in result.request_usage:
            stream.write(
                json.dumps(
                    {
                        "event_id": str(uuid.uuid4()),
                        "timestamp": datetime.now(UTC).isoformat(),
                        "operation": "model_request",
                        **metadata,
                        **request,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
