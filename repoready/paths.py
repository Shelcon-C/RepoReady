"""One conservative file policy shared by extraction, analysis and tools."""

import re
from pathlib import PurePosixPath


def safe_path(path: str) -> bool:
    parts = PurePosixPath(path).parts
    if not parts or path.startswith("/") or "\\" in path or any(p in {"..", ".git"} for p in parts):
        return False
    for part in parts:
        name = part.lower()
        if (
            name.startswith(".env")
            or name
            in {
                ".ssh",
                ".aws",
                ".azure",
                ".gnupg",
                ".netrc",
                ".pypirc",
                ".npmrc",
                ".yarnrc",
                ".yarnrc.yml",
                ".docker",
                ".kube",
                ".git-credentials",
                "kubeconfig",
            }
            or "credential" in name
            or "secret" in name
            or name in {"id_rsa", "id_ed25519", "id_dsa"}
            or name.endswith((".pem", ".key", ".p12", ".pfx", ".keystore"))
        ):
            return False
    return True


def redact_text(text: str) -> str:
    """Best-effort redaction of recognizable inline credentials, preserving line numbers."""
    text = re.sub(r"(https?://)[^\s/@]+@", r"\1[REDACTED]@", text)
    text = re.sub(
        r"\b(?:sk-[A-Za-z0-9_-]{16,}|gh[pousr]_[A-Za-z0-9]{20,}|"
        r"github_pat_[A-Za-z0-9_]{20,}|AKIA[A-Z0-9]{16})\b",
        "[REDACTED]",
        text,
    )
    text = re.sub(
        r"""(?i)(["']?(?:api[_-]?key|password|passwd|access[_-]?token|auth[_-]?token|client[_-]?secret)"""
        r"""["']?\s*[:=]\s*)(["'])([^\r\n]*?)\2""",
        lambda m: m[1] + m[2] + "[REDACTED]" + m[2],
        text,
    )
    return text
