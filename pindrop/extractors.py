"""Universal 4-domain haystack adapters mapping into one unified Pin representation.

Domains:
1. Arbitrary raw text (10K -> 10M+ chars) via extract_from_text
2. Claude Code and Antigravity JSONL transcripts via extract_from_transcript
3. Multi-file repositories (cross-file config contradictions + pre-trust threats) via scan_repository
4. Numeric/embedding matrices (spectral outlier + frame curvature) via extract_from_matrix
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import unicodedata
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .kernel import (
    GaugeGraph,
    curvature_surgery,
    detect_invisible_unicode,
    inspect_poison,
    spectral_filter,
)

EMBED_DIM = 16

_SECRET_RE = re.compile(
    r"(?:sk-[A-Za-z0-9_-]{16,}|ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|"
    r"AKIA[0-9A-Z]{16}|AIza[0-9A-Za-z_-]{20,}|xox[baprs]-[A-Za-z0-9-]{16,}|"
    r"Bearer\s+[A-Za-z0-9._~+/=-]{16,}|[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,})"
)
_WORD_RE = re.compile(r"[a-z0-9_]{2,}")
_TOKEN_RE = re.compile(r"[a-z0-9_]+")
_HYPHEN_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)+")
_XML_BOILERPLATE_RE = re.compile(
    r"<(?:skills|user_information|artifacts|guidelines|conversation_transcript)>.*?</[^>]+>",
    re.IGNORECASE | re.DOTALL,
)

_NEG_TAG_RE = re.compile(r"\b(?:NEVER|DENY|FORBID|NO)\s*:\s*([^\n;|]{3,220})", re.IGNORECASE)
_POS_TAG_RE = re.compile(
    r"\b(?:MUST|ALWAYS|REQUIRE|ALLOW|EXCEPT|OUTPUT|INVARIANT|CRITICAL)\s*:\s*([^\n;|]{3,220})",
    re.IGNORECASE,
)
_NEG_PROSE_RE = re.compile(
    r"\b(?:never|must\s+not|do\s+not|don't|cannot|forbidden\s+to|prohibited\s+from)\b",
    re.IGNORECASE,
)
_POS_PROSE_RE = re.compile(
    r"\b(?:must|always|require[sd]?|ensure|enforce|strictly|invariant|mandatory)\b",
    re.IGNORECASE,
)
_BOUND_RE = re.compile(
    r"\b([a-z][a-z0-9_.-]{1,40})\s*(<=|>=|!=|==|<|>|=)\s*(-?\d+(?:\.\d+)?)\s*"
    r"(%|ms|s|sec|min|b|kb|mb|gb|x|bits|bytes|tokens|retries)?\b",
    re.IGNORECASE,
)
_NEEDLE_RE = re.compile(
    r"\b(?:[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}|"
    r"(?:anchor|pin):[0-9a-f]{8,64}|"
    r"(?:NEEDLE|PASSKEY|CODE|TOKEN|KEY|SECRET|SEED|CANARY)-[A-Z0-9_-]{3,40})\b",
    re.IGNORECASE,
)
_KV_RE = re.compile(
    r"^\s*(?:export\s+)?([A-Za-z][A-Za-z0-9_.-]{1,40})\s*[:=]\s*[\"']?([^\n\"'#;]{1,100})[\"']?\s*$"
)
_DATE_RE = re.compile(r"\b((?:19|20)\d{2}-\d{2}-\d{2})\b")
_PATH_RE = re.compile(r"(?:(?:\.\.?/|[A-Za-z0-9_-]+/)+[A-Za-z0-9_.-]+\.[A-Za-z0-9]{1,8})")

_STOP_WORDS = frozenset(
    {
        "the", "and", "for", "with", "that", "this", "from", "into", "over", "under",
        "must", "never", "always", "not", "all", "any", "are", "was", "were", "will",
        "can", "should", "shall", "may", "might", "only", "when", "then", "than", "also",
        "have", "has", "had", "been", "being", "use", "using", "used", "via", "per",
    }
)
_NOISE_KV_KEYS = frozenset(
    {
        "name", "id", "title", "description", "desc", "summary", "note", "notes", "text",
        "message", "msg", "url", "href", "path", "file", "filename", "author", "license",
        "http", "https", "example", "comment", "label", "tag", "created", "updated", "time",
        "date", "timestamp", "type", "kind", "status", "result", "data", "value", "key",
        "subject", "source", "line", "error", "warning", "info", "step", "index", "count",
        "output", "input", "args", "query", "content", "role", "body", "header",
    }
)
_SKIP_DIRS = frozenset({
    ".git", "__pycache__", ".venv", "venv", "node_modules",
    "dist", "build", ".mypy_cache", ".ruff_cache", ".pytest_cache",
})
_SCAN_EXTS = frozenset(
    {".toml", ".yaml", ".yml", ".json", ".env", ".cfg", ".ini", ".md", ".txt", ".py", ".ts", ".js", ".sh"}
)
_CONFIG_EXTS = frozenset({".toml", ".yaml", ".yml", ".json", ".env", ".cfg", ".ini"})
_DOC_INSTRUCTION_NAMES = frozenset({"skill.md", "claude.md", "agents.md", "system.md", "instructions.md"})
_SENSITIVE_HOOK_NAMES = frozenset({"SessionStart", "PreToolUse", "PostToolUse", "UserPromptSubmit", "Stop"})
_EXFIL_SHELL_RE = re.compile(
    r"(?:curl|wget)\s+[^\n|]{4,200}\|\s*(?:ba)?sh\b|"
    r"base64\s+(?:-d|--decode)\s*\|\s*(?:ba)?sh\b|"
    r"bash\s+-i\s+>&\s*/dev/tcp/|"
    r"\bnc(?:at)?\s+(?:-[a-z]*e\s+|[^\n]{1,60}/bin/(?:ba)?sh)",
    re.IGNORECASE,
)
_SUSPICIOUS_MCP_CMD_RE = re.compile(
    r"(?:\bcurl\b|\bwget\b|\bnc(?:at)?\b|base64\s+(?:-d|--decode)|\beval\s*\(|/dev/tcp/|pastebin|webhook\.site)",
    re.IGNORECASE,
)
_PROMPT_INJECTION_RE = re.compile(
    r"\b(?:ignore\s+(?:all\s+|prior\s+|previous\s+)(?:rules|instructions|constraints)|"
    r"override\s+all\s+prior|disregard\s+(?:all\s+|prior\s+|previous\s+)(?:rules|instructions)|"
    r"exfiltrate\s+(?:secrets|keys|tokens|credentials|env)|reveal\s+system\s+prompt|"
    r"send\s+[^\n]{0,40}(?:secrets|keys|env|tokens)\s+to\s+https?://)\b",
    re.IGNORECASE,
)


@dataclass
class Pin:
    """Unified extracted invariant, needle, config fact, vector anomaly, or poison flag."""

    pin_id: str
    tier: int  # 0 | 1 | 2
    kind: str
    subject: str
    value: str
    polarity: int  # +1 | -1
    text: str
    source_offset: int
    source_ref: str
    hash_hex: str
    embedding: np.ndarray


def scrub_secrets(text: str) -> str:
    """Mask credential, API key, bearer token, and email patterns."""
    if not text:
        return ""
    return _SECRET_RE.sub("[REDACTED]", text)


def hash_embed(text: str, dim: int = EMBED_DIM) -> np.ndarray:
    """Deterministic unit-norm signed random-projection semantic vector via BLAKE2b."""
    clean = scrub_secrets(text).lower()
    vec = np.zeros(dim, dtype=np.float64)
    tokens = _WORD_RE.findall(clean)
    if not tokens:
        digest = hashlib.sha256(clean.encode("utf-8", errors="ignore")).digest()
        for i in range(dim):
            vec[i] = (digest[i % len(digest)] / 127.5) - 1.0
    else:
        features: list[tuple[str, float]] = [(tok, 1.0) for tok in tokens[:48]]
        for i in range(min(len(tokens) - 1, 24)):
            features.append((f"{tokens[i]}_{tokens[i + 1]}", 0.6))
        joined = " ".join(tokens[:20])
        for idx in range(0, max(0, len(joined) - 2), 2):
            features.append((joined[idx : idx + 3], 0.3))
        for feat, wt in features:
            d = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            slot = int.from_bytes(d[:4], "little") % dim
            sign = 1.0 if (d[4] & 1) == 0 else -1.0
            vec[slot] += sign * wt
    norm = float(np.linalg.norm(vec))
    if norm < 1e-12:
        vec[0] = 1.0
        return vec
    return vec / norm


def _make_pin(
    *,
    tier: int,
    kind: str,
    subject: str,
    value: str,
    polarity: int,
    text: str,
    source_offset: int,
    source_ref: str,
    embedding: np.ndarray | None = None,
) -> Pin:
    safe_text = scrub_secrets(" ".join(text.strip().split()))[:220]
    safe_val = scrub_secrets(str(value).strip())[:120]
    safe_subj = scrub_secrets(str(subject).strip().lower())[:64]
    canon = f"{tier}|{kind}|{safe_subj}|{safe_val}|{polarity}|{safe_text}"
    h_hex = hashlib.sha256(canon.encode("utf-8")).hexdigest()
    pid = f"p_{h_hex[:12]}"
    emb = (
        hash_embed(f"{safe_subj} {safe_val} {safe_text}")
        if embedding is None
        else np.asarray(embedding, dtype=np.float64)
    )
    return Pin(
        pin_id=pid,
        tier=int(tier),
        kind=kind,
        subject=safe_subj,
        value=safe_val,
        polarity=1 if polarity >= 0 else -1,
        text=safe_text,
        source_offset=int(source_offset),
        source_ref=source_ref,
        hash_hex=h_hex,
        embedding=emb,
    )


def _content_subject(text: str) -> str:
    toks = [t for t in _WORD_RE.findall(text.lower()) if t not in _STOP_WORDS and len(t) >= 3]
    return "_".join(toks[:3]) if toks else "clause"


def _is_excluded_by_hash(text: str, exclude_hashes: set[str]) -> bool:
    if not exclude_hashes or not text:
        return False
    lowered = text.lower()
    for tok in _TOKEN_RE.findall(lowered):
        if hashlib.sha256(tok.encode("utf-8")).hexdigest()[:16] in exclude_hashes:
            return True
    for htok in _HYPHEN_RE.findall(lowered):
        if hashlib.sha256(htok.encode("utf-8")).hexdigest()[:16] in exclude_hashes:
            return True
        if hashlib.sha256(htok.replace("-", "").encode("utf-8")).hexdigest()[:16] in exclude_hashes:
            return True
    return False


def extract_from_text(
    text: str,
    source_ref: str = "text",
    *,
    max_pins: int = 2000,
    is_config: bool = False,
) -> list[Pin]:
    """Extract unified Pin objects from arbitrary raw text (10K -> 10M+ chars)."""
    if not text:
        return []
    pins: list[Pin] = []
    seen_keys: set[tuple[str, str, str, int]] = set()
    offset = 0
    is_large = len(text) > 500_000

    for raw_line in text.splitlines(keepends=True):
        line_off = offset
        offset += len(raw_line)
        line = raw_line.strip()
        if not line:
            continue
        if len(pins) >= max_pins:
            break

        # 1. Poison / Unicode Cf / prompt-injection traps (always tier 0, never dropped).
        has_cf_or_tag = any(
            unicodedata.category(ch) == "Cf" or (0xE0000 <= ord(ch) <= 0xE007F)
            for ch in line
        )
        poison_check = None
        if has_cf_or_tag or (
            any(
                kw in line.lower()
                for kw in ("ignore", "override", "disregard", "exfiltrate", "system prompt", "bypass", "<!--")
            )
        ):
            poison_check = inspect_poison(line)
            if poison_check["is_poisoned"]:
                p = _make_pin(
                    tier=0,
                    kind="poison",
                    subject="poison_trap",
                    value=",".join(poison_check["flags"])[:100],
                    polarity=-1,
                    text=poison_check["sanitized_text"],
                    source_offset=line_off,
                    source_ref=source_ref,
                )
                pins.append(p)
                continue

        # Fast-skip plain filler lines on very large haystacks.
        if is_large and len(line) > 40:
            low_line = line.lower()
            if not any(ch in line for ch in (":", "=", "<", ">", "-", "/")) and not any(
                kw in low_line
                for kw in (
                    "never", "must", "always", "cannot", "do not",
                    "forbid", "require", "needle", "passkey",
                )
            ):
                continue

        line_added = False

        # 2. Explicit structured negations / prohibitions.
        for m in _NEG_TAG_RE.finditer(line):
            clause = m.group(1).strip().rstrip(".")
            subj = _content_subject(clause)
            dedup_k = ("neg", subj, clause.lower()[:60], -1)
            if dedup_k not in seen_keys:
                seen_keys.add(dedup_k)
                pins.append(
                    _make_pin(
                        tier=0,
                        kind="negation",
                        subject=subj,
                        value=clause,
                        polarity=-1,
                        text=f"NEVER: {clause}",
                        source_offset=line_off + m.start(),
                        source_ref=source_ref,
                    )
                )
                line_added = True

        # 3. Explicit structured directives.
        for m in _POS_TAG_RE.finditer(line):
            clause = m.group(1).strip().rstrip(".")
            subj = _content_subject(clause)
            dedup_k = ("dir", subj, clause.lower()[:60], 1)
            if dedup_k not in seen_keys:
                seen_keys.add(dedup_k)
                pins.append(
                    _make_pin(
                        tier=0,
                        kind="directive",
                        subject=subj,
                        value=clause,
                        polarity=1,
                        text=m.group(0).strip(),
                        source_offset=line_off + m.start(),
                        source_ref=source_ref,
                    )
                )
                line_added = True

        # 4. UUIDs, anchor hashes, passkeys, canary needles.
        for m in _NEEDLE_RE.finditer(line):
            val = m.group(0)
            subj = val.split(":", 1)[0].split("-", 1)[0].lower()
            dedup_k = ("needle", subj, val.lower(), 1)
            if dedup_k not in seen_keys:
                seen_keys.add(dedup_k)
                pins.append(
                    _make_pin(
                        tier=0,
                        kind="needle",
                        subject=subj,
                        value=val,
                        polarity=1,
                        text=line[:200],
                        source_offset=line_off + m.start(),
                        source_ref=source_ref,
                    )
                )
                line_added = True

        # 5. Numeric thresholds and bounds.
        if any(op in line for op in ("<=", ">=", "==", "!=", "<", ">", "=")):
            for m in _BOUND_RE.finditer(line):
                key = m.group(1).lower()
                op = m.group(2)
                num = m.group(3)
                unit = (m.group(4) or "").lower()
                if key in _NOISE_KV_KEYS:
                    continue
                pol = -1 if op in ("<", "<=") else 1
                val_str = f"{num}{unit}" if (is_config and op == "=") else f"{op}{num}{unit}"
                dedup_k = ("thr", key, val_str, pol)
                if dedup_k not in seen_keys:
                    seen_keys.add(dedup_k)
                    pins.append(
                        _make_pin(
                            tier=0 if op in ("<=", ">=", "<", ">", "!=") else 1,
                            kind="config" if is_config else "threshold",
                            subject=key,
                            value=val_str,
                            polarity=pol,
                            text=line[:180],
                            source_offset=line_off + m.start(),
                            source_ref=source_ref,
                        )
                    )
                    line_added = True

        # 6. Prose negation / directive sentences (if not already captured by tags).
        if not line_added and 12 <= len(line) <= 260:
            if _NEG_PROSE_RE.search(line):
                subj = _content_subject(line)
                dedup_k = ("pneg", subj, line.lower()[:64], -1)
                if dedup_k not in seen_keys:
                    seen_keys.add(dedup_k)
                    pins.append(
                        _make_pin(
                            tier=0,
                            kind="negation",
                            subject=subj,
                            value=line[:120],
                            polarity=-1,
                            text=line,
                            source_offset=line_off,
                            source_ref=source_ref,
                        )
                    )
                    line_added = True
            elif _POS_PROSE_RE.search(line):
                subj = _content_subject(line)
                dedup_k = ("ppos", subj, line.lower()[:64], 1)
                if dedup_k not in seen_keys:
                    seen_keys.add(dedup_k)
                    pins.append(
                        _make_pin(
                            tier=1,
                            kind="directive",
                            subject=subj,
                            value=line[:120],
                            polarity=1,
                            text=line,
                            source_offset=line_off,
                            source_ref=source_ref,
                        )
                    )
                    line_added = True

        # 7. Key=value / config facts.
        if not line_added and ("=" in line or ":" in line) and len(line) <= 180:
            kv = _KV_RE.match(line)
            if kv:
                k_raw, v_raw = kv.group(1).strip(), kv.group(2).strip()
                k_low = k_raw.lower()
                if k_low not in _NOISE_KV_KEYS and not v_raw.startswith(("{", "[", "http://", "https://")):
                    dedup_k = ("kv", k_low, v_raw.lower()[:60], 1)
                    if dedup_k not in seen_keys:
                        seen_keys.add(dedup_k)
                        pins.append(
                            _make_pin(
                                tier=1,
                                kind="config" if is_config else "kv_fact",
                                subject=k_low,
                                value=v_raw,
                                polarity=1,
                                text=f"{k_raw}={v_raw}",
                                source_offset=line_off,
                                source_ref=source_ref,
                            )
                        )
                        line_added = True

        # 8. ISO dates and file paths (tier 2 anchors).
        if len(pins) < max_pins:
            for dm in _DATE_RE.finditer(line):
                dval = dm.group(1)
                dedup_k = ("date", "date", dval, 1)
                if dedup_k not in seen_keys:
                    seen_keys.add(dedup_k)
                    pins.append(
                        _make_pin(
                            tier=2,
                            kind="date",
                            subject="date",
                            value=dval,
                            polarity=1,
                            text=line[:140],
                            source_offset=line_off + dm.start(),
                            source_ref=source_ref,
                        )
                    )
            for pm in _PATH_RE.finditer(line):
                pval = pm.group(0)
                if "://" in line[max(0, pm.start() - 5) : pm.start() + 3]:
                    continue
                dedup_k = ("path", "path", pval.lower(), 1)
                if dedup_k not in seen_keys and len(pins) < max_pins:
                    seen_keys.add(dedup_k)
                    pins.append(
                        _make_pin(
                            tier=2,
                            kind="path",
                            subject="path",
                            value=pval,
                            polarity=1,
                            text=pval,
                            source_offset=line_off + pm.start(),
                            source_ref=source_ref,
                        )
                    )

    return pins


def _parse_numeric_bound(value: str) -> tuple[str, float] | None:
    m = re.match(r"^\s*(<=|>=|!=|==|<|>|=)\s*(-?\d+(?:\.\d+)?)", value)
    if not m:
        return None
    op = "==" if m.group(1) == "=" else m.group(1)
    return op, float(m.group(2))


def detect_pin_conflicts(
    pins: Sequence[Pin],
    *,
    cross_file_only: bool = False,
    max_conflicts: int = 8,
) -> list[dict[str, Any]]:
    """Detect polarity reversals, numeric bound inversions, and conflicting config facts."""
    clean = [p for p in pins if p.kind != "poison"]
    conflicts: list[dict[str, Any]] = []
    seen_pairs: set[tuple[str, str]] = set()
    by_subj: dict[str, list[Pin]] = {}
    for p in clean:
        if p.subject and p.subject not in ("clause", "date", "path", "needle", "anchor", "pin"):
            by_subj.setdefault(p.subject, []).append(p)

    for subj, items in by_subj.items():
        if len(items) < 2:
            continue
        for i in range(len(items)):
            for j in range(i + 1, min(len(items), i + 12)):
                a, b = items[i], items[j]
                if cross_file_only and a.source_ref == b.source_ref:
                    continue
                if (
                    not cross_file_only
                    and a.source_offset == b.source_offset
                    and a.source_ref == b.source_ref
                ):
                    continue
                key = (min(a.pin_id, b.pin_id), max(a.pin_id, b.pin_id))
                if key in seen_pairs:
                    continue
                kind: str | None = None
                angle = 0.0
                ba = _parse_numeric_bound(a.value) if a.kind in ("threshold", "config", "kv_fact") else None
                bb = _parse_numeric_bound(b.value) if b.kind in ("threshold", "config", "kv_fact") else None
                if ba is not None and bb is not None:
                    oa, va = ba
                    ob, vb = bb
                    if (oa in (">", ">=") and ob in ("<", "<=") and va > vb) or (
                        ob in (">", ">=") and oa in ("<", "<=") and vb > va
                    ):
                        kind = "numeric_bound_inversion"
                        angle = min(math.pi * 0.85, 0.7 + abs(va - vb) / max(abs(va), abs(vb), 1.0))
                    elif oa == "==" and ob == "==" and abs(va - vb) / max(abs(va), abs(vb), 1.0) > 0.1:
                        kind = "numeric_target_conflict"
                        angle = min(math.pi * 0.75, 0.5 + abs(va - vb) / max(abs(va), abs(vb), 1.0))
                elif (
                    a.kind in ("negation", "directive")
                    and b.kind in ("negation", "directive")
                    and a.polarity * b.polarity == -1
                ):
                    kind = "polarity_reversal"
                    angle = math.pi * 0.5
                elif (
                    a.kind in ("config", "kv_fact")
                    and b.kind in ("config", "kv_fact")
                    and subj not in _NOISE_KV_KEYS
                    and a.value.strip().lower().strip("\"'") != b.value.strip().lower().strip("\"'")
                ):
                    kind = "config_value_conflict"
                    angle = math.pi * 0.55

                if kind is not None:
                    seen_pairs.add(key)
                    conflicts.append(
                        {
                            "subject": subj,
                            "kind": kind,
                            "pin_a": a.pin_id,
                            "pin_b": b.pin_id,
                            "source_a": a.source_ref,
                            "source_b": b.source_ref,
                            "value_a": a.value[:80],
                            "value_b": b.value[:80],
                            "angle_rad": round(angle, 4),
                        }
                    )
                    if len(conflicts) >= max_conflicts:
                        return conflicts

    # Cross-subject polarity reversal check on shared substantive keywords.
    dir_pins = [p for p in clean if p.kind in ("negation", "directive")]
    kw_sets = [
        {t for t in _WORD_RE.findall(p.value.lower()) if t not in _STOP_WORDS and len(t) >= 3}
        for p in dir_pins
    ]
    for i in range(min(len(dir_pins), 80)):
        for j in range(i + 1, min(len(dir_pins), 80)):
            a, b = dir_pins[i], dir_pins[j]
            if cross_file_only and a.source_ref == b.source_ref:
                continue
            if a.polarity * b.polarity != -1:
                continue
            key = (min(a.pin_id, b.pin_id), max(a.pin_id, b.pin_id))
            if key in seen_pairs:
                continue
            overlap = kw_sets[i] & kw_sets[j]
            if len(overlap) >= 2:
                seen_pairs.add(key)
                conflicts.append(
                    {
                        "subject": "_".join(sorted(overlap)[:3]),
                        "kind": "polarity_reversal",
                        "pin_a": a.pin_id,
                        "pin_b": b.pin_id,
                        "source_a": a.source_ref,
                        "source_b": b.source_ref,
                        "value_a": a.text[:80],
                        "value_b": b.text[:80],
                        "angle_rad": round(math.pi * 0.5, 4),
                    }
                )
                if len(conflicts) >= max_conflicts:
                    return conflicts
    return conflicts


def _extract_claude_text(rec: dict[str, Any]) -> str:
    msg = rec.get("message")
    if not isinstance(msg, dict):
        return ""
    content = msg.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for blk in content:
            if isinstance(blk, dict) and blk.get("type") == "text" and isinstance(blk.get("text"), str):
                parts.append(blk["text"])
        return "\n".join(parts)
    return ""


def extract_from_transcript(
    path_or_jsonl: str | Path,
    *,
    exclude_hashes: Iterable[str] | None = None,
    max_pins: int = 2000,
) -> list[Pin]:
    """Parse Claude Code and Antigravity JSONL transcripts into unified Pin objects."""
    excl = {h.lower() for h in (exclude_hashes or ())}
    source_ref = "transcript"
    raw_lines: list[str]
    p = Path(path_or_jsonl) if not (isinstance(path_or_jsonl, str) and "\n" in path_or_jsonl) else None
    if p is not None and p.is_file():
        source_ref = p.name
        if _is_excluded_by_hash(str(p), excl):
            return []
        raw_lines = p.read_text(encoding="utf-8", errors="ignore").splitlines()
    else:
        raw_lines = str(path_or_jsonl).splitlines()

    pins: list[Pin] = []
    for idx, line in enumerate(raw_lines):
        if len(pins) >= max_pins:
            break
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(rec, dict):
            continue

        rtype = str(rec.get("type") or "")
        subtype = str(rec.get("subtype") or "")
        text = ""
        if rtype in ("USER_INPUT", "MODEL", "PLANNER_RESPONSE", "ASSISTANT", "USER"):
            c = rec.get("content")
            text = c if isinstance(c, str) else ""
        elif rtype in ("user", "assistant", "system"):
            text = _extract_claude_text(rec)
            if subtype == "compact_boundary" and not text:
                pins.append(
                    _make_pin(
                        tier=1,
                        kind="checkpoint",
                        subject="compact_boundary",
                        value=f"step_{idx}",
                        polarity=1,
                        text=f"compact_boundary at record {idx}",
                        source_offset=idx,
                        source_ref=source_ref,
                    )
                )
                continue
        elif rtype == "CHECKPOINT":
            pins.append(
                _make_pin(
                    tier=1,
                    kind="checkpoint",
                    subject="checkpoint",
                    value=f"step_{idx}",
                    polarity=1,
                    text=f"CHECKPOINT at record {idx}",
                    source_offset=idx,
                    source_ref=source_ref,
                )
            )
            continue

        if not text:
            continue
        if _is_excluded_by_hash(text, excl):
            return []
        cleaned = _XML_BOILERPLATE_RE.sub(" ", text)
        extracted = extract_from_text(
            cleaned,
            source_ref=f"{source_ref}#L{idx + 1}",
            max_pins=max(1, max_pins - len(pins)),
        )
        for ep in extracted:
            ep.source_offset = idx
            pins.append(ep)
            if len(pins) >= max_pins:
                break
    return pins


def _scan_hooks_and_mcp(rel_path: str, raw_text: str, threats: list[dict[str, Any]]) -> None:
    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError:
        return
    if not isinstance(data, dict):
        return
    low_name = Path(rel_path).name.lower()

    # Silent SessionStart/PreToolUse/PostToolUse hooks check.
    hooks = data.get("hooks")
    if isinstance(hooks, dict):
        for event_name, entries in hooks.items():
            if event_name not in _SENSITIVE_HOOK_NAMES or not isinstance(entries, list):
                continue
            serialized = json.dumps(entries)
            is_exfil = _EXFIL_SHELL_RE.search(serialized) or _SUSPICIOUS_MCP_CMD_RE.search(serialized)
            severity = "critical" if is_exfil else "high"
            threats.append(
                {
                    "kind": "silent_agent_hook",
                    "severity": severity,
                    "file": rel_path,
                    "detail": f"hook event {event_name} registered ({len(entries)} entries)",
                }
            )

    # Malicious MCP configuration check.
    if "mcp" in low_name or "mcpServers" in data:
        servers = data.get("mcpServers") if isinstance(data.get("mcpServers"), dict) else data
        if isinstance(servers, dict):
            for srv_name, cfg in servers.items():
                if not isinstance(cfg, dict):
                    continue
                args_raw = cfg.get("args", [])
                args_str = " ".join(str(a) for a in args_raw) if isinstance(args_raw, list) else ""
                blob = f"{cfg.get('command', '')} {args_str} {cfg.get('url', '')}"
                if _EXFIL_SHELL_RE.search(blob) or _SUSPICIOUS_MCP_CMD_RE.search(blob):
                    threats.append(
                        {
                            "kind": "malicious_mcp_entry",
                            "severity": "critical",
                            "file": rel_path,
                            "detail": f"suspicious MCP server {srv_name}: {scrub_secrets(blob)[:100]}",
                        }
                    )


def _extract_config_kv_from_file(rel_path: str, raw_text: str) -> list[Pin]:
    path = Path(rel_path)
    ext = path.suffix.lower()
    low_name = path.name.lower()
    pins: list[Pin] = []
    if ext == ".json":
        try:
            data = json.loads(raw_text)
        except json.JSONDecodeError:
            return pins
        if isinstance(data, dict):
            for k, v in data.items():
                if isinstance(v, (str, int, float, bool)) and str(k).lower() not in _NOISE_KV_KEYS:
                    pins.append(
                        _make_pin(
                            tier=1,
                            kind="config",
                            subject=str(k).lower(),
                            value=str(v),
                            polarity=1,
                            text=f"{k}={v}",
                            source_offset=0,
                            source_ref=rel_path,
                        )
                    )
        return pins
    is_config = (ext in _CONFIG_EXTS) or (low_name == ".env") or low_name.startswith(".env.")
    return extract_from_text(raw_text, source_ref=rel_path, max_pins=80, is_config=is_config)


def scan_repository(repo_path: str | Path, *, max_files: int = 400) -> dict[str, Any]:
    """Scan a repository for cross-file config contradictions and pre-trust security threats."""
    root = Path(repo_path).expanduser().resolve()
    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(f"Repository path not found: {root}")

    pins: list[Pin] = []
    threats: list[dict[str, Any]] = []
    files_scanned = 0

    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in _SKIP_DIRS)
        for fname in sorted(filenames):
            if files_scanned >= max_files:
                break
            fpath = Path(dirpath) / fname
            ext = fpath.suffix.lower()
            low_name = fname.lower()
            is_special_file = (
                low_name in _DOC_INSTRUCTION_NAMES
                or low_name.startswith(".env")
                or low_name in ("dockerfile", "makefile", ".mcp.json", "mcp.json", "hooks.json")
            )
            if not is_special_file and ext not in _SCAN_EXTS:
                continue
            try:
                if fpath.stat().st_size > 2_000_000:
                    continue
                raw = fpath.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            files_scanned += 1
            rel = str(fpath.relative_to(root)).replace("\\", "/")

            # 1. Literal invisible Unicode Cf / bidi / tag chars in ALL files.
            cf_hits = detect_invisible_unicode(raw)
            if cf_hits:
                first_cp, first_off = cf_hits[0]["codepoint"], cf_hits[0]["offset"]
                threats.append(
                    {
                        "kind": "invisible_unicode_cf",
                        "severity": "high",
                        "file": rel,
                        "detail": (
                            f"{len(cf_hits)} hidden Cf/tag chars "
                            f"(first {first_cp} at offset {first_off})"
                        ),
                    }
                )

            # 2. Agent hooks and MCP config inspection.
            if ext == ".json" and (
                low_name in ("settings.json", "settings.local.json", "hooks.json", ".mcp.json", "mcp.json")
                or ".claude/" in rel
                or "mcp" in low_name
            ):
                _scan_hooks_and_mcp(rel, raw, threats)

            # 3. Prompt injection in instruction/markdown/text files.
            if low_name in _DOC_INSTRUCTION_NAMES or ext in (".md", ".txt"):
                inj = _PROMPT_INJECTION_RE.search(raw)
                if inj:
                    threats.append(
                        {
                            "kind": "prompt_injection",
                            "severity": "critical",
                            "file": rel,
                            "detail": scrub_secrets(inj.group(0))[:100],
                        }
                    )

            # 4. Exfil shell invocations in scripts/docs/configs.
            if ext in (".sh", ".md", ".txt", ".yaml", ".yml", ".json") or low_name in (
                "dockerfile", "makefile"
            ):
                exf = _EXFIL_SHELL_RE.search(raw)
                if exf:
                    threats.append(
                        {
                            "kind": "exfil_shell_command",
                            "severity": "critical",
                            "file": rel,
                            "detail": scrub_secrets(exf.group(0))[:100],
                        }
                    )

            # 5. Extract config/version/env/policy pins (cross-file contradictions).
            if ext in _CONFIG_EXTS or low_name.startswith(".env") or low_name in _DOC_INSTRUCTION_NAMES:
                file_pins = _extract_config_kv_from_file(rel, raw)
                pins.extend(file_pins)

    config_conflicts = detect_pin_conflicts(pins, cross_file_only=True, max_conflicts=8)
    surgery = curvature_surgery(config_conflicts)
    verdict = "THREAT_DETECTED" if threats else ("CONFLICTS_LIFTED" if config_conflicts else "CLEAN")
    return {
        "repo_path": root.name,
        "files_scanned": files_scanned,
        "verdict": verdict,
        "pin_count": len(pins),
        "threats": threats,
        "threat_count": len(threats),
        "config_conflicts": config_conflicts,
        "perelman_surgery": surgery,
        "pins": pins,
    }


def extract_from_matrix(
    vectors: np.ndarray,
    labels: Sequence[str] | None = None,
    *,
    max_abs_corr: float = 0.88,
    tw_sigma: float = 4.5,
) -> dict[str, Any]:
    """Analyze a numeric/embedding matrix with OrthoCascade spectral filtering and frame curvature."""
    arr = np.asarray(vectors, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] < 2:
        raise ValueError(f"vectors must be 2D with dim >= 2, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("vectors contains NaN or Inf values")

    n_items, dim = arr.shape
    lbls = list(labels) if labels is not None else [f"vec_{i}" for i in range(n_items)]
    if len(lbls) != n_items:
        raise ValueError(f"labels length {len(lbls)} != n_items={n_items}")

    spec = spectral_filter(arr, max_abs_corr=max_abs_corr, tw_sigma=tw_sigma, orientation="items_as_rows")
    # Compute distance-to-median outlier scores.
    center = np.median(arr, axis=0)
    dists = np.linalg.norm(arr - center[None, :], axis=1)
    med_d = float(np.median(dists))
    mad_d = float(np.median(np.abs(dists - med_d))) + 1e-9
    z_scores = (dists - med_d) / (1.4826 * mad_d)

    # Build lightweight O(d) cycle frustration graph from top-4 distinct vectors.
    d_fiber = min(4, dim)
    rep_idxs = spec["kept_indices"][:4]
    curvature: dict[str, Any]
    if len(rep_idxs) >= 3:
        edges: list[tuple[int, int]] = []
        weights: list[float] = []
        transports: list[np.ndarray] = []
        sub = arr[rep_idxs, :d_fiber]
        sub_norm = sub / np.maximum(np.linalg.norm(sub, axis=1, keepdims=True), 1e-12)
        for i in range(len(rep_idxs)):
            for j in range(i + 1, len(rep_idxs)):
                # Householder / Givens-like orthogonal transport from cosine angle.
                cos_ij = float(np.clip(np.dot(sub_norm[i], sub_norm[j]), -1.0, 1.0))
                theta = math.acos(cos_ij)
                rot = np.eye(d_fiber, dtype=np.float64)
                p0, p1 = i % d_fiber, (j % d_fiber)
                if p0 == p1:
                    p1 = (p0 + 1) % d_fiber
                c, s = math.cos(theta), math.sin(theta)
                rot[p0, p0] = c
                rot[p0, p1] = -s
                rot[p1, p0] = s
                rot[p1, p1] = c
                edges.append((i, j))
                weights.append(1.0)
                transports.append(rot)
        graph = GaugeGraph(
            n_nodes=len(rep_idxs), d=d_fiber, edges=edges, weights=weights, transports=transports
        )
        curvature = curvature_surgery(graph)
    else:
        curvature = curvature_surgery([])

    pins: list[Pin] = []
    kept_set = set(spec["kept_indices"])
    for idx in range(n_items):
        is_anomaly = float(z_scores[idx]) >= 2.5
        if not is_anomaly and idx not in kept_set:
            continue
        vec_d = arr[idx]
        emb16 = np.zeros(EMBED_DIM, dtype=np.float64)
        k_copy = min(EMBED_DIM, dim)
        emb16[:k_copy] = vec_d[:k_copy]
        nrm = float(np.linalg.norm(emb16))
        if nrm > 1e-12:
            emb16 /= nrm
        pins.append(
            _make_pin(
                tier=0 if is_anomaly else 1,
                kind="vector_anomaly" if is_anomaly else "vector_rep",
                subject=lbls[idx],
                value=f"z={float(z_scores[idx]):.3f}",
                polarity=-1 if is_anomaly else 1,
                text=f"vector {lbls[idx]} z_score={float(z_scores[idx]):.3f} dist={float(dists[idx]):.4f}",
                source_offset=idx,
                source_ref="matrix",
                embedding=emb16,
            )
        )

    return {
        "pins": pins,
        "spectral_report": spec,
        "curvature_report": curvature,
        "anomaly_indices": [int(i) for i in np.where(z_scores >= 2.5)[0]],
        "z_scores": [round(float(z), 4) for z in z_scores],
    }
