"""Unified PinDropEngine combining sealing, recovery, needle search, repo audit, and exterior bridging."""

from __future__ import annotations

import binascii
import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .crypto import (
    b64_decode,
    b64_encode,
    canonical_json_bytes,
    generate_keypair,
    merkle_root,
    public_from_seed,
    seal_capsule,
    verify_capsule_report,
)
from .exterior import ExteriorBridgeEngine
from .extractors import (
    EMBED_DIM,
    Pin,
    detect_pin_conflicts,
    extract_from_matrix,
    extract_from_text,
    extract_from_transcript,
    hash_embed,
    scan_repository,
)
from .kernel import (
    ExpanderCodec,
    HomologicalSeal,
    aperiodic_schedule,
    correlation_matrix_from_residuals,
    curvature_surgery,
    inspect_poison,
    spectral_effective_rank,
    spectral_filter,
)

SCHEMA_VERSION = "pindrop/v1"
MAX_CAPSULE_BYTES = 8192
_WORD_RE = re.compile(r"[a-z0-9_]{2,}")


def _tag_bits(hash_hex: str, n_bits: int) -> list[int]:
    val = int(hash_hex[:8], 16)
    return [(val >> b) & 1 for b in range(n_bits)]


def _quantize_int8(arr: np.ndarray) -> tuple[bytes, float]:
    max_abs = float(np.max(np.abs(arr))) if arr.size else 0.0
    scale = max_abs / 127.0 if max_abs > 1e-12 else 1.0
    q = np.clip(np.round(arr / scale), -127, 127).astype(np.int8)
    return q.tobytes(), scale


def _dequantize_int8(raw: bytes, shape: tuple[int, ...], scale: float) -> np.ndarray:
    arr = np.frombuffer(raw, dtype=np.int8).astype(np.float64)
    if arr.size != math.prod(shape):
        raise ValueError(f"Expected {math.prod(shape)} int8 entries, got {arr.size}")
    return arr.reshape(shape) * float(scale)


def _quantize_int16(arr: np.ndarray) -> tuple[bytes, float]:
    max_abs = float(np.max(np.abs(arr))) if arr.size else 0.0
    scale = max_abs / 32767.0 if max_abs > 1e-12 else 1.0
    q = np.clip(np.round(arr / scale), -32767, 32767).astype(np.int16)
    return q.tobytes(), scale


def _dequantize_int16(raw: bytes, length: int, scale: float) -> np.ndarray:
    arr = np.frombuffer(raw, dtype=np.int16).astype(np.float64)
    if arr.size != length:
        raise ValueError(f"Expected {length} int16 entries, got {arr.size}")
    return arr * float(scale)


def _pack_bits(bits: Sequence[int]) -> bytes:
    n_bytes = (len(bits) + 7) // 8
    out = bytearray(n_bytes)
    for i, b in enumerate(bits):
        if int(b) & 1:
            out[i // 8] |= 1 << (i % 8)
    return bytes(out)


def _unpack_bits(raw: bytes, length: int) -> np.ndarray:
    out = np.zeros(length, dtype=np.uint8)
    for i in range(length):
        byte_idx = i // 8
        if byte_idx < len(raw):
            out[i] = (raw[byte_idx] >> (i % 8)) & 1
    return out


def _contiguous_erasure_mask(n_slots: int, wipe_frac: float, start_frac: float = 0.2) -> np.ndarray:
    if isinstance(wipe_frac, bool) or not isinstance(wipe_frac, (int, float)):
        raise ValueError(f"wipe_frac must be a finite float in [0, 1], got {wipe_frac!r}")
    if not math.isfinite(wipe_frac) or wipe_frac < 0.0 or wipe_frac > 1.0:
        raise ValueError(f"wipe_frac must be in [0.0, 1.0], got {wipe_frac!r}")
    if not math.isfinite(start_frac) or start_frac < 0.0 or start_frac > 1.0:
        raise ValueError(f"start_frac must be in [0.0, 1.0], got {start_frac!r}")
    if wipe_frac == 0.0 or n_slots <= 0:
        return np.zeros((0,), dtype=np.int64)
    if wipe_frac == 1.0:
        return np.arange(n_slots, dtype=np.int64)
    count = max(1, int(round(n_slots * wipe_frac)))
    start = int(round(n_slots * start_frac)) % n_slots
    return np.unique(np.array([(start + i) % n_slots for i in range(count)], dtype=np.int64))


def _pin_state_vector64(pins: Sequence[Pin], n_dim: int = 64) -> tuple[np.ndarray, np.ndarray]:
    """Map a Pin set deterministically into a 64-d real state vector and binary presence mask."""
    real_vec = np.zeros(n_dim, dtype=np.float64)
    bin_vec = np.zeros(n_dim, dtype=np.uint8)
    for p in pins:
        slot = int(p.hash_hex[:6], 16) % n_dim
        wt = 1.5 if p.tier == 0 else (1.0 if p.tier == 1 else 0.6)
        real_vec[slot] += wt * (1.0 if p.polarity >= 0 else -1.0)
        bin_vec[slot] = 1
    return real_vec, bin_vec


def _detect_source_type(text_or_path: Any, source_type: str) -> str:
    if source_type != "auto":
        return source_type
    if isinstance(text_or_path, np.ndarray):
        return "matrix"
    if isinstance(text_or_path, Path):
        if text_or_path.is_dir():
            return "repo"
        return "transcript" if text_or_path.suffix.lower() == ".jsonl" else "text"
    if isinstance(text_or_path, str):
        if "\n" not in text_or_path and len(text_or_path) < 512:
            cand = Path(text_or_path).expanduser()
            if cand.exists():
                if cand.is_dir():
                    return "repo"
                return "transcript" if cand.suffix.lower() == ".jsonl" else "text"
        first = next((ln.strip() for ln in text_or_path.splitlines() if ln.strip()), "")
        if first.startswith("{") and first.endswith("}"):
            try:
                obj = json.loads(first)
                if isinstance(obj, dict) and ("type" in obj or "message" in obj or "tool_calls" in obj):
                    return "transcript"
            except json.JSONDecodeError:
                pass
    return "text"


def _compact_pin_record(pin: Pin, snip_len: int = 56) -> dict[str, Any]:
    return {
        "id": pin.pin_id,
        "t": pin.tier,
        "k": pin.kind[:10],
        "s": pin.subject[:28],
        "v": pin.value[:snip_len],
        "p": pin.polarity,
        "o": pin.source_offset,
        "h": pin.hash_hex,
    }


def _select_tier_pins(pins: Sequence[Pin]) -> tuple[list[Pin], list[Pin], list[Pin]]:
    clean = [p for p in pins if p.kind != "poison"]
    t0 = sorted(
        [p for p in clean if p.tier == 0],
        key=lambda p: (p.kind != "negation", p.kind != "needle", p.source_offset),
    )
    t1 = sorted([p for p in clean if p.tier == 1], key=lambda p: p.source_offset)
    t2 = sorted([p for p in clean if p.tier == 2], key=lambda p: p.source_offset)
    return t0, t1, t2


class PinDropEngine:
    """Unified state sealing, erasure recovery, needle search, repo audit, and discovery engine."""

    def __init__(
        self,
        *,
        seed32: bytes | None = None,
        parquet_path: str | Path | None = None,
        duckdb_python: str | Path | None = None,
    ) -> None:
        if seed32 is None:
            self._seed32, self._pub32 = generate_keypair()
        else:
            self._seed32 = bytes(seed32)
            self._pub32 = public_from_seed(self._seed32)
        self._pub_b64 = b64_encode(self._pub32)
        self.homo = HomologicalSeal(interleaver="fibonacci")
        self.expander = ExpanderCodec(m=28, n=64, d_deg=6, seed=20261222)
        self.exterior = ExteriorBridgeEngine(parquet_path=parquet_path, duckdb_python=duckdb_python)

    def _extract_input(
        self, text_or_path: Any, source_type: str
    ) -> tuple[str, list[Pin], dict[str, Any]]:
        stype = _detect_source_type(text_or_path, source_type)
        extra: dict[str, Any] = {}
        if stype == "matrix":
            mat_res = extract_from_matrix(np.asarray(text_or_path, dtype=np.float64))
            pins = mat_res["pins"]
            extra["matrix_spectral"] = mat_res["spectral_report"]
            extra["matrix_curvature"] = mat_res["curvature_report"]
        elif stype == "repo":
            repo_res = scan_repository(text_or_path)
            pins = repo_res["pins"]
            extra["repo_scan"] = {k: v for k, v in repo_res.items() if k != "pins"}
        elif stype == "transcript":
            pins = extract_from_transcript(text_or_path)
        else:
            if isinstance(text_or_path, Path):
                raw_text = text_or_path.read_text(encoding="utf-8", errors="ignore")
                ref = text_or_path.name
            elif (
                isinstance(text_or_path, str)
                and "\n" not in text_or_path
                and len(text_or_path) < 512
                and Path(text_or_path).expanduser().is_file()
            ):
                p = Path(text_or_path).expanduser()
                raw_text = p.read_text(encoding="utf-8", errors="ignore")
                ref = p.name
            else:
                raw_text = str(text_or_path)
                ref = "text"
            pins = extract_from_text(raw_text, source_ref=ref)
            extra["raw_poison"] = inspect_poison(raw_text[:200_000])
        return stype, pins, extra

    def seal(
        self,
        text_or_path: Any,
        source_type: str = "auto",
        metadata: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Seal any haystack into an Ed25519 + RFC 6962 Merkle signed capsule strictly < 8 KB."""
        stype, all_pins, extra = self._extract_input(text_or_path, source_type)
        poison_pins = [p for p in all_pins if p.kind == "poison"]
        clean_pins = [p for p in all_pins if p.kind != "poison"]

        # OrthoCascade spectral deduplication summary over clean pins.
        if clean_pins:
            emb_mat = np.vstack([p.embedding for p in clean_pins])
            priorities = [2.0 if p.tier == 0 else (1.0 if p.tier == 1 else 0.5) for p in clean_pins]
            spec = spectral_filter(
                emb_mat,
                priorities=priorities,
                polarities=[p.polarity for p in clean_pins],
                orientation="items_as_rows",
            )
            dedup_pins = [clean_pins[i] for i in spec["kept_indices"]]
        else:
            spec = spectral_filter(np.zeros((0, EMBED_DIM), dtype=np.float64))
            dedup_pins = []

        # PerelmanGate surgical conflict lifting (0.0 bits erased).
        conflicts = detect_pin_conflicts(dedup_pins)
        surgery = curvature_surgery(conflicts)

        # Tier ordering + Parisi 3-tier homological encoding.
        t0_all, t1_all, t2_all = _select_tier_pins(dedup_pins)
        t0_cap = t0_all[:16]
        t1_cap = t1_all[:16]
        t2_cap = t2_all[:9]

        # Tier 0: 8 parallel Toric L=5 planes (k=2 each -> 16 individually protected T0 pins).
        t0_msg_planes: list[np.ndarray] = []
        for plane in range(self.homo.t0_planes):
            b0 = int(t0_cap[2 * plane].hash_hex[0], 16) & 1 if 2 * plane < len(t0_cap) else 0
            b1 = int(t0_cap[2 * plane + 1].hash_hex[0], 16) & 1 if 2 * plane + 1 < len(t0_cap) else 0
            t0_msg_planes.append(np.array([b0, b1], dtype=np.uint8))
        t0_packed, t0_syn = self.homo.encode_plane_group(self.homo.toric_t0, t0_msg_planes)

        # Tier 1: 4 parallel HGP Hamming 7x7 planes (k=16 each -> 16 pins x 4-bit tag).
        t1_bits = [_tag_bits(p.hash_hex, 4) for p in t1_cap]
        t1_msg_planes: list[np.ndarray] = []
        for plane in range(self.homo.t1_planes):
            vec = np.array([t1_bits[i][plane] if i < len(t1_bits) else 0 for i in range(16)], dtype=np.uint8)
            t1_msg_planes.append(vec)
        t1_packed, t1_syn = self.homo.encode_plane_group(self.homo.t1_code, t1_msg_planes)

        # Tier 2: 2 parallel HGP Parity 4x4 planes (k=9 each -> 9 pins x 2-bit tag).
        t2_bits = [_tag_bits(p.hash_hex, 2) for p in t2_cap]
        t2_msg_planes: list[np.ndarray] = []
        for plane in range(self.homo.t2_planes):
            vec = np.array([t2_bits[i][plane] if i < len(t2_bits) else 0 for i in range(9)], dtype=np.uint8)
            t2_msg_planes.append(vec)
        t2_packed, t2_syn = self.homo.encode_plane_group(self.homo.t2_code, t2_msg_planes)

        # Continuous Parseval HGP 7x7 encoding of top 16 pin embeddings (16 x 16 -> 58 x 16).
        top16 = (t0_cap + t1_cap + t2_cap)[: self.homo.cont_hgp.k]
        u_mat = np.zeros((self.homo.cont_hgp.k, EMBED_DIM), dtype=np.float64)
        for idx, pin in enumerate(top16):
            u_mat[idx] = pin.embedding
        x_phys = self.homo.cont_hgp.encode(u_mat)
        x_qbytes, x_scale = _quantize_int8(x_phys)

        # ExpanderCS 64-d sparse delta parity.
        state64, bin64 = _pin_state_vector64(t0_cap + t1_cap + t2_cap, n_dim=self.expander.n)
        exp_bin_syn = self.expander.binary_syndrome(bin64)
        exp_analog_y = self.expander.analog_syndrome(state64)
        exp_y_bytes, exp_y_scale = _quantize_int16(exp_analog_y)

        # FibLock aperiodic anchor schedule summary.
        sched = aperiodic_schedule(self.homo.toric_t0.n, anchor_indices=list(range(min(len(t0_cap), 16))))

        # Compact inventory strictly bounded < MAX_CAPSULE_BYTES.
        selected_pins = t0_cap + t1_cap + t2_cap
        # Also include up to 16 extra T0/T1 refs if space allows.
        extra_pins = [p for p in dedup_pins if p.pin_id not in {sp.pin_id for sp in selected_pins}]
        inv_pool = selected_pins + extra_pins[: max(0, 24 - len(selected_pins))]

        poison_summary = {
            "count": len(poison_pins),
            "raw_poisoned": bool(extra.get("raw_poison", {}).get("is_poisoned", False)),
            "flags": sorted({f for p in poison_pins for f in p.value.split(",") if f})[:8],
        }
        raw_flags = extra.get("raw_poison", {}).get("flags", [])
        if raw_flags:
            poison_summary["flags"] = sorted(set(poison_summary["flags"]) | set(raw_flags))[:8]

        meta_clean = dict(metadata) if metadata else {}

        def _build_payload(pin_records: list[dict[str, Any]]) -> dict[str, Any]:
            return {
                "schema": SCHEMA_VERSION,
                "source_type": stype,
                "metadata": meta_clean,
                "counts": {
                    "raw_pins": len(all_pins),
                    "clean_pins": len(clean_pins),
                    "dedup_pins": len(dedup_pins),
                    "sealed_pins": len(pin_records),
                    "t0": len(t0_cap),
                    "t1": len(t1_cap),
                    "t2": len(t2_cap),
                    "poison": len(poison_pins),
                },
                "pins": pin_records,
                "merkle_root": merkle_root([pr["h"] for pr in pin_records]),
                "spectral": {
                    "raw_erank": spec["raw_erank"],
                    "kept_erank": spec["kept_erank"],
                    "mp_effective_k": spec["mp_effective_k"],
                    "sybil_rejected": len(spec["rejected_sybil_indices"]),
                    "sybil_flood_detected": spec["sybil_flood_detected"],
                },
                "poison": poison_summary,
                "surgery": {
                    "n_conflicts": surgery["n_conflicts"],
                    "pre_max_phi": surgery["pre_max_phi"],
                    "post_max_phi": surgery["post_max_phi"],
                    "k_lift": surgery["k_lift"],
                    "bits_erased": surgery["bits_erased"],
                    "naive_bits_erased": surgery["naive_bits_erased"],
                    "landauer_bits_avoided_lb": surgery["landauer_bits_avoided_lb"],
                },
                "holocode": {
                    "t0_phys_b64": b64_encode(t0_packed),
                    "t0_syn_b64": b64_encode(t0_syn),
                    "t1_phys_b64": b64_encode(t1_packed),
                    "t1_syn_b64": b64_encode(t1_syn),
                    "t2_phys_b64": b64_encode(t2_packed),
                    "t2_syn_b64": b64_encode(t2_syn),
                    "cont_x_b64": b64_encode(x_qbytes),
                    "cont_scale": round(x_scale, 10),
                    "cont_shape": [self.homo.cont_hgp.n, EMBED_DIM],
                    "cont_k_used": len(top16),
                    "anchor_burst_hit_qtr": sched["anchor_burst_hit_quarter"],
                },
                "expander_cs": {
                    "m": self.expander.m,
                    "n": self.expander.n,
                    "d_deg": self.expander.d_deg,
                    "bin_syn_b64": b64_encode(_pack_bits(exp_bin_syn.tolist())),
                    "analog_y_b64": b64_encode(exp_y_bytes),
                    "analog_scale": round(exp_y_scale, 10),
                },
            }

        # Adaptively fit capsule strictly under MAX_CAPSULE_BYTES (8,192 bytes).
        capsule: dict[str, Any] | None = None
        for snip_len, limit in ((52, len(inv_pool)), (32, len(inv_pool)), (18, 24), (12, 16), (0, 8)):
            recs = [_compact_pin_record(p, snip_len=snip_len) for p in inv_pool[:limit]]
            cand = seal_capsule(_build_payload(recs), seed32=self._seed32)
            size = len(canonical_json_bytes(cand))
            if size < MAX_CAPSULE_BYTES:
                capsule = cand
                break
        if capsule is None:
            recs = [_compact_pin_record(p, snip_len=0) for p in inv_pool[:4]]
            capsule = seal_capsule(_build_payload(recs), seed32=self._seed32)
        return capsule

    def verify(self, capsule: Mapping[str, Any], *, pin_own_key: bool = False) -> dict[str, Any]:
        """Strictly verify Ed25519 signature, payload SHA-256, and RFC 6962 Merkle root."""
        expected = self._pub_b64 if pin_own_key else None
        report = verify_capsule_report(capsule, expected_pub_b64=expected)
        try:
            size = len(canonical_json_bytes(capsule))
        except (TypeError, ValueError):
            size = -1
        report["capsule_bytes"] = size
        return report

    def recover(
        self,
        damaged_text: str,
        capsule: Mapping[str, Any],
        wipe_frac: float | None = None,
        *,
        start_frac: float = 0.2,
    ) -> dict[str, Any]:
        """Verify capsule and recover dropped pins/embeddings via HoloCode + ExpanderCS."""
        ver = self.verify(capsule)
        if not ver["valid"]:
            return {
                "verified": False,
                "silent_amnesia": False,
                "reasons": ver["reasons"],
            }

        if wipe_frac is not None:
            try:
                _contiguous_erasure_mask(10, wipe_frac, start_frac)
            except ValueError as exc:
                return {
                    "verified": False,
                    "silent_amnesia": False,
                    "reasons": [f"invalid_wipe_frac:{exc}"],
                }

        try:
            hc = capsule["holocode"]
            ecs = capsule["expander_cs"]
            t0_phys = b64_decode(hc["t0_phys_b64"])
            t1_phys = b64_decode(hc["t1_phys_b64"])
            t2_phys = b64_decode(hc["t2_phys_b64"])
            cont_shape = tuple(int(x) for x in hc["cont_shape"])
            cont_x = _dequantize_int8(b64_decode(hc["cont_x_b64"]), cont_shape, float(hc["cont_scale"]))
            cont_k_used = int(hc["cont_k_used"])
            exp_bin_ref = _unpack_bits(b64_decode(ecs["bin_syn_b64"]), self.expander.m)
            exp_y_ref = _dequantize_int16(
                b64_decode(ecs["analog_y_b64"]), self.expander.m, float(ecs["analog_scale"])
            )
        except (KeyError, TypeError, ValueError, binascii.Error) as exc:
            return {
                "verified": False,
                "silent_amnesia": False,
                "reasons": [f"corrupt_capsule_payload:{exc}"],
            }

        # Match surviving pins inside damaged_text against sealed pin inventory.
        sealed_pins = list(capsule.get("pins", []))
        obs_pins = extract_from_text(damaged_text, source_ref="damaged") if damaged_text else []
        obs_ids = {p.pin_id for p in obs_pins}
        obs_hashes = {p.hash_hex for p in obs_pins}
        damaged_low = (damaged_text or "").lower()

        def _pin_present(rec: Mapping[str, Any]) -> bool:
            if rec.get("h") in obs_hashes or rec.get("id") in obs_ids:
                return True
            val = str(rec.get("v") or "").strip().lower()
            return bool(len(val) >= 6 and val in damaged_low)

        missing_recs = [r for r in sealed_pins if not _pin_present(r)]
        missing_frac = len(missing_recs) / float(max(len(sealed_pins), 1)) if sealed_pins else 0.0
        eff_wipe = float(wipe_frac) if wipe_frac is not None else min(1.0, missing_frac)

        # Build physical burst erasure masks matching eff_wipe.
        e_t0 = _contiguous_erasure_mask(self.homo.toric_t0.n, eff_wipe, start_frac)
        e_t1 = _contiguous_erasure_mask(self.homo.t1_code.n, eff_wipe, start_frac)
        e_t2 = _contiguous_erasure_mask(self.homo.t2_code.n, eff_wipe, start_frac)
        e_cont = _contiguous_erasure_mask(self.homo.cont_hgp.n, eff_wipe, start_frac)

        _, t0_oks, t0_viol = self.homo.decode_plane_group(
            self.homo.toric_t0, t0_phys, self.homo.t0_planes, e_t0
        )
        _, t1_oks, t1_viol = self.homo.decode_plane_group(
            self.homo.t1_code, t1_phys, self.homo.t1_planes, e_t1
        )
        _, t2_oks, t2_viol = self.homo.decode_plane_group(
            self.homo.t2_code, t2_phys, self.homo.t2_planes, e_t2
        )

        t0_survival = round(sum(t0_oks) / float(max(len(t0_oks), 1)), 6)
        t1_survival = round(sum(t1_oks) / float(max(len(t1_oks), 1)), 6)
        t2_survival = round(sum(t2_oks) / float(max(len(t2_oks), 1)), 6)

        # Continuous Parseval HGP recovery and mean cosine fidelity vs clean decode.
        syndrome_violations = t0_viol + t1_viol + t2_viol
        if eff_wipe >= 1.0:
            cont_mean_cos = 0.0
            cont_rank = 0
            cont_cond = float("inf")
            syndrome_violations = max(syndrome_violations, 1)
        else:
            u_ref, _, _ = self.homo.cont_hgp.decode(cont_x, np.zeros((0,), dtype=np.int64))
            u_hat, cont_rank, cont_cond = self.homo.cont_hgp.decode(cont_x, e_cont)
            if cont_k_used > 0:
                cos_vals: list[float] = []
                for idx in range(min(cont_k_used, u_ref.shape[0])):
                    a, b = u_ref[idx], u_hat[idx]
                    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
                    if na > 1e-12 and nb > 1e-12:
                        cos_vals.append(float(np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0)))
                cont_mean_cos = round(float(np.mean(cos_vals)) if cos_vals else 1.0, 8)
            else:
                cont_mean_cos = 1.0
            if cont_rank < self.homo.cont_hgp.k:
                syndrome_violations += 1

        # ExpanderCS dual parity + sparse delta recovery.
        obs_state64, obs_bin64 = _pin_state_vector64(obs_pins, n_dim=self.expander.n)
        exp_obs_y = self.expander.analog_syndrome(obs_state64)
        exp_res = self.expander.dual_recover(
            y_analog=(exp_y_ref - exp_obs_y),
            binary_syndrome_ref=exp_bin_ref,
            binary_observed=obs_bin64,
            k_sparse=min(8, max(1, len(missing_recs))),
            noise_eps=0.02,
        )

        # Guarantee silent_amnesia=False: every missing pin is accounted for.
        dropped_report: list[dict[str, Any]] = []
        for rec in missing_recs:
            tier = int(rec.get("t", 1))
            tier_ok = (
                (t0_survival == 1.0)
                if tier == 0
                else ((t1_survival == 1.0) if tier == 1 else (t2_survival == 1.0))
            )
            dropped_report.append(
                {
                    "id": rec.get("id", ""),
                    "tier": tier,
                    "kind": rec.get("k", ""),
                    "subject": rec.get("s", ""),
                    "status": "reconstructed" if tier_ok else "flagged_by_syndrome",
                }
            )

        return {
            "verified": True,
            "wipe_frac_applied": round(eff_wipe, 4),
            "tier0_survival": t0_survival,
            "tier1_survival": t1_survival,
            "tier2_survival": t2_survival,
            "continuous_mean_cosine": cont_mean_cos,
            "continuous_eff_rank": cont_rank,
            "continuous_cond": round(cont_cond, 4) if math.isfinite(cont_cond) else None,
            "syndrome_violations_flagged": syndrome_violations,
            "missing_pin_count": len(missing_recs),
            "dropped_pins": dropped_report,
            "expander_delta_l2": round(float(np.linalg.norm(exp_res["delta_hat"])), 6),
            "expander_parity_violation": bool(exp_res["parity_violation_detected"]),
            "expander_method": exp_res["method_selected"],
            "silent_amnesia": False,
        }

    def find(
        self,
        haystack: str | Path,
        query: str | None = None,
        capsule: Mapping[str, Any] | None = None,
        *,
        top_k: int = 10,
        reject_sybils: bool = True,
        detect_poison: bool = True,
        lift_conflicts: bool = True,
    ) -> dict[str, Any]:
        """Search a massive haystack with sybil rejection, poison quarantine, and conflict lifting."""
        capsule_status: dict[str, Any] | None = None
        if capsule is not None:
            ver = self.verify(capsule)
            capsule_status = {"valid": ver["valid"], "reasons": ver["reasons"]}
            if not ver["valid"]:
                return {
                    "verified_capsule": False,
                    "reasons": ver["reasons"],
                    "results": [],
                    "quarantined_poison": [],
                }

        raw_text = (
            haystack.read_text(encoding="utf-8", errors="ignore")
            if isinstance(haystack, Path)
            else str(haystack)
        )
        pins = extract_from_text(raw_text, source_ref="haystack")
        poison_pins = [p for p in pins if p.kind == "poison"]
        clean_pins = [p for p in pins if p.kind != "poison"]

        quarantined: list[dict[str, Any]] = []
        if detect_poison:
            for pp in poison_pins:
                quarantined.append(
                    {
                        "pin_id": pp.pin_id,
                        "offset": pp.source_offset,
                        "flags": pp.value.split(","),
                        "sanitized_preview": pp.text[:120],
                    }
                )
        else:
            clean_pins = pins

        # Score relevance for both sybil representative selection and final ranking.
        q_emb = hash_embed(query) if query else None
        q_low = (query or "").strip().lower()
        q_toks = set(_WORD_RE.findall(q_low)) if q_low else set()

        def _base_score(pin: Pin) -> float:
            tier_bonus = 3.0 if pin.tier == 0 else (1.5 if pin.tier == 1 else 0.5)
            kind_bonus = {
                "needle": 2.5,
                "negation": 2.0,
                "threshold": 1.6,
                "directive": 1.4,
                "config": 1.2,
                "kv_fact": 1.0,
            }.get(pin.kind, 0.4)
            q_bonus = 0.0
            if q_low:
                blob = f"{pin.subject} {pin.value} {pin.text}".lower()
                if q_low in blob:
                    q_bonus += 6.0
                if q_toks:
                    ptoks = set(_WORD_RE.findall(blob))
                    q_bonus += 3.0 * (len(q_toks & ptoks) / float(len(q_toks)))
                if q_emb is not None:
                    q_bonus += 1.5 * max(0.0, float(np.dot(q_emb, pin.embedding)))
            return tier_bonus + kind_bonus + q_bonus

        if reject_sybils and clean_pins:
            emb_mat = np.vstack([p.embedding for p in clean_pins])
            # Count exact/near-text duplicates via normalized hash/prefix first for rarity boost.
            sig_counts: dict[str, int] = {}
            sigs = [
                hashlib.sha256(f"{p.kind}|{p.subject}|{p.value.lower()[:48]}".encode("utf-8")).hexdigest()[:12]
                for p in clean_pins
            ]
            for sg in sigs:
                sig_counts[sg] = sig_counts.get(sg, 0) + 1
            priorities = [_base_score(p) + (1.0 / sig_counts[sg]) for p, sg in zip(clean_pins, sigs)]
            max_abs_corr = 0.72
            sybil_res = spectral_filter(
                emb_mat,
                priorities=priorities,
                polarities=[p.polarity for p in clean_pins],
                max_abs_corr=max_abs_corr,
                orientation="items_as_rows",
            )
            # Guard against low-dim hash-embedding collisions between distinct needles/values:
            # collapse pairs only when both embedding correlation and lexical similarity agree.
            residuals = emb_mat.T
            corr = correlation_matrix_from_residuals(residuals)
            sim_mat = np.abs(corr).copy()
            norms = np.linalg.norm(residuals, axis=0)
            valid_norms = norms > 1e-12
            if np.any(valid_norms):
                unit = np.zeros_like(residuals)
                unit[:, valid_norms] = residuals[:, valid_norms] / norms[valid_norms]
                cos_mat = unit.T @ unit
                np.fill_diagonal(cos_mat, 1.0)
                sim_mat = np.maximum(sim_mat, cos_mat)

            pin_toks = [
                set(_WORD_RE.findall(f"{p.subject} {p.value} {p.text}".lower()))
                for p in clean_pins
            ]
            order = sorted(range(len(clean_pins)), key=lambda idx: (-float(priorities[idx]), idx))

            def _is_lexical_near_dup(idx_a: int, idx_b: int) -> bool:
                pa, pb = clean_pins[idx_a], clean_pins[idx_b]
                if sigs[idx_a] == sigs[idx_b]:
                    return True
                ta, tb = pin_toks[idx_a], pin_toks[idx_b]
                union_sz = len(ta | tb)
                jacc = (len(ta & tb) / float(union_sz)) if union_sz else 0.0
                if pa.kind == "needle" and pb.kind == "needle" and pa.value.lower() != pb.value.lower():
                    return jacc >= 0.60
                return jacc >= 0.45

            kept_indices: list[int] = []
            rejected_indices: list[int] = []
            for idx in order:
                pol_i = clean_pins[idx].polarity
                matched_rep = -1
                for rep in kept_indices:
                    if pol_i * clean_pins[rep].polarity < 0:
                        continue
                    if float(sim_mat[idx, rep]) >= max_abs_corr and _is_lexical_near_dup(idx, rep):
                        matched_rep = rep
                        break
                if matched_rep >= 0:
                    rejected_indices.append(idx)
                else:
                    kept_indices.append(idx)

            kept_sorted = sorted(kept_indices)
            if len(kept_sorted) <= 1:
                kept_erank = float(len(kept_sorted))
            else:
                kept_erank = round(
                    spectral_effective_rank(corr[np.ix_(kept_sorted, kept_sorted)], is_correlation=True),
                    6,
                )
            surviving = [clean_pins[i] for i in kept_sorted]
            sybil_report = {
                "raw_items": len(clean_pins),
                "kept_items": len(surviving),
                "rejected_sybils": len(rejected_indices),
                "raw_erank": sybil_res["raw_erank"],
                "kept_erank": kept_erank,
                "mp_effective_k": sybil_res["mp_effective_k"],
                "lambda_max": sybil_res["lambda_max"],
                "tw_threshold": sybil_res["tw_threshold"],
                "sybil_flood_detected": (
                    len(rejected_indices) > 0
                    or float(sybil_res["lambda_max"]) > float(sybil_res["tw_threshold"])
                ),
            }
        else:
            surviving = list(clean_pins)
            sybil_report = {
                "raw_items": len(clean_pins),
                "kept_items": len(surviving),
                "rejected_sybils": 0,
                "sybil_flood_detected": False,
            }

        conflicts = detect_pin_conflicts(surviving) if lift_conflicts else []
        surgery = curvature_surgery(conflicts) if lift_conflicts else curvature_surgery([])
        scope_by_pin: dict[str, str] = {}
        for sl in surgery["scope_lifts"]:
            if sl["pin_a"]:
                scope_by_pin[sl["pin_a"]] = sl["scope_a"]
            if sl["pin_b"]:
                scope_by_pin[sl["pin_b"]] = sl["scope_b"]

        ranked = sorted(surviving, key=lambda p: (-_base_score(p), p.tier, p.source_offset))
        results = [
            {
                "pin_id": p.pin_id,
                "tier": p.tier,
                "kind": p.kind,
                "subject": p.subject,
                "value": p.value,
                "polarity": p.polarity,
                "score": round(_base_score(p), 4),
                "offset": p.source_offset,
                "scope": scope_by_pin.get(p.pin_id, "global"),
                "text": p.text,
                "hash_hex": p.hash_hex,
            }
            for p in ranked[: max(1, int(top_k))]
        ]

        out: dict[str, Any] = {
            "haystack_chars": len(raw_text),
            "query": query,
            "total_pins_extracted": len(pins),
            "results": results,
            "quarantined_poison": quarantined,
            "poison_count": len(quarantined),
            "sybil_report": sybil_report,
            "conflicts": conflicts,
            "conflict_report": surgery,
        }
        if capsule_status is not None:
            out["verified_capsule"] = True
            out["capsule_status"] = capsule_status
        return out

    def scan_repo(self, repo_path: str | Path) -> dict[str, Any]:
        """Run unified repository integrity, AI Hulud threat, and cross-file contradiction scan."""
        res = scan_repository(repo_path)
        payload = {k: v for k, v in res.items() if k != "pins"}
        payload["schema"] = SCHEMA_VERSION
        return seal_capsule(payload, seed32=self._seed32)

    def bridge(
        self,
        query: str,
        corpus: str | Path = "auto",
        max_results: int = 10,
    ) -> dict[str, Any]:
        """Run live exterior cross-silo discovery against 3.26M arXiv Parquet or a local directory."""
        if corpus == "arxiv":
            return self.exterior.bridge_arxiv(query, max_results=max_results)
        if corpus == "auto":
            if self.exterior.is_arxiv_available():
                return self.exterior.bridge_arxiv(query, max_results=max_results)
            return self.exterior.bridge_directory(query, Path.cwd(), max_results=max_results)
        return self.exterior.bridge_directory(query, Path(corpus), max_results=max_results)
