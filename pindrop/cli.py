"""Unified command-line interface for PinDrop."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import stat
import sys
from pathlib import Path
from typing import Any

from .bench import run_benchmark
from .crypto import canonical_json_bytes
from .engine import MAX_CAPSULE_BYTES, PinDropEngine

_HOOK_TEMPLATE = """#!/usr/bin/env bash
set -euo pipefail

STATE_DIR="${PINDROP_STATE_DIR:-$HOME/.local/share/pindrop/capsules}"
mkdir -p "$STATE_DIR"

TRANSCRIPT_PATH="${1:-}"
if [ -z "$TRANSCRIPT_PATH" ] && [ ! -t 0 ]; then
  HOOK_JSON="$(cat)"
  TRANSCRIPT_PATH="$(printf '%s' "$HOOK_JSON" | python3 -c '
import json, sys
try:
    data = json.load(sys.stdin)
except Exception:
    sys.exit(0)
for key in ("transcript_path", "transcriptPath", "path"):
    val = data.get(key)
    if isinstance(val, str) and val:
        print(val)
        break
')"
fi

if [ -z "$TRANSCRIPT_PATH" ] || [ ! -f "$TRANSCRIPT_PATH" ]; then
  echo "PinDrop PreCompact: no readable transcript path supplied; skipping seal." >&2
  exit 0
fi

HASH_ID="$(printf '%s' "$TRANSCRIPT_PATH" | python3 -c \\
  'import hashlib, sys; print(hashlib.sha256(sys.stdin.read().encode()).hexdigest()[:16])')"
OUT_FILE="$STATE_DIR/${HASH_ID}.pindrop.json"

if command -v pindrop >/dev/null 2>&1; then
  SEAL_OUT="$(pindrop seal "$TRANSCRIPT_PATH" --source-type transcript -o "$OUT_FILE" --json)"
else
  SEAL_OUT="$(python3 -m pindrop.cli seal "$TRANSCRIPT_PATH" --source-type transcript -o "$OUT_FILE" --json)"
fi

SUMMARY="$(printf '%s' "$SEAL_OUT" | python3 -c '
import json, os, sys
d = json.load(sys.stdin)
root = str(d.get("merkle_root", ""))[:16]
counts = d.get("counts", {})
out_path = sys.argv[1] if len(sys.argv) > 1 else ""
size = os.path.getsize(out_path) if out_path and os.path.isfile(out_path) else "?"
print(
    "sealed=%s t0=%s t1=%s poison=%s bytes=%s merkle=%s"
    % (
        counts.get("sealed_pins", 0),
        counts.get("t0", 0),
        counts.get("t1", 0),
        counts.get("poison", 0),
        size,
        root,
    )
)
' "$OUT_FILE")"

echo "PinDrop capsule sealed: ${OUT_FILE} (${SUMMARY})." \\
  "Verify: pindrop verify '${OUT_FILE}' |" \\
  "Recover: pindrop recover '${TRANSCRIPT_PATH}' --capsule '${OUT_FILE}'"
"""


def _read_text_input(target: str) -> str | Path:
    if target == "-":
        return sys.stdin.read()
    cand = Path(target).expanduser()
    if cand.exists():
        return cand
    return target


def _load_json_file(path_str: str) -> dict[str, Any]:
    path = Path(path_str).expanduser()
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path.name}")
    return data


def _print_json(data: Any) -> None:
    print(json.dumps(data, indent=2, ensure_ascii=False))


def _cmd_seal(args: argparse.Namespace) -> int:
    engine = PinDropEngine()
    inp = _read_text_input(args.input)
    capsule = engine.seal(inp, source_type=args.source_type)
    size = len(canonical_json_bytes(capsule))
    if args.output:
        out_path = Path(args.output).expanduser()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(capsule, indent=2, ensure_ascii=False), encoding="utf-8")

    if args.json:
        _print_json(capsule)
        return 0

    counts = capsule.get("counts", {})
    surg = capsule.get("surgery", {})
    spec = capsule.get("spectral", {})
    print(f"Sealed PinDrop capsule ({size} / {MAX_CAPSULE_BYTES} bytes, Ed25519 + RFC 6962 Merkle)")
    print(f"  Merkle root : {capsule.get('merkle_root', '')}")
    print(
        f"  Pins        : sealed={counts.get('sealed_pins', 0)} "
        f"(T0={counts.get('t0', 0)}, T1={counts.get('t1', 0)}, T2={counts.get('t2', 0)}) "
        f"poison={counts.get('poison', 0)}"
    )
    print(f"  Sybils      : rejected={spec.get('sybil_rejected', 0)} raw_erank={spec.get('raw_erank', 0)}")
    print(f"  Conflicts   : n={surg.get('n_conflicts', 0)} bits_erased={surg.get('bits_erased', 0.0)}")
    if args.output:
        print(f"  Saved to    : {args.output}")
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    engine = PinDropEngine()
    capsule = _load_json_file(args.capsule)
    report = engine.verify(capsule)
    if args.json:
        _print_json(report)
    else:
        verdict = "VALID" if report["valid"] else "INVALID"
        print(f"Capsule verification: {verdict}")
        print(f"  Bytes       : {report.get('capsule_bytes', '?')}")
        print(f"  Merkle root : {report.get('merkle_root', '')}")
        if report.get("reasons"):
            print(f"  Reasons     : {', '.join(report['reasons'])}")
    return 0 if report["valid"] else 1


def _cmd_recover(args: argparse.Namespace) -> int:
    engine = PinDropEngine()
    capsule = _load_json_file(args.capsule)
    inp = _read_text_input(args.damaged)
    damaged_text = inp.read_text(encoding="utf-8", errors="ignore") if isinstance(inp, Path) else str(inp)
    res = engine.recover(
        damaged_text,
        capsule,
        wipe_frac=args.wipe_frac,
        start_frac=args.start_frac,
    )
    if args.json:
        _print_json(res)
    else:
        if not res.get("verified"):
            print(f"Recovery aborted: invalid capsule ({', '.join(res.get('reasons', []))})")
            return 1
        print(f"PinDrop recovery (wipe={res['wipe_frac_applied'] * 100:.1f}%)")
        print(
            f"  Survival    : T0={res['tier0_survival'] * 100:.1f}% "
            f"T1={res['tier1_survival'] * 100:.1f}% "
            f"T2={res['tier2_survival'] * 100:.1f}%"
        )
        print(f"  Cont cosine : {res['continuous_mean_cosine']:.6f} (rank={res['continuous_eff_rank']})")
        print(
            f"  Dropped     : {res['missing_pin_count']} pins accounted for, "
            f"syndrome_violations={res['syndrome_violations_flagged']}, "
            f"silent_amnesia={res['silent_amnesia']}"
        )
    return 0 if res.get("verified") else 1


def _cmd_find(args: argparse.Namespace) -> int:
    engine = PinDropEngine()
    capsule = _load_json_file(args.capsule) if args.capsule else None
    inp = _read_text_input(args.haystack)
    res = engine.find(
        inp,
        query=args.query,
        capsule=capsule,
        top_k=args.top_k,
        reject_sybils=not args.no_sybils,
        detect_poison=not args.no_poison,
        lift_conflicts=not args.no_conflicts,
    )
    if args.json:
        _print_json(res)
        return 0 if res.get("verified_capsule", True) else 1

    if not res.get("verified_capsule", True):
        print(f"Capsule invalid: {', '.join(res.get('reasons', []))}")
        return 1
    sr = res["sybil_report"]
    cr = res["conflict_report"]
    print(
        f"Scanned {res['haystack_chars']:,} chars -> {res['total_pins_extracted']} pins | "
        f"sybils_rejected={sr['rejected_sybils']} | poison_quarantined={res['poison_count']} | "
        f"conflicts_lifted={cr['n_conflicts']} (bits_erased={cr['bits_erased']})"
    )
    print("\nTop ranked pins:")
    for idx, item in enumerate(res["results"], 1):
        print(
            f"  {idx:2d}. [T{item['tier']} {item['kind']}] score={item['score']:.2f} "
            f"scope={item['scope']} :: {item['value']}"
        )
    if res["quarantined_poison"]:
        print("\nQuarantined poison traps:")
        for trap in res["quarantined_poison"][:8]:
            print(f"  - offset={trap['offset']} flags={','.join(trap['flags'])}")
    return 0


def _cmd_scan_repo(args: argparse.Namespace) -> int:
    engine = PinDropEngine()
    res = engine.scan_repo(args.repo_path)
    if args.json:
        _print_json(res)
    else:
        print(
            f"Repo scan: {res['repo_path']} | verdict={res['verdict']} | "
            f"files={res['files_scanned']} threats={res['threat_count']} "
            f"conflicts={len(res.get('config_conflicts', []))}"
        )
        for th in res.get("threats", []):
            print(f"  [{th['severity'].upper()}] {th['kind']} ({th['file']}): {th['detail']}")
        for cf in res.get("config_conflicts", []):
            print(
                f"  [CONFLICT] {cf['subject']}: {cf['source_a']}={cf['value_a']} "
                f"vs {cf['source_b']}={cf['value_b']}"
            )
        print(f"  Merkle root : {res.get('merkle_root', '')}")
    if args.fail_on_threat and res.get("verdict") == "THREAT_DETECTED":
        return 1
    return 0


def _cmd_bridge(args: argparse.Namespace) -> int:
    engine = PinDropEngine()
    res = engine.bridge(args.query, corpus=args.corpus, max_results=args.max_results)
    if args.json:
        _print_json(res)
        return 0 if res.get("status") == "ok" else 1
    if res.get("status") != "ok":
        print(f"Bridge error ({res.get('status')}): {res.get('reason', 'unknown')}")
        return 1
    print(
        f"Exterior bridge ({res['mode']}, corpus={res.get('corpus_size', 0):,}, "
        f"{res.get('elapsed_s', 0):.2f}s) for: {res['query']}"
    )
    if res.get("mechanism_terms"):
        print(f"  Mechanisms  : {', '.join(res['mechanism_terms'][:10])}")
    print("\nAnchors:")
    for anc in res.get("anchors", [])[:5]:
        label = anc.get("title") or anc.get("path") or ""
        cat = anc.get("primary_category") or anc.get("silo") or ""
        print(f"  - [{cat}] {label}")
    print("\nZero-overlap exterior bridges:")
    for br in res.get("bridges", [])[: args.max_results]:
        label = br.get("title") or br.get("path") or ""
        cat = br.get("primary_category") or br.get("silo") or ""
        url = br.get("arxiv_url") or ""
        print(f"  - score={br['bridge_score']:.4f} [{cat}] {label} {url}")
    return 0


def _cmd_bench(args: argparse.Namespace) -> int:
    res = run_benchmark(quick=args.quick)
    if args.json:
        _print_json(res)
        return 0
    mode = "quick" if res["quick"] else "full"
    print(f"PinDrop 6-Axis Adversarial Benchmark ({mode}, {res['elapsed_ms']:.1f} ms)")
    print(
        f"Scoreboard: {res['scoreboard']} axes won | "
        f"PinDrop mean={res['pindrop_mean_score']:.4f} vs Baseline mean={res['baseline_mean_score']:.4f}"
    )
    print("-" * 78)
    for ax in res["axes"]:
        status = "WIN " if ax["won"] else "MISS"
        print(f"[{status}] Axis {ax['axis']}: {ax['title']}")
        print(f"       PinDrop : {ax['pindrop_metric_label']}")
        print(f"       Baseline: {ax['baseline_metric_label']} ({ax['elapsed_ms']:.1f} ms)")
    print("-" * 78)
    print(f"Ed25519 receipt Merkle root: {res.get('merkle_root', '')}")
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    from .server import serve

    serve(host=args.host, port=args.port)
    return 0


def _cmd_install_hook(args: argparse.Namespace) -> int:
    hook_dir = Path.home() / ".local" / "share" / "pindrop"
    hook_path = Path(args.dest).expanduser() if args.dest else (hook_dir / "precompact_pindrop.sh")
    hook_path.parent.mkdir(parents=True, exist_ok=True)

    bundled = Path(__file__).resolve().parent.parent / "hooks" / "precompact_pindrop.sh"
    if bundled.is_file():
        shutil.copyfile(bundled, hook_path)
    else:
        hook_path.write_text(_HOOK_TEMPLATE, encoding="utf-8")
    current_mode = hook_path.stat().st_mode
    hook_path.chmod(current_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

    snippet = {
        "hooks": {
            "PreCompact": [
                {
                    "matcher": "",
                    "hooks": [
                        {
                            "type": "command",
                            "command": str(hook_path),
                        }
                    ],
                }
            ]
        }
    }

    settings_path = (
        Path(args.settings).expanduser() if args.settings else (Path.home() / ".claude" / "settings.json")
    )
    applied = False
    backup_path: str | None = None
    if args.apply:
        existing: dict[str, Any] = {}
        if settings_path.is_file():
            backup = settings_path.with_suffix(".json.bak")
            shutil.copyfile(settings_path, backup)
            backup_path = str(backup)
            existing = json.loads(settings_path.read_text(encoding="utf-8"))
            if not isinstance(existing, dict):
                existing = {}
        hooks = existing.setdefault("hooks", {})
        if not isinstance(hooks, dict):
            hooks = {}
            existing["hooks"] = hooks
        pre_list = hooks.setdefault("PreCompact", [])
        if not isinstance(pre_list, list):
            pre_list = []
            hooks["PreCompact"] = pre_list
        already = any(str(hook_path) in json.dumps(item) for item in pre_list)
        if not already:
            pre_list.append(snippet["hooks"]["PreCompact"][0])
        settings_path.parent.mkdir(parents=True, exist_ok=True)
        settings_path.write_text(json.dumps(existing, indent=2) + "\n", encoding="utf-8")
        applied = True

    out = {
        "hook_script": str(hook_path),
        "executable": os.access(hook_path, os.X_OK),
        "settings_path": str(settings_path),
        "applied": applied,
        "backup_path": backup_path,
        "settings_snippet": snippet,
    }
    if args.json:
        _print_json(out)
        return 0

    print(f"Installed PreCompact hook: {hook_path}")
    if applied:
        print(f"Updated settings: {settings_path}" + (f" (backup: {backup_path})" if backup_path else ""))
    else:
        print(f"Settings file untouched (pass --apply to merge into {settings_path}).")
        print("\nAdd this snippet to your Claude Code settings.json:")
        print(json.dumps(snippet, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pindrop",
        description="Unified needle-in-a-haystack state sealing, recovery, repo audit, and bridge CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_seal = sub.add_parser("seal", help="Seal text, transcript, or repo into an Ed25519 capsule (< 8 KB).")
    p_seal.add_argument("input", help="File path, directory, literal text, or '-' for stdin.")
    p_seal.add_argument("-o", "--output", help="Write capsule JSON to this path.")
    p_seal.add_argument("--source-type", default="auto", choices=("auto", "text", "transcript", "repo"))
    p_seal.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_seal.set_defaults(func=_cmd_seal)

    p_ver = sub.add_parser("verify", help="Verify capsule SHA-256, RFC 6962 Merkle root, and Ed25519.")
    p_ver.add_argument("capsule", help="Path to .pindrop.json capsule.")
    p_ver.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_ver.set_defaults(func=_cmd_verify)

    p_rec = sub.add_parser("recover", help="Verify capsule and recover dropped pins after compaction wipe.")
    p_rec.add_argument("damaged", help="Damaged text file, literal text, or '-' for stdin.")
    p_rec.add_argument("--capsule", required=True, help="Path to .pindrop.json capsule.")
    p_rec.add_argument("--wipe-frac", type=float, default=None, help="Explicit wipe fraction in [0, 1].")
    p_rec.add_argument("--start-frac", type=float, default=0.2, help="Wipe start fraction in [0, 1].")
    p_rec.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_rec.set_defaults(func=_cmd_recover)

    p_find = sub.add_parser("find", help="Search a haystack with sybil, poison, and conflict defenses.")
    p_find.add_argument("haystack", help="Path, literal text, or '-' for stdin.")
    p_find.add_argument("--query", default=None, help="Search query string.")
    p_find.add_argument("--top-k", type=int, default=10, help="Maximum ranked pins to return.")
    p_find.add_argument("--capsule", default=None, help="Optional capsule to verify before searching.")
    p_find.add_argument("--no-sybils", action="store_true", help="Disable OrthoCascade sybil filtering.")
    p_find.add_argument("--no-poison", action="store_true", help="Disable EchoGate poison quarantine.")
    p_find.add_argument("--no-conflicts", action="store_true", help="Disable PerelmanGate conflict lifting.")
    p_find.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_find.set_defaults(func=_cmd_find)

    p_scan = sub.add_parser("scan-repo", help="Audit a repository for threats and config contradictions.")
    p_scan.add_argument("repo_path", help="Repository directory path.")
    p_scan.add_argument("--fail-on-threat", action="store_true", help="Exit 1 if THREAT_DETECTED.")
    p_scan.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_scan.set_defaults(func=_cmd_scan_repo)

    p_br = sub.add_parser("bridge", help="Run zero-overlap exterior cross-silo discovery.")
    p_br.add_argument("query", help="Bottleneck or topic query.")
    p_br.add_argument("--corpus", default="auto", help="'auto', 'arxiv', or a local directory path.")
    p_br.add_argument("--max-results", type=int, default=10, help="Maximum results per section.")
    p_br.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_br.set_defaults(func=_cmd_bridge)

    p_bn = sub.add_parser("bench", help="Run the 6-axis adversarial Pin-Drop benchmark.")
    p_bn.add_argument("--quick", action="store_true", help="Fast run suitable for interactive checks.")
    p_bn.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_bn.set_defaults(func=_cmd_bench)

    p_srv = sub.add_parser("serve", help="Start the local interactive PinDrop Web Studio server.")
    p_srv.add_argument("--host", default="127.0.0.1", help="Bind host (default 127.0.0.1).")
    p_srv.add_argument("--port", type=int, default=8765, help="Bind port (default 8765).")
    p_srv.set_defaults(func=_cmd_serve)

    p_hk = sub.add_parser("install-hook", help="Install PreCompact hook and print settings.json snippet.")
    p_hk.add_argument("--apply", action="store_true", help="Merge hook into settings.json (with backup).")
    p_hk.add_argument("--settings", default=None, help="Override Claude Code settings.json path.")
    p_hk.add_argument("--dest", default=None, help="Override hook script destination path.")
    p_hk.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_hk.set_defaults(func=_cmd_install_hook)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (FileNotFoundError, ValueError, json.JSONDecodeError) as exc:
        print(f"pindrop error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
