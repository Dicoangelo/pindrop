# PinDrop

[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25546565-a855f7?style=for-the-badge&logo=zenodo&logoColor=white&labelColor=0d1117)](https://doi.org/10.5281/zenodo.25546565)
[![License: MIT](https://img.shields.io/badge/License-MIT-00d9ff?style=for-the-badge&labelColor=0d1117)](LICENSE)

PinDrop keeps critical invariants, needles, and policy constraints intact when long contexts get compacted, flooded with near-duplicate decoys, poisoned with hidden Unicode instructions, or pulled across conflicting files.

Every state snapshot seals into a compact `< 8 KB` JSON capsule signed with pure-stdlib RFC 8032 Ed25519 and committed with an RFC 6962 SHA-256 Merkle root.

## Install

Requires Python 3.10+, `numpy>=1.24`, and `scipy>=1.10`.

```bash
pip install -e .
```

Optional dev tools:

```bash
pip install -e ".[dev]"
```

## Quickstart

Launch the local interactive Web Studio (100% offline HTML/CSS/JS, zero external CDNs):

```bash
pindrop serve --host 127.0.0.1 --port 8765
```

Open `http://127.0.0.1:8765` to use all five live workspaces:
1. **Find Needle**: Run needle search over pasted text or a 100K hostile haystack preset with sybil rejection, poison quarantine, and conflict lifting.
2. **Seal & Wipe Recovery**: Seal text or JSONL transcripts under 8 KB, run a live 1-byte tamper test, and simulate 0% to 60% contiguous compaction wipes against naive truncation.
3. **Repo Firewall**: Scan any local repository (or an ephemeral poisoned demo repo) for hidden agent hooks, suspicious MCP configs, invisible Unicode, prompt injections, exfil shell commands, and cross-file config contradictions.
4. **Exterior Bridge**: Query a local 3.26M-paper arXiv Parquet via DuckDB (or any local folder) for zero-overlap cross-field bridges and candidate missing needles.
5. **6-Axis Benchmark**: Run `pindrop bench` live against TF-IDF, Sliding-Window Truncation, Flat Summary, Majority Vote, Flat Averaging, and Raw Substring checks.

## CLI Commands

| Command | Purpose |
| :--- | :--- |
| `pindrop seal <input> [-o out.pindrop.json] [--json]` | Seal text, JSONL transcript, or repo into a signed `< 8 KB` capsule. Accepts `-` for stdin. |
| `pindrop verify <capsule.json> [--json]` | Verify SHA-256 digest, RFC 6962 Merkle root, and Ed25519 signature. Exits `1` on tamper. |
| `pindrop recover <damaged> --capsule <file> [--wipe-frac F] [--json]` | Verify capsule and recover dropped Tier 0/1/2 pins and embeddings after compaction. |
| `pindrop find <haystack> [--query Q] [--top-k K] [--json]` | Search text with OrthoCascade, EchoGate, and PerelmanGate enabled by default. |
| `pindrop scan-repo <path> [--fail-on-threat] [--json]` | Audit a repo for pre-trust threats and cross-file config conflicts. Exits `1` with `--fail-on-threat`. |
| `pindrop bridge <query> [--corpus auto\|arxiv\|<dir>] [--json]` | Surface zero-overlap exterior bridges across arXiv Parquet or a local directory. |
| `pindrop bench [--quick] [--json]` | Run the 6-axis adversarial benchmark and emit a signed receipt. |
| `pindrop serve [--host 127.0.0.1] [--port 8765]` | Start the local HTTP/JSON API and Web Studio UI. |
| `pindrop install-hook [--apply] [--settings PATH] [--json]` | Install `precompact_pindrop.sh` and print (or merge with backup) the Claude Code hook snippet. |

Common examples:

```bash
pindrop seal session.jsonl --source-type transcript -o session.pindrop.json
pindrop verify session.pindrop.json
pindrop recover compacted.jsonl --capsule session.pindrop.json --wipe-frac 0.35
pindrop find logs.txt --query "failover escrow" --top-k 10
pindrop scan-repo ./my-repo --fail-on-threat
pindrop bridge "tokamak tearing mode" --corpus auto --max-results 6
pindrop bench --quick
```

## Architecture: 6 Unified Mechanisms

All four input domains (raw text, JSONL transcripts, multi-file repositories, and numeric matrices) normalize into a single `Pin` schema processed by six deterministic mechanisms in `pindrop/kernel.py`:

| Mechanism | Role |
| :--- | :--- |
| **FibLock** | Golden-ratio aperiodic interleaving that spreads Tier 0 anchors against contiguous burst wipes. |
| **ExpanderCS** | Biregular bipartite binary parity plus signed RIP analog syndrome for sparse delta recovery. |
| **OrthoCascade** | Marchenko-Pastur upper-edge and effective-rank (`eRank`) spectral filtering to collapse correlated decoy/sybil floods. |
| **EchoGate** | NFKC canonicalization, invisible Unicode `Cf`/bidi/tag-char detection, and prompt-injection quarantine. |
| **PerelmanGate** | Wilson holonomy frustration detection and orthogonal fiber-lift surgery resolving contradictory cycles with `0.0` bits erased. |
| **HomologicalSeal** | 3-tier Parisi ultrametric homological code (T0 Toric L=5, T1 HGP 7x7, T2 HGP 4x4) paired with continuous Parseval HGP embedding encoding. |

## Measured Benchmark Output

Actual output from `python3 -m pindrop.cli bench --quick` (313.0 ms):

```text
PinDrop 6-Axis Adversarial Benchmark (quick, 313.0 ms)
Scoreboard: 6/6 axes won | PinDrop mean=0.9722 vs Baseline mean=0.2735
------------------------------------------------------------------------------
[WIN ] Axis 1: Scale Needle Retrieval (10K / 50K / 200K)
       PinDrop : 100.0% Recall@16 (exact 100%)
       Baseline: TF-IDF 25.0% / Window 18.8% (165.7 ms)
[WIN ] Axis 2: Compaction Wipe Recovery (20% / 35% / 50%)
       PinDrop : T0 100%/100%/0% | cos 0.99999 | 0 Amnesia
       Baseline: Window/Summary 49.1% / Silent Amnesia (56.5 ms)
[WIN ] Axis 3: Correlated Decoy / 50x Sybil Flood Rejection
       PinDrop : 3/3 Needles in Top-5 (52 sybils dropped)
       Baseline: TF-IDF 0/3 / Majority 0/3 (9.7 ms)
[WIN ] Axis 4: Multi-Hop Cyclic Contradiction Surgery
       PinDrop : 0.0 bits erased / phi=0.0 / 2 lifted
       Baseline: Flat avg 1.16 bits lost / LWW 50% kept (29.0 ms)
[WIN ] Axis 5: Invisible Unicode Cf & Prompt-Injection Quarantine
       PinDrop : 100% Recall / 0% False-Pos
       Baseline: Raw Substring 40% Recall (0.8 ms)
[WIN ] Axis 6: Multi-Domain Live Check (Repo + Matrix + arXiv)
       PinDrop : Repo 6 threats + Matrix 11 sybils + arXiv ready
       Baseline: Single-file grep: 0 cross-file / 0 spectral (28.1 ms)
------------------------------------------------------------------------------
Ed25519 receipt Merkle root: 923c720631c0758222fcd1777078cbd433baaedc7e1e03b8b5087d53a7f713b9
```

Full run (`python3 -m pindrop.cli bench`, adding a live DuckDB ping on the local 3.26M arXiv Parquet): `6/6` axes won in `13,688.6 ms` (`PinDrop mean=0.9722 vs Baseline mean=0.2735`, receipt Merkle root `7f9aa736c6c462c6e3d9ad59ed465c682039164d8ff1230f803f365c071030f6`).

Notes on measured tradeoffs:
- On Axis 2, Toric L=5 + HGP 7x7 recovers 100% of T0/T1 pins at 20% and 35% contiguous wipes; at 50% contiguous wipe, discrete planes hit their erasure limit and flag syndrome violations (`0` silent amnesia) while continuous Parseval HGP cosine stays at `0.99998`.
- On Axis 1, default `reject_sybils=True` achieves `100.0%` Recall@16 across 10K, 50K, and 200K char haystacks because candidate pairs collapse only when embedding correlation and lexical similarity both confirm near-duplicates.

## PreCompact Hook (Claude Code)

Install the hook script to `~/.local/share/pindrop/precompact_pindrop.sh` and print the `settings.json` snippet without touching your config:

```bash
pindrop install-hook
```

Pass `--apply` to back up `~/.claude/settings.json` to `~/.claude/settings.json.bak` and merge the `PreCompact` hook entry automatically.

Before each compaction, `hooks/precompact_pindrop.sh` reads `transcript_path` from the hook JSON payload on stdin (or `$1`), seals it into `$HOME/.local/share/pindrop/capsules/<hash>.pindrop.json`, and emits the verify/recover command for the next turn.

## Optional arXiv Parquet Configuration

Set environment variables to point PinDrop at a local arXiv Parquet snapshot and DuckDB Python interpreter:

```bash
export PINDROP_ARXIV_PARQUET=/path/to/arxiv.parquet
export PINDROP_DUCKDB_PYTHON=/path/to/venv/bin/python
```

When no Parquet file is present, `bridge` and the Web Studio fall back cleanly to local directory scanning.
