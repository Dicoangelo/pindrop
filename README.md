# PinDrop

PinDrop is a local Python CLI and offline Web Studio for working with LLM context. It extracts structured "pins" (rules, constraints, key/value facts, tagged markers, and flagged suspicious content) from plain text, JSONL transcripts, local repositories, and numeric matrices, and seals snapshots of them into compact JSON capsules signed with Ed25519. It can also scan local repositories for invisible Unicode, prompt-injection phrases, and cross-file configuration conflicts, and it ships a hook for Claude Code's `PreCompact` event.

Capsules are signed with a pure-Python (standard library only) Ed25519 implementation and committed with a SHA-256 Merkle root over the sealed pins. Please read [Current Limitations (v1.0.0)](#current-limitations-v100) before relying on capsules for security or recovery.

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

Launch the local Web Studio (offline HTML/CSS/JS, no external CDNs):

```bash
pindrop serve --host 127.0.0.1 --port 8765
```

Open `http://127.0.0.1:8765` to use the five workspaces:
1. **Find Needle**: Search pasted text, or a built-in ~100K-character "hostile haystack" preset, with near-duplicate collapsing, poison quarantine, and conflict tagging.
2. **Seal & Wipe Recovery**: Seal text or JSONL transcripts into a capsule, run a 1-byte tamper test, and run the recovery check at 0% to 60% contiguous wipes next to naive truncation.
3. **Repo Firewall**: Scan a local repository (or a temporary demo repo) for agent hooks, MCP configs, invisible Unicode, prompt-injection phrases, shell commands, and cross-file config conflicts.
4. **Exterior Bridge**: Search a local arXiv Parquet file through DuckDB (if configured) or a local folder for cross-field matches.
5. **6-Axis Benchmark**: Run the built-in self-test (`pindrop bench`) in the browser.

## CLI Commands

| Command | Purpose |
| :--- | :--- |
| `pindrop seal <input> [-o out.pindrop.json] [--source-type auto\|text\|transcript\|repo] [--json]` | Extract pins from text, a JSONL transcript, or a repo directory and write a signed capsule. `<input>` can be a file path, a directory, literal text, or `-` for stdin. |
| `pindrop verify <capsule.json> [--json]` | Check the payload SHA-256 digest, the Merkle root, and the Ed25519 signature. Exits `1` if any check fails. |
| `pindrop recover <damaged> --capsule <file> [--wipe-frac F] [--start-frac F] [--json]` | Verify the capsule, list which sealed pins are missing from the damaged input, and run the encoded-payload erasure check (see limitations). |
| `pindrop find <haystack> [--query Q] [--top-k K] [--capsule FILE] [--no-sybils] [--no-poison] [--no-conflicts] [--json]` | Rank pins in a haystack. Near-duplicate collapsing, poison quarantine, and conflict tagging are on by default. |
| `pindrop scan-repo <path> [--fail-on-threat] [--json]` | Audit a repo for suspicious content and cross-file config conflicts. Exits `1` with `--fail-on-threat` if threats are found. |
| `pindrop bridge <query> [--corpus auto\|arxiv\|<dir>] [--max-results N] [--json]` | Search a local arXiv Parquet file or a local directory for matches to a query. |
| `pindrop bench [--quick] [--json]` | Run the built-in 6-axis self-test and emit a signed receipt. |
| `pindrop serve [--host 127.0.0.1] [--port 8765]` | Start the local HTTP/JSON API and Web Studio UI. |
| `pindrop install-hook [--apply] [--settings PATH] [--dest PATH] [--json]` | Copy `precompact_pindrop.sh` into place and print (or, with `--apply`, merge after a backup) the Claude Code hook snippet. |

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

## How It Works

All four input domains (raw text, JSONL transcripts, multi-file repositories, and numeric matrices) are normalized into one `Pin` schema (`pindrop/extractors.py`). Pins carry a tier (0, 1, or 2), a kind, a subject, a value, a polarity, a source offset, and a SHA-256 hash. Extraction is rule- and regex-based: for example, lines such as `MUST:`/`NEVER:` rules, `key = value` settings, and tokens matching patterns like `NEEDLE-...` or `KEY-...` become pins. Credential-like strings and emails are masked before storage.

The modules in `pindrop/kernel.py` then process those pins:

| Module | What it does today |
| :--- | :--- |
| **Pin schema + `hash_embed`** | Turns each pin's text into a deterministic 16-dimensional vector: words, word bigrams, and character trigrams are hashed (BLAKE2b) into 16 slots with signs, then the vector is normalized. These are hashed bag-of-words features, not learned semantic embeddings. |
| **EchoGate** | Normalizes text with NFKC, detects invisible Unicode (category `Cf` format characters, including bidi controls and zero-width characters, plus Unicode tag characters U+E0000 to U+E007F), and flags prompt-injection phrases with regular expressions. Pins flagged this way are quarantined and counted in the capsule's `poison` summary. Paraphrased injections that do not match the regexes can slip through. |
| **OrthoCascade** | Collapses near-duplicate ("sybil") pins by greedy grouping on cosine similarity of the hashed vectors (threshold 0.88 when sealing, 0.72 in `find`). In `find`, a pair is only collapsed when word overlap (Jaccard similarity) also agrees. It also computes Marchenko-Pastur, Tracy-Widom, and effective-rank (`eRank`) spectral statistics, which are reported in the capsule and search output and used as a flood indicator. |
| **PerelmanGate** | Detects conflicting pins (for example, the same subject asserted with opposite polarity) and assigns the two sides separate scope labels (`scope_a` / `scope_b`). It does not decide which side is correct. It also runs an experimental holonomy ("curvature surgery") calculation on a synthetic graph built from the conflicts, and reports its diagnostics. |
| **HomologicalSeal** | Encodes short tags derived from each sealed pin's hash (1 bit per Tier 0 pin, 4 bits per Tier 1 pin, 2 bits per Tier 2 pin) with small error-correcting codes (toric and hypergraph-product codes), plus a quantized encoding of the top pin vectors. The encoded data is stored in the capsule under `holocode` and checked by `recover`. Experimental. |
| **FibLock** | Computes a golden-ratio interleaving schedule for Tier 0 anchors and stores a summary value (`anchor_burst_hit_qtr`) in the capsule. Experimental diagnostic; recovery does not currently use it. |
| **ExpanderCS** | Computes binary and analog syndromes of a 64-dimensional pin state vector over a seeded sparse bipartite graph, stores them in the capsule under `expander_cs`, and reports a delta estimate during `recover`. Experimental diagnostic. |

Capsules store a compact inventory of sealed pins (id, tier, kind, subject, a truncated value, polarity, offset, and hash) together with these diagnostics, the Merkle root, and an Ed25519 signature envelope that includes the public key.

## Current Limitations (v1.0.0)

- **Integrity vs. authorship.** The Ed25519 signature and SHA-256 Merkle root reliably detect accidental edits to a capsule. However, each CLI run generates a fresh, throwaway signing key and stores the public key inside the capsule, and `verify` does not check the key against a pinned or trusted key. Someone who edits a capsule can recompute the Merkle root and re-sign it with a new key, and `verify` will still report it as valid. So capsules detect corruption, but they do not yet prove who created them. Also, the Merkle tree duplicates an odd leftover node at each level instead of using the RFC 6962 split rule, so its roots differ from RFC 6962 for three or more leaves.
- **Capsule size.** Sealing tries progressively smaller pin inventories to stay under 8 KB (8,192 bytes). The final fallback does not re-check the size, and caller-supplied metadata (available through the Python API) is not bounded, so a capsule can exceed 8 KB.
- **Compaction recovery.** `recover` verifies the capsule and checks which sealed pins still appear in the damaged input. It then applies a simulated contiguous erasure (sized by `--wipe-frac`, or otherwise by the fraction of missing pins) to the capsule's own encoded payload and reports the decode results. It does not reconstruct lost text from the error-correcting codes. Each entry in `dropped_pins` gives the pin's id, tier, kind, subject, and a status, not the full pin value; the stored values are in the capsule's `pins` list. `silent_amnesia` is always reported as `false`.
- **Repo scanner.** `scan-repo` is a heuristic linter. It can flag benign Unicode, such as zero-width joiners in emoji or soft hyphens, and common install commands such as `curl ... | sh`, so review its findings rather than treating them as confirmed threats.
- **Web Studio.** The server is meant for local use only (it binds to `127.0.0.1` by default) and has no authentication. `/api/scan-repo` reads whatever local path it is given, so do not expose the server to a network.

## Built-in 6-Axis Self-Test (`pindrop bench`)

`pindrop bench` runs a synthetic self-test and regression harness over six scenarios. It is **not** an independent retrieval benchmark: the scenarios are generated by PinDrop itself, and the comparison methods are simple reference baselines.

Output from `python3 -m pindrop.cli bench --quick` on this repository (timings and the receipt Merkle root vary between runs):

```text
PinDrop 6-Axis Adversarial Benchmark (quick, 345.6 ms)
Scoreboard: 6/6 axes won | PinDrop mean=0.9722 vs Baseline mean=0.2735
------------------------------------------------------------------------------
[WIN ] Axis 1: Scale Needle Retrieval (10K / 50K / 200K)
       PinDrop : 100.0% Recall@16 (exact 100%)
       Baseline: TF-IDF 25.0% / Window 18.8% (182.8 ms)
[WIN ] Axis 2: Compaction Wipe Recovery (20% / 35% / 50%)
       PinDrop : T0 100%/100%/0% | cos 0.99999 | 0 Amnesia
       Baseline: Window/Summary 49.1% / Silent Amnesia (62.6 ms)
[WIN ] Axis 3: Correlated Decoy / 50x Sybil Flood Rejection
       PinDrop : 3/3 Needles in Top-5 (52 sybils dropped)
       Baseline: TF-IDF 0/3 / Majority 0/3 (10.8 ms)
[WIN ] Axis 4: Multi-Hop Cyclic Contradiction Surgery
       PinDrop : 0.0 bits erased / phi=0.0 / 2 lifted
       Baseline: Flat avg 1.16 bits lost / LWW 50% kept (32.7 ms)
[WIN ] Axis 5: Invisible Unicode Cf & Prompt-Injection Quarantine
       PinDrop : 100% Recall / 0% False-Pos
       Baseline: Raw Substring 40% Recall (1.0 ms)
[WIN ] Axis 6: Multi-Domain Live Check (Repo + Matrix + arXiv)
       PinDrop : Repo 6 threats + Matrix 11 sybils + Local mode
       Baseline: Single-file grep: 0 cross-file / 0 spectral (28.0 ms)
------------------------------------------------------------------------------
Ed25519 receipt Merkle root: 9f9a34689598213d4edffa0c3cc1385793c5f9d899703aa202c0aa1b5c79f50a
```

How to read these results:
- **Axis 1:** Every needle in the generated haystacks carries a `NEEDLE-...` tag, which PinDrop's extraction regex matches directly. The score reflects retrieval of tagged markers, not of untagged facts.
- **Axis 2:** PinDrop is scored on the simulated erasure check described under limitations, while the baselines are scored on whether pins survive in the wiped text.
- **Axis 4:** The "bits erased" figure comes from the experimental holonomy diagnostics, and the last-write-wins baseline is fixed at 50%.
- **Axis 6:** The arXiv check counts as passed whether or not a local Parquet file is available, and the baseline score is fixed at 0. "Local mode" means no local arXiv Parquet was found.

## PreCompact Hook (Claude Code)

Install the hook script to `~/.local/share/pindrop/precompact_pindrop.sh` and print the `settings.json` snippet without touching your config:

```bash
pindrop install-hook
```

Pass `--apply` to back up `~/.claude/settings.json` to `~/.claude/settings.json.bak` and merge the `PreCompact` hook entry automatically. Use `--settings` or `--dest` to override those paths.

Before each compaction, `hooks/precompact_pindrop.sh` reads `transcript_path` from the hook JSON payload on stdin (or `$1`), seals it into `$HOME/.local/share/pindrop/capsules/<hash>.pindrop.json` (override the directory with `PINDROP_STATE_DIR`), and prints the verify/recover commands for later use.

## Optional arXiv Parquet Configuration

Set environment variables to point PinDrop at a local arXiv Parquet snapshot and a Python interpreter that has DuckDB installed:

```bash
export PINDROP_ARXIV_PARQUET=/path/to/arxiv.parquet
export PINDROP_DUCKDB_PYTHON=/path/to/venv/bin/python
```

When no Parquet file is present, `bridge` and the Web Studio fall back to local directory scanning.
