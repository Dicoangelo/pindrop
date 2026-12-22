"""Live exterior cross-silo discovery and missing-needle bridge engine.

Supports:
1. Optional local 3.26M-paper arXiv Parquet via DuckDB (direct import or env-configured venv Python).
2. Offline local directory bridge discovery across .md, .py, .txt, .json, .toml, .yaml files.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
from collections import Counter
from pathlib import Path
from typing import Any

_TOKEN_RE = re.compile(r"[a-z][a-z0-9-]{2,24}")
_SAFE_SQL_TOK_RE = re.compile(r"[^a-z0-9-]")

_STOPWORDS = frozenset(
    {
        "the", "and", "for", "with", "that", "this", "from", "into", "over", "under",
        "are", "was", "were", "have", "has", "had", "not", "but", "all", "any", "can",
        "may", "our", "its", "their", "such", "also", "been", "being", "more", "most",
        "than", "then", "when", "where", "which", "while", "both", "each", "between",
        "through", "using", "used", "use", "based", "show", "shows", "shown", "study",
        "paper", "work", "propose", "proposed", "present", "presented", "results", "result",
        "method", "methods", "approach", "model", "models", "system", "systems", "data",
        "time", "new", "two", "three", "first", "second", "large", "small", "high", "low",
        "analysis", "problem", "theory", "properties", "property", "case", "cases", "one",
        "well", "however", "within", "without", "across", "during", "different", "given",
        "provide", "provides", "including", "obtained", "number", "function", "functions",
        "found", "find", "here", "there", "these", "those", "very", "only", "much", "many",
        "can", "could", "would", "should", "will", "via", "about", "after", "before",
        "effect", "effects", "order", "state", "states", "form", "general", "simple",
        "known", "non", "via", "due", "such", "rate", "rates", "value", "values", "type",
        "arxiv", "http", "https", "pdf", "figure", "section", "table", "abstract",
        "self", "none", "true", "false", "return", "def", "class", "import", "dict", "list",
        "process", "processes", "observed", "observe", "region", "regions", "simulations",
        "simulation", "numerical", "experimental", "experiments", "experiment", "measured",
        "measurement", "measurements", "parameter", "parameters", "evolution", "condition",
        "conditions", "behavior", "behaviour", "distribution", "associated", "indicate",
        "indicates", "demonstrate", "demonstrates", "suggest", "suggests", "consistent",
        "respectively", "compared", "compare", "different", "important", "significant",
        "single", "double", "multiple", "typical", "average", "total", "local", "global",
        "consider", "considered", "derived", "structure", "structures", "dependent",
        "dependence", "possible", "potential", "increase", "decrease", "higher", "lower",
        "using", "allows", "reveal", "reveals", "report", "reported", "studies", "studied",
        "framework", "technique", "techniques", "algorithm", "algorithms", "performance",
        "applications", "application", "equation", "equations", "solution", "solutions",
    }
)

_LOCAL_EXTS = frozenset({".md", ".py", ".txt", ".json", ".toml", ".yaml", ".yml"})
_SKIP_DIRS = frozenset({".git", "__pycache__", ".venv", "venv", "node_modules", "dist", "build"})

_DUCKDB_WORKER_SCRIPT = r"""
import json, re, sys
from collections import Counter
import duckdb

payload = json.loads(sys.stdin.read())
parquet_path = payload["parquet_path"]
query_terms = payload["query_terms"]
max_results = int(payload["max_results"])
stopwords = set(payload["stopwords"])
tok_re = re.compile(r"[a-z][a-z0-9-]{2,24}")

con = duckdb.connect()
con.execute("SET enable_progress_bar = false")
con.execute("SET enable_progress_bar_print = false")
pq_esc = parquet_path.replace("'", "''")
con.execute(
    "CREATE OR REPLACE VIEW papers AS "
    "SELECT paper_id, title, authors, abstract, categories, primary_category, "
    "first_version_date, "
    "COALESCE(arxiv_abs_url, 'https://arxiv.org/abs/' || paper_id) AS arxiv_url "
    f"FROM read_parquet('{pq_esc}')"
)

score_expr = " + ".join(
    f"(CASE WHEN strpos(txt, '{t}') > 0 THEN 1 ELSE 0 END)"
    for t in query_terms
)
title_expr = " + ".join(
    f"(CASE WHEN strpos(tlow, '{t}') > 0 THEN 2 ELSE 0 END)"
    for t in query_terms
)
min_hits = max(1, min(len(query_terms), 2 if len(query_terms) >= 2 else 1))
anchor_sql = f'''
WITH prep AS (
    SELECT paper_id, title, authors, abstract, categories, primary_category,
           first_version_date, arxiv_url,
           lower(coalesce(title,'')) AS tlow,
           lower(coalesce(title,'') || ' ' || coalesce(abstract,'')) AS txt
    FROM papers
)
SELECT paper_id, title, authors, abstract, categories, primary_category,
       CAST(first_version_date AS VARCHAR) AS first_version_date, arxiv_url,
       ({score_expr}) AS hit_count,
       ({title_expr}) AS title_hits
FROM prep
WHERE ({score_expr}) >= {min_hits}
ORDER BY (CASE WHEN ({score_expr}) = {len(query_terms)} THEN 1 ELSE 0 END) DESC,
         title_hits DESC, hit_count DESC, first_version_date DESC
LIMIT {max(max_results, 12)}
'''
anchor_rows = con.execute(anchor_sql).fetchall()
cols = [
    "paper_id", "title", "authors", "abstract", "categories",
    "primary_category", "first_version_date", "arxiv_url", "hit_count", "title_hits",
]
anchors = [dict(zip(cols, r)) for r in anchor_rows]

anchor_ids = {a["paper_id"] for a in anchors}
anchor_fams = set()
anchor_authors = set()
mech_df = Counter()
qset = set(query_terms)

for a in anchors:
    pcat = (a.get("primary_category") or "").strip()
    if pcat:
        anchor_fams.add(pcat.split(".")[0])
    for name in (a.get("authors") or "").split(","):
        nm = name.strip().lower()
        if len(nm) >= 4:
            anchor_authors.add(nm)
    text = f"{a.get('title') or ''} {a.get('abstract') or ''}".lower()
    seen_doc = set()
    for t in tok_re.findall(text):
        t_clean = t.strip("-")
        if len(t_clean) < 5 or t_clean in stopwords or t_clean in qset:
            continue
        if any(qt in t_clean or t_clean in qt for qt in qset if len(qt) >= 4):
            continue
        if t_clean not in seen_doc:
            seen_doc.add(t_clean)
            mech_df[t_clean] += 1

mech_terms = [t for t, _ in mech_df.most_common(14) if re.fullmatch(r"[a-z0-9-]+", t)]
if len(mech_terms) < 2 or not anchors:
    total_row = con.execute("SELECT count(*) FROM papers").fetchone()
    keep = ("paper_id", "title", "primary_category", "first_version_date", "arxiv_url", "hit_count")
    print(json.dumps({
        "corpus_size": int(total_row[0]) if total_row else 0,
        "anchors": [{k: a[k] for k in keep} for a in anchors[:max_results]],
        "mechanism_terms": mech_terms,
        "bridges": [],
        "missing_needles": [],
    }))
    raise SystemExit(0)

fam_exclude = ""
if anchor_fams:
    fam_list = ", ".join("'" + f.replace("'", "''") + "'" for f in sorted(anchor_fams))
    fam_exclude = f"split_part(coalesce(primary_category,''), '.', 1) NOT IN ({fam_list})"
else:
    fam_exclude = "1=1"

q_title_zero = " AND ".join(f"strpos(tlow, '{t}') = 0" for t in query_terms)
mech_sum = " + ".join(
    f"(CASE WHEN strpos(txt, '{m}') > 0 THEN 1 ELSE 0 END)"
    for m in mech_terms
)
min_mech = min(3, max(2, len(mech_terms) // 4))
bridge_sql = f'''
WITH prep AS (
    SELECT paper_id, title, authors, abstract, categories, primary_category,
           first_version_date, arxiv_url,
           lower(coalesce(title,'')) AS tlow,
           lower(coalesce(title,'') || ' ' || coalesce(abstract,'')) AS txt
    FROM papers
    WHERE {fam_exclude}
)
SELECT paper_id, title, authors, abstract, categories, primary_category,
       CAST(first_version_date AS VARCHAR) AS first_version_date, arxiv_url,
       ({mech_sum}) AS mech_hits
FROM prep
WHERE ({q_title_zero})
  AND ({mech_sum}) >= {min_mech}
ORDER BY mech_hits DESC, first_version_date DESC
LIMIT {max(max_results * 5, 60)}
'''
bridge_rows = con.execute(bridge_sql).fetchall()
bcols = [
    "paper_id", "title", "authors", "abstract", "categories",
    "primary_category", "first_version_date", "arxiv_url", "mech_hits",
]

bridges = []
for r in bridge_rows:
    b = dict(zip(bcols, r))
    if b["paper_id"] in anchor_ids:
        continue
    b_authors = {
        nm.strip().lower() for nm in (b.get("authors") or "").split(",") if len(nm.strip()) >= 4
    }
    author_ov = len(anchor_authors & b_authors)
    if author_ov > 0:
        continue
    b_cats = {c.strip() for c in (b.get("categories") or "").split() if c.strip()}
    a_cats = {(a.get("primary_category") or "").strip() for a in anchors if a.get("primary_category")}
    cat_ov = len(b_cats & a_cats)
    if cat_ov > 0:
        continue
    b_text = f"{b.get('title') or ''} {b.get('abstract') or ''}".lower()
    b_toks = {t for t in tok_re.findall(b_text) if t not in stopwords}
    q_jac = len(qset & b_toks) / max(1, len(qset | b_toks))
    shared_m = [m for m in mech_terms if m in b_text]
    silo_sep = 1.0 if (author_ov == 0 and cat_ov == 0) else 0.5
    frac = len(shared_m) / max(1, len(mech_terms))
    bridge_score = round(frac * silo_sep * (1.0 - min(0.95, q_jac * 4.0)), 6)
    bridges.append({
        "paper_id": b["paper_id"],
        "title": b["title"],
        "primary_category": b["primary_category"],
        "first_version_date": b["first_version_date"],
        "arxiv_url": b["arxiv_url"],
        "author_overlap": author_ov,
        "category_overlap": cat_ov,
        "jaccard": round(q_jac, 6),
        "silo_separation": silo_sep,
        "shared_mechanisms": shared_m[:8],
        "bridge_score": bridge_score,
    })
    if len(bridges) >= max_results:
        break

bridges.sort(key=lambda x: (-x["bridge_score"], x["jaccard"]))
missing_needles = []
if anchors and bridges:
    top_anchor = anchors[0]
    for br in bridges[: min(5, len(bridges))]:
        missing_needles.append({
            "anchor_paper_id": top_anchor["paper_id"],
            "anchor_category": top_anchor["primary_category"],
            "bridge_paper_id": br["paper_id"],
            "bridge_title": br["title"],
            "bridge_category": br["primary_category"],
            "shared_mechanisms": br["shared_mechanisms"],
            "lift_score": br["bridge_score"],
            "author_overlap": 0,
            "silo_separation": br["silo_separation"],
        })

total_row = con.execute("SELECT count(*) FROM papers").fetchone()
keep = ("paper_id", "title", "primary_category", "first_version_date", "arxiv_url", "hit_count")
print(json.dumps({
    "corpus_size": int(total_row[0]) if total_row else 0,
    "anchors": [{k: a[k] for k in keep} for a in anchors[:max_results]],
    "mechanism_terms": mech_terms,
    "bridges": bridges,
    "missing_needles": missing_needles,
}))
"""


def _extract_query_terms(query: str) -> list[str]:
    terms: list[str] = []
    seen: set[str] = set()
    for raw in _TOKEN_RE.findall(query.lower()):
        cleaned = _SAFE_SQL_TOK_RE.sub("", raw).strip("-")
        if len(cleaned) < 3 or cleaned in _STOPWORDS or cleaned in seen:
            continue
        seen.add(cleaned)
        terms.append(cleaned)
        if len(terms) >= 8:
            break
    return terms


def _default_parquet_candidates() -> list[Path]:
    cands: list[Path] = []
    env_p = os.environ.get("PINDROP_ARXIV_PARQUET")
    if env_p:
        cands.append(Path(env_p).expanduser())
    cands.append(
        Path.home()
        / "Documents"
        / "New project"
        / "arxiv-research"
        / "data"
        / "arxiv-complete-latest-2026-11-19.parquet"
    )
    return cands


def _default_duckdb_python_candidates() -> list[Path]:
    cands: list[Path] = []
    env_py = os.environ.get("PINDROP_DUCKDB_PYTHON")
    if env_py:
        cands.append(Path(env_py).expanduser())
    cands.append(Path.home() / "Documents" / "New project" / "arxiv-research" / ".venv" / "bin" / "python")
    return cands


class ExteriorBridgeEngine:
    """Cross-silo exterior discovery engine over local arXiv Parquet or offline directories."""

    def __init__(
        self,
        parquet_path: str | Path | None = None,
        duckdb_python: str | Path | None = None,
    ) -> None:
        self._explicit_parquet = Path(parquet_path).expanduser() if parquet_path else None
        self._explicit_duckdb_py = Path(duckdb_python).expanduser() if duckdb_python else None
        self._has_inline_duckdb = self._probe_inline_duckdb()

    @staticmethod
    def _probe_inline_duckdb() -> bool:
        try:
            import duckdb  # noqa: F401

            return True
        except ImportError:
            return False

    def resolve_parquet(self) -> Path | None:
        if self._explicit_parquet is not None:
            return self._explicit_parquet if self._explicit_parquet.is_file() else None
        for cand in _default_parquet_candidates():
            if cand.is_file():
                return cand
        return None

    def resolve_duckdb_python(self) -> Path | None:
        if self._explicit_duckdb_py is not None:
            return self._explicit_duckdb_py if self._explicit_duckdb_py.is_file() else None
        for cand in _default_duckdb_python_candidates():
            if cand.is_file():
                return cand
        return None

    def is_arxiv_available(self) -> bool:
        return (self.resolve_parquet() is not None) and (
            self._has_inline_duckdb or (self.resolve_duckdb_python() is not None)
        )

    def bridge_arxiv(
        self,
        query: str,
        *,
        max_results: int = 12,
        timeout_s: int = 60,
        fallback_dir: str | Path | None = None,
    ) -> dict[str, Any]:
        """Query local 3.26M arXiv Parquet for anchor papers and zero-overlap exterior bridges."""
        t0 = time.monotonic()
        query_terms = _extract_query_terms(query)
        if not query_terms:
            return {
                "status": "error",
                "mode": "arxiv",
                "query": query,
                "reason": "no_searchable_query_terms",
                "anchors": [],
                "bridges": [],
                "missing_needles": [],
                "elapsed_s": 0.0,
            }
        parquet = self.resolve_parquet()
        if parquet is None:
            if fallback_dir is not None:
                return self.bridge_directory(query, fallback_dir, max_results=max_results)
            return {
                "status": "unavailable",
                "mode": "arxiv",
                "query": query,
                "reason": "arxiv_parquet_not_found",
                "anchors": [],
                "bridges": [],
                "missing_needles": [],
                "elapsed_s": round(time.monotonic() - t0, 4),
            }

        req = {
            "parquet_path": str(parquet),
            "query_terms": query_terms,
            "max_results": max(1, min(int(max_results), 50)),
            "stopwords": sorted(_STOPWORDS),
        }

        try:
            if self._has_inline_duckdb:
                import sys

                py_bin = sys.executable
            else:
                py_path = self.resolve_duckdb_python()
                if py_path is None:
                    if fallback_dir is not None:
                        return self.bridge_directory(query, fallback_dir, max_results=max_results)
                    return {
                        "status": "unavailable",
                        "mode": "arxiv",
                        "query": query,
                        "reason": "duckdb_interpreter_not_found",
                        "anchors": [],
                        "bridges": [],
                        "missing_needles": [],
                        "elapsed_s": round(time.monotonic() - t0, 4),
                    }
                py_bin = str(py_path)

            proc = subprocess.run(
                [py_bin, "-c", _DUCKDB_WORKER_SCRIPT],
                input=json.dumps(req),
                text=True,
                capture_output=True,
                timeout=timeout_s,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            return {
                "status": "error",
                "mode": "arxiv",
                "query": query,
                "reason": f"duckdb_exec_failed:{type(exc).__name__}",
                "anchors": [],
                "bridges": [],
                "missing_needles": [],
                "elapsed_s": round(time.monotonic() - t0, 4),
            }

        if proc.returncode != 0:
            err = (proc.stderr or "").strip().splitlines()[-1:] or ["unknown"]
            return {
                "status": "error",
                "mode": "arxiv",
                "query": query,
                "reason": f"duckdb_rc_{proc.returncode}:{err[0][:160]}",
                "anchors": [],
                "bridges": [],
                "missing_needles": [],
                "elapsed_s": round(time.monotonic() - t0, 4),
            }

        try:
            raw_out = proc.stdout.strip()
            json_line = raw_out.splitlines()[-1] if raw_out else ""
            data = json.loads(json_line)
        except json.JSONDecodeError:
            return {
                "status": "error",
                "mode": "arxiv",
                "query": query,
                "reason": "invalid_duckdb_worker_json",
                "anchors": [],
                "bridges": [],
                "missing_needles": [],
                "elapsed_s": round(time.monotonic() - t0, 4),
            }

        return {
            "status": "ok",
            "mode": "arxiv",
            "query": query,
            "query_terms": query_terms,
            "corpus_size": int(data.get("corpus_size", 0)),
            "anchors": data.get("anchors", []),
            "mechanism_terms": data.get("mechanism_terms", []),
            "bridges": data.get("bridges", []),
            "missing_needles": data.get("missing_needles", []),
            "elapsed_s": round(time.monotonic() - t0, 4),
        }

    def bridge_directory(
        self,
        query: str,
        directory_path: str | Path,
        *,
        max_results: int = 12,
        max_files: int = 500,
    ) -> dict[str, Any]:
        """Offline exterior bridge discovery over any local folder of text/code documents."""
        t0 = time.monotonic()
        root = Path(directory_path).expanduser().resolve()
        if not root.is_dir():
            return {
                "status": "error",
                "mode": "directory",
                "query": query,
                "reason": f"directory_not_found:{root.name}",
                "anchors": [],
                "bridges": [],
                "missing_needles": [],
                "elapsed_s": round(time.monotonic() - t0, 4),
            }

        query_terms = _extract_query_terms(query)
        qset = set(query_terms)
        docs: list[dict[str, Any]] = []
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = sorted(d for d in dirnames if d not in _SKIP_DIRS)
            for fname in sorted(filenames):
                if len(docs) >= max_files:
                    break
                fpath = Path(dirpath) / fname
                if fpath.suffix.lower() not in _LOCAL_EXTS:
                    continue
                try:
                    if fpath.stat().st_size > 1_000_000:
                        continue
                    text = fpath.read_text(encoding="utf-8", errors="ignore")
                except OSError:
                    continue
                rel = str(fpath.relative_to(root)).replace("\\", "/")
                low = text.lower()
                toks = {t for t in _TOKEN_RE.findall(low) if t not in _STOPWORDS}
                q_hits = sum(1 for t in qset if t in low)
                silo = rel.split("/", 1)[0] if "/" in rel else fpath.suffix.lower()
                docs.append({"rel": rel, "silo": silo, "toks": toks, "q_hits": q_hits, "low": low})

        anchors = sorted([d for d in docs if d["q_hits"] > 0], key=lambda x: (-x["q_hits"], x["rel"]))
        anchor_silos = {a["silo"] for a in anchors[:5]}
        mech_df: Counter[str] = Counter()
        for a in anchors[:8]:
            for t in a["toks"]:
                if len(t) >= 5 and t not in qset:
                    mech_df[t] += 1
        mech_terms = [t for t, _ in mech_df.most_common(14)]

        bridges: list[dict[str, Any]] = []
        anchor_rels = {a["rel"] for a in anchors[:8]}
        for d in docs:
            if d["rel"] in anchor_rels:
                continue
            shared_m = [m for m in mech_terms if m in d["toks"]]
            if len(shared_m) < 2:
                continue
            q_jac = len(qset & d["toks"]) / max(1, len(qset | d["toks"]))
            silo_sep = 1.0 if d["silo"] not in anchor_silos else 0.5
            frac = len(shared_m) / max(1, len(mech_terms))
            score = round(frac * silo_sep * (1.0 - min(0.95, q_jac * 3.0)), 6)
            bridges.append(
                {
                    "path": d["rel"],
                    "silo": d["silo"],
                    "jaccard": round(q_jac, 6),
                    "silo_separation": silo_sep,
                    "shared_mechanisms": shared_m[:8],
                    "bridge_score": score,
                }
            )
        bridges.sort(key=lambda x: (-x["bridge_score"], x["jaccard"], x["path"]))
        bridges = bridges[: max(1, max_results)]
        missing_needles = [
            {
                "anchor": anchors[0]["rel"],
                "bridge": br["path"],
                "shared_mechanisms": br["shared_mechanisms"],
                "lift_score": br["bridge_score"],
                "silo_separation": br["silo_separation"],
            }
            for br in bridges[:5]
        ] if anchors else []

        a_rows = [
            {"path": a["rel"], "silo": a["silo"], "hit_count": a["q_hits"]}
            for a in anchors[:max_results]
        ]
        return {
            "status": "ok",
            "mode": "directory",
            "query": query,
            "query_terms": query_terms,
            "corpus_size": len(docs),
            "anchors": a_rows,
            "mechanism_terms": mech_terms,
            "bridges": bridges,
            "missing_needles": missing_needles,
            "elapsed_s": round(time.monotonic() - t0, 4),
        }
