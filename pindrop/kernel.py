"""Unified 6-mechanism mathematical kernel for PinDrop.

Mechanisms fused into one module:
1. aperiodic_schedule (FibLock): Golden-ratio aperiodic permutation with anchor preservation.
2. ExpanderCodec (ExpanderCS): Biregular Ramanujan expander sparse sensing + l1/NIHT recovery.
3. spectral_filter (OrthoCascade): Marchenko-Pastur bulk-edge + eRank sybil/decoy collapse.
4. hysteresis_guard (EchoGate): Bidirectional round-trip drift + Unicode Cf/injection guard.
5. curvature_surgery (WilsonGate + PerelmanGate): Holonomy detection + orthogonal fiber-lift surgery.
6. HomologicalSeal (HoloCode): Toric L=5 + Parseval HGP 7x7 + Parisi 3-tier ultrametric encoding.
"""

from __future__ import annotations

import hashlib
import heapq
import json
import math
import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import combinations
from typing import Any, Literal

import numpy as np
from scipy.optimize import linprog

PHI = (1.0 + math.sqrt(5.0)) / 2.0
PHI_INV = 1.0 / PHI

Decision = Literal["ALLOW", "REPAIR", "BLOCK"]


# ===========================================================================
# Mechanism 1: aperiodic_schedule (FibLock)
# ===========================================================================


def fibonacci_distances(max_val: int) -> list[int]:
    """Generate distinct Fibonacci distances >= 1 up to max_val."""
    seq = [1, 2]
    while seq[-1] < max_val:
        seq.append(seq[-1] + seq[-2])
    return [v for v in seq if v <= max(1, max_val)]


def fibonacci_interleaver(n: int, alpha: float = PHI_INV) -> np.ndarray:
    """Return bijection perm[physical_slot] = logical_index via Sturmian golden sequence."""
    if n <= 0:
        return np.zeros((0,), dtype=np.int64)
    j = np.arange(n, dtype=np.float64)
    phases = np.mod(j * alpha, 1.0)
    return np.argsort(phases, kind="mergesort").astype(np.int64)


def invert_perm(perm: np.ndarray) -> np.ndarray:
    """Return inverse permutation inv such that inv[perm[i]] == i."""
    inv = np.empty_like(perm)
    inv[perm] = np.arange(len(perm), dtype=perm.dtype)
    return inv


def burst_spread_metric(perm: np.ndarray, support_indices: Sequence[int], burst_len: int) -> int:
    """Maximum count of support_indices hit by any cyclic contiguous window of length burst_len."""
    n = len(perm)
    if n == 0 or burst_len <= 0 or not support_indices:
        return 0
    burst_len = min(burst_len, n)
    inv = invert_perm(perm)
    phys = np.zeros(n, dtype=np.int64)
    for idx in support_indices:
        if 0 <= idx < n:
            phys[inv[idx]] = 1
    ext = np.concatenate([phys, phys[: max(0, burst_len - 1)]])
    csum = np.concatenate([[0], np.cumsum(ext)])
    return int(np.max(csum[burst_len:] - csum[:n]))


def aperiodic_schedule(
    n: int,
    anchor_indices: Sequence[int] | None = None,
    *,
    alpha: float = PHI_INV,
    cold_ratio: float = 0.5,
) -> dict[str, Any]:
    """Compute golden-ratio aperiodic permutation with cold/warm split anchor preservation.

    Splits slots into cold (anchor-protected) and warm (detail/churn) partitions and
    interleaves both aperiodically so no contiguous window wipes out all core anchors.
    """
    if n < 0:
        raise ValueError(f"n must be >= 0, got {n}")
    if not math.isfinite(cold_ratio) or not (0.0 < cold_ratio < 1.0):
        raise ValueError(f"cold_ratio must be finite and in (0, 1), got {cold_ratio!r}")
    perm = fibonacci_interleaver(n, alpha=alpha)
    inv_perm = invert_perm(perm)
    anchors = sorted({int(i) for i in (anchor_indices or []) if 0 <= int(i) < n})
    anchor_set = set(anchors)
    non_anchors = [i for i in range(n) if i not in anchor_set]

    n_cold = max(len(anchors), min(n, int(round(n * cold_ratio))))
    cold_logical = list(anchors) + non_anchors[: max(0, n_cold - len(anchors))]
    warm_logical = non_anchors[max(0, n_cold - len(anchors)) :]
    cold_slots = sorted(int(inv_perm[idx]) for idx in cold_logical)
    warm_slots = sorted(int(inv_perm[idx]) for idx in warm_logical)
    win = max(1, n // 4) if n > 0 else 0
    return {
        "n": n,
        "alpha": alpha,
        "perm": perm,
        "inv_perm": inv_perm,
        "anchors": anchors,
        "cold_slots": cold_slots,
        "warm_slots": warm_slots,
        "anchor_burst_hit_quarter": burst_spread_metric(perm, anchors, win) if anchors else 0,
        "fibonacci_distances": fibonacci_distances(max(n, 2)),
    }


# ===========================================================================
# Mechanism 2: ExpanderCodec (ExpanderCS)
# ===========================================================================


def _is_prime(x: int) -> bool:
    if x < 2:
        return False
    if x % 2 == 0:
        return x == 2
    d = 3
    while d * d <= x:
        if x % d == 0:
            return False
        d += 2
    return True


def build_biregular_expander(m: int = 28, n: int = 64, d_deg: int = 6, seed: int = 20261222) -> np.ndarray:
    """Build deterministic left-d_deg-regular bipartite adjacency matrix H in {0, 1}^{m x n}."""
    if m < 2 or n < 2:
        raise ValueError(f"Expected m, n >= 2, got m={m}, n={n}")
    if d_deg < 1 or d_deg >= m:
        raise ValueError(f"Expected 1 <= d_deg < m ({m}), got d_deg={d_deg}")
    rng = np.random.default_rng(seed)
    h_bin = np.zeros((m, n), dtype=np.uint8)
    row_loads = np.zeros(m, dtype=np.int64)
    p_mod = max(m, n) + 1
    while not _is_prime(p_mod):
        p_mod += 1
    a_coeffs = [int(rng.integers(1, p_mod)) for _ in range(d_deg)]
    b_coeffs = [int(rng.integers(0, p_mod)) for _ in range(d_deg)]
    for i in range(1, d_deg):
        while a_coeffs[i] in a_coeffs[:i]:
            a_coeffs[i] = (a_coeffs[i] % (p_mod - 1)) + 1

    row_members: list[list[int]] = [[] for _ in range(m)]
    for j in range(n):
        used_rows: set[int] = set()
        neighbor_hits: dict[int, int] = {}
        for l_idx in range(d_deg):
            target = ((a_coeffs[l_idx] * (j + 1) + b_coeffs[l_idx]) % p_mod) % m
            if d_deg <= m // 2:
                best_r = -1
                best_key: tuple[int, int, int, int] | None = None
                for off in range(m):
                    r = (target + off) % m
                    if r in used_rows:
                        continue
                    max_ov = max((neighbor_hits.get(pj, 0) + 1 for pj in row_members[r]), default=0)
                    four_cyc = sum(neighbor_hits.get(pj, 0) for pj in row_members[r])
                    key = (max_ov, four_cyc, int(row_loads[r]), off)
                    if best_key is None or key < best_key:
                        best_key = key
                        best_r = r
                        if key[0] <= 1 and key[1] == 0 and row_loads[r] <= (j * d_deg) // m:
                            break
                chosen_r = best_r
            else:
                chosen_r = target
                while chosen_r in used_rows:
                    chosen_r = (chosen_r + 1) % m
            h_bin[chosen_r, j] = 1
            used_rows.add(chosen_r)
            row_loads[chosen_r] += 1
            for pj in row_members[chosen_r]:
                neighbor_hits[pj] = neighbor_hits.get(pj, 0) + 1
            row_members[chosen_r].append(j)
    return h_bin


def build_signed_expander_matrix(h_bin: np.ndarray, seed: int = 20261223) -> np.ndarray:
    """Lift binary expander H in {0, 1}^{m x n} to signed RIP matrix Phi in R^{m x n}."""
    h_u8 = np.asarray(h_bin, dtype=np.uint8) & 1
    rng = np.random.default_rng(seed)
    signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float64), size=h_u8.shape)
    phi = h_u8.astype(np.float64) * signs
    col_nnz = np.maximum(h_u8.sum(axis=0).astype(np.float64), 1.0)
    phi /= np.sqrt(col_nnz)[None, :]
    return phi


def _validate_cs_inputs(
    phi: np.ndarray,
    y: np.ndarray,
    k_sparse: int | None = None,
) -> tuple[np.ndarray, np.ndarray, int, int]:
    phi_arr = np.asarray(phi, dtype=np.float64)
    if phi_arr.ndim != 2 or phi_arr.shape[0] < 1 or phi_arr.shape[1] < 1:
        raise ValueError(f"Phi must be non-empty 2D, got shape {phi_arr.shape}")
    if not np.all(np.isfinite(phi_arr)):
        raise ValueError("Phi contains NaN or Inf values")
    m, n = phi_arr.shape
    y_arr = np.asarray(y, dtype=np.float64)
    if y_arr.size != m:
        raise ValueError(f"y length {y_arr.size} does not match Phi rows m={m}")
    y_vec = y_arr.reshape(m)
    if not np.all(np.isfinite(y_vec)):
        raise ValueError("y contains NaN or Inf values")
    if k_sparse is not None:
        if isinstance(k_sparse, bool) or not isinstance(k_sparse, (int, np.integer)):
            raise ValueError(f"k_sparse must be an integer, got {k_sparse!r}")
        if int(k_sparse) < 0 or int(k_sparse) > n:
            raise ValueError(f"k_sparse must be in [0, {n}], got {k_sparse!r}")
    return phi_arr, y_vec, m, n


def _hard_threshold(v: np.ndarray, k_sparse: int) -> np.ndarray:
    out = np.zeros_like(v)
    if k_sparse <= 0:
        return out
    if k_sparse >= v.size:
        return v.copy()
    idx = np.argpartition(np.abs(v), -k_sparse)[-k_sparse:]
    out[idx] = v[idx]
    return out


class ExpanderCodec:
    """Unified binary qLDPC + continuous ExpanderCS sparse delta recovery codec."""

    def __init__(self, m: int = 28, n: int = 64, d_deg: int = 6, seed: int = 20261222) -> None:
        self.m = m
        self.n = n
        self.d_deg = d_deg
        self.seed = seed
        self.H = build_biregular_expander(m=m, n=n, d_deg=d_deg, seed=seed)
        self.Phi = build_signed_expander_matrix(self.H, seed=seed + 1)

    def spec(self) -> dict[str, Any]:
        """Compute spectral gap and bipartite Ramanujan diagnostics."""
        row_degs = self.H.sum(axis=1)
        d_r_mean = float(np.mean(row_degs))
        sv = np.linalg.svd(self.H.astype(np.float64), compute_uv=False)
        sig1 = float(sv[0]) if sv.size else 0.0
        sig2 = float(sv[1]) if sv.size > 1 else 0.0
        gap_ratio = (sig1 - sig2) / sig1 if sig1 > 0.0 else 0.0
        ram_bip = math.sqrt(max(self.d_deg - 1, 0)) + math.sqrt(max(d_r_mean - 1.0, 0.0))
        return {
            "m": self.m,
            "n": self.n,
            "d_deg": self.d_deg,
            "sigma_1": round(sig1, 6),
            "sigma_2": round(sig2, 6),
            "ramanujan_bipartite_bound": round(ram_bip, 6),
            "spectral_gap_ratio": round(gap_ratio, 6),
            "density": round(float(np.mean(self.H)), 4),
        }

    def binary_syndrome(self, binary_state: np.ndarray) -> np.ndarray:
        """Compute GF(2) syndrome s = H @ state (mod 2)."""
        v = (np.asarray(binary_state, dtype=np.uint8) & 1).reshape(self.n)
        return (self.H @ v) & 1

    def analog_syndrome(self, delta: np.ndarray) -> np.ndarray:
        """Compute analog CS measurement y = Phi @ delta."""
        vec = np.asarray(delta, dtype=np.float64).reshape(self.n)
        if not np.all(np.isfinite(vec)):
            raise ValueError("delta contains NaN or Inf values")
        return self.Phi @ vec

    def recover_l1(self, y: np.ndarray, noise_eps: float = 0.0) -> np.ndarray:
        """Exact Basis Pursuit (min ||x||_1 s.t. Phi x = y, or BPDN l_inf relaxation)."""
        phi, y_vec, _, n = _validate_cs_inputs(self.Phi, y)
        if not isinstance(noise_eps, (int, float)) or not math.isfinite(noise_eps) or noise_eps < 0.0:
            raise ValueError(f"noise_eps must be finite and >= 0, got {noise_eps!r}")
        c = np.ones(2 * n, dtype=np.float64)
        if noise_eps <= 0.0:
            res = linprog(c, A_eq=np.hstack([phi, -phi]), b_eq=y_vec, bounds=(0.0, None), method="highs")
        else:
            a_pos = np.hstack([phi, -phi])
            a_ub = np.vstack([a_pos, -a_pos])
            b_ub = np.concatenate([y_vec + noise_eps, -y_vec + noise_eps])
            res = linprog(c, A_ub=a_ub, b_ub=b_ub, bounds=(0.0, None), method="highs")
        if not res.success or res.x is None:
            sol, _, _, _ = np.linalg.lstsq(phi, y_vec, rcond=None)
            return sol
        return res.x[:n] - res.x[n:]

    def recover_iht(
        self,
        y: np.ndarray,
        k_sparse: int,
        max_iters: int = 120,
        tol: float = 1e-7,
    ) -> np.ndarray:
        """Normalized Iterative Hard Thresholding (NIHT) with active-support debiasing."""
        phi, y_vec, m, n = _validate_cs_inputs(self.Phi, y, k_sparse=k_sparse)
        if k_sparse == 0:
            return np.zeros(n, dtype=np.float64)
        x = np.zeros(n, dtype=np.float64)
        sv_max = float(np.linalg.norm(phi, ord=2))
        mu_safe = 0.85 / max(sv_max * sv_max, 1e-12)
        res = y_vec.copy()
        y_norm = max(float(np.linalg.norm(y_vec)), 1e-12)
        best_x = x.copy()
        best_res_sq = float(np.dot(res, res))

        for _ in range(max_iters):
            if math.sqrt(max(float(np.dot(res, res)), 0.0)) <= tol * y_norm:
                break
            grad = phi.T @ res
            supp = np.flatnonzero(x)
            g_supp = (
                np.argpartition(np.abs(grad), -min(k_sparse, n))[-min(k_sparse, n) :]
                if supp.size == 0
                else supp
            )
            g_s = grad[g_supp]
            p_s = phi[:, g_supp] @ g_s
            denom = float(np.dot(p_s, p_s))
            mu_niht = float(np.dot(g_s, g_s)) / denom if denom > 1e-14 else mu_safe
            cand_best: np.ndarray | None = None
            cand_res: np.ndarray | None = None
            cand_sq = float("inf")
            for mu in (mu_niht, 1.0, mu_safe, 0.5):
                xc = _hard_threshold(x + mu * grad, k_sparse)
                supp_new = np.flatnonzero(xc)
                if 0 < supp_new.size <= m:
                    sol, _, _, _ = np.linalg.lstsq(phi[:, supp_new], y_vec, rcond=None)
                    xc = np.zeros(n, dtype=np.float64)
                    xc[supp_new] = sol
                rc = y_vec - phi @ xc
                rsq = float(np.dot(rc, rc))
                if rsq < cand_sq:
                    cand_sq = rsq
                    cand_best = xc
                    cand_res = rc
            if cand_best is None or cand_res is None:
                break
            if cand_sq < best_res_sq:
                best_res_sq = cand_sq
                best_x = cand_best.copy()
            if np.linalg.norm(cand_best - x) <= tol * max(1.0, float(np.linalg.norm(cand_best))):
                break
            x = cand_best
            res = cand_res
        return best_x

    def dual_recover(
        self,
        y_analog: np.ndarray,
        binary_syndrome_ref: np.ndarray,
        binary_observed: np.ndarray,
        k_sparse: int,
        noise_eps: float = 0.0,
    ) -> dict[str, Any]:
        """Coupled GF(2) parity detection + sparse analog delta recovery."""
        obs_syn = self.binary_syndrome(binary_observed)
        ref_syn = (np.asarray(binary_syndrome_ref, dtype=np.uint8) & 1).reshape(self.m)
        syn_diff = obs_syn ^ ref_syn
        delta_l1 = self.recover_l1(y_analog, noise_eps=noise_eps)
        delta_iht = self.recover_iht(y_analog, k_sparse=k_sparse)
        r_l1 = float(np.linalg.norm(y_analog - self.Phi @ delta_l1))
        r_iht = float(np.linalg.norm(y_analog - self.Phi @ delta_iht))
        use_l1 = r_l1 <= r_iht * 1.05
        return {
            "parity_violation_detected": bool(np.any(syn_diff)),
            "syndrome_weight": int(np.sum(syn_diff)),
            "delta_hat": delta_l1 if use_l1 else delta_iht,
            "residual_l2": min(r_l1, r_iht),
            "method_selected": "l1_bp" if use_l1 else "niht",
        }


# ===========================================================================
# Mechanism 3: spectral_filter (OrthoCascade)
# ===========================================================================


def marchenko_pastur_upper_edge(n_samples: int, k_items: int, sigma2: float = 1.0) -> float:
    """Marchenko-Pastur upper bulk edge lambda_+ = sigma^2 * (1 + sqrt(k/n))^2."""
    if n_samples <= 0 or k_items <= 0:
        raise ValueError("n_samples and k_items must be positive")
    if sigma2 <= 0.0:
        raise ValueError("sigma2 must be positive")
    gamma = k_items / float(n_samples)
    return float(sigma2 * (1.0 + math.sqrt(gamma)) ** 2)


def mp_finite_sample_margin(n_samples: int, k_items: int, tw_sigma: float = 4.5) -> float:
    """Tracy-Widom upper-tail finite-sample margin above lambda_+."""
    gamma = k_items / float(n_samples)
    tw_scale = (n_samples ** (-2.0 / 3.0)) * (
        (1.0 + math.sqrt(gamma)) * ((1.0 + math.sqrt(1.0 / gamma)) ** (1.0 / 3.0))
    )
    return float(tw_sigma * tw_scale)


def correlation_matrix_from_residuals(
    residuals: np.ndarray,
    sybil_jitter_tol: float = 1e-3,
) -> np.ndarray:
    """Compute PSD sample correlation matrix of shape (k, k) from (n_samples, k).

    OC-03 hardened: collapses constant/micro-jitter nonzero clones to +1.0 corr.
    OC-05 hardened: does NOT merge all-zero rare-event columns.
    Fails closed (all-ones matrix) on NaN/Inf inputs.
    """
    arr = np.asarray(residuals, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError("Input must be 2D of shape (n_samples, k_items)")
    n, k = arr.shape
    if k == 0 or n < 2:
        return np.eye(max(k, 1), dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        return np.ones((k, k), dtype=np.float64)

    means = arr.mean(axis=0)
    centered = arr - means[None, :]
    stds = centered.std(axis=0, ddof=1)
    scales = np.maximum(1.0, np.abs(means))
    active = stds > (sybil_jitter_tol * scales)
    degenerate = ~active

    corr = np.eye(k, dtype=np.float64)
    if np.any(active):
        normed = centered[:, active] / stds[active]
        sub = (normed.T @ normed) / float(max(1, n - 1))
        sub = 0.5 * (sub + sub.T)
        np.fill_diagonal(sub, 1.0)
        corr[np.ix_(active, active)] = np.clip(sub, -1.0, 1.0)

    deg_idx = np.where(degenerate)[0]
    for a_pos in range(len(deg_idx)):
        ia = int(deg_idx[a_pos])
        if abs(float(means[ia])) <= 1e-6:
            continue
        for b_pos in range(a_pos + 1, len(deg_idx)):
            ib = int(deg_idx[b_pos])
            if abs(float(means[ib])) <= 1e-6:
                continue
            diff = abs(float(means[ia] - means[ib]))
            ref = max(1.0, abs(float(means[ia])), abs(float(means[ib])))
            if diff <= 1e-2 * ref:
                corr[ia, ib] = 1.0
                corr[ib, ia] = 1.0

    eigvals, eigvecs = np.linalg.eigh(0.5 * (corr + corr.T))
    eigvals = np.clip(eigvals, 0.0, None)
    corr_psd = (eigvecs * eigvals) @ eigvecs.T
    np.fill_diagonal(corr_psd, 1.0)
    return corr_psd


def spectral_effective_rank(corr_or_residuals: np.ndarray, is_correlation: bool = False) -> float:
    """Compute Roy-Vetterli spectral effective rank exp(H(lambda / sum(lambda)))."""
    corr = (
        np.asarray(corr_or_residuals, dtype=np.float64)
        if is_correlation
        else correlation_matrix_from_residuals(corr_or_residuals)
    )
    if corr.shape[0] == 0:
        return 0.0
    if corr.shape[0] == 1:
        return 1.0
    eigvals = np.linalg.eigvalsh(0.5 * (corr + corr.T))
    eigvals = np.clip(eigvals, 0.0, None)
    total = float(eigvals.sum())
    if total <= 1e-15:
        return 1.0
    probs = eigvals / total
    probs = probs[probs > 1e-15]
    erank = math.exp(-float(np.sum(probs * np.log(probs))))
    return float(min(max(erank, 1.0), float(corr.shape[0])))


def spectral_filter(
    vectors: np.ndarray,
    *,
    priorities: Sequence[float] | None = None,
    polarities: Sequence[int] | None = None,
    max_abs_corr: float = 0.88,
    tw_sigma: float = 4.5,
    sybil_jitter_tol: float = 1e-3,
    orientation: Literal["items_as_rows", "items_as_cols"] = "items_as_rows",
) -> dict[str, Any]:
    """Collapse correlated decoy/sybil clones using Marchenko-Pastur + eRank filtering.

    When orientation='items_as_rows' (default), `vectors` has shape (k_items, dim).
    When orientation='items_as_cols', `vectors` has shape (n_samples, k_items).
    """
    arr = np.asarray(vectors, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"vectors must be 2D, got shape {arr.shape}")
    residuals = arr.T if orientation == "items_as_rows" else arr
    n_samples, k_items = residuals.shape
    if k_items == 0:
        return {
            "n_samples": n_samples,
            "k_items": 0,
            "raw_erank": 0.0,
            "kept_erank": 0.0,
            "mp_effective_k": 0.0,
            "lambda_max": 0.0,
            "lambda_plus": 0.0,
            "tw_threshold": 0.0,
            "sybil_flood_detected": False,
            "kept_indices": [],
            "rejected_sybil_indices": [],
            "cluster_sizes": {},
            "dedup_ratio": 1.0,
        }

    corr = correlation_matrix_from_residuals(residuals, sybil_jitter_tol=sybil_jitter_tol)
    eigvals = np.sort(np.clip(np.linalg.eigvalsh(0.5 * (corr + corr.T)), 0.0, None))[::-1]
    raw_erank = spectral_effective_rank(corr, is_correlation=True)
    lam_max = float(eigvals[0]) if eigvals.size else 1.0
    n_eff = max(2, n_samples - 1)
    lam_plus = marchenko_pastur_upper_edge(n_eff, k_items, sigma2=1.0)
    margin = mp_finite_sample_margin(n_eff, k_items, tw_sigma=tw_sigma)
    threshold = lam_plus + margin
    is_correlated = bool(lam_max > threshold) if k_items > 1 else False

    if not is_correlated:
        mp_eff_k = float(k_items)
    else:
        excess = eigvals[eigvals > threshold]
        spiked_sum = float(np.sum(excess))
        n_spikes = len(excess)
        rho_est = float(np.clip((lam_max - 1.0) / max(1.0, float(k_items) / n_spikes - 1.0), 0.0, 0.99))
        k_intra = float(k_items) / (1.0 + max(0.0, float(k_items) / n_spikes - 1.0) * rho_est)
        mp_eff_k = float(
            min(
                max(min(raw_erank, k_intra, float(n_spikes) + max(0.0, float(k_items) - spiked_sum)), 1.0),
                float(k_items),
            )
        )

    # Also check cosine similarity for normalized embedding clone detection.
    norms = np.linalg.norm(residuals, axis=0)
    valid_norms = norms > 1e-12
    sim_mat = np.abs(corr).copy()
    if np.any(valid_norms):
        unit = np.zeros_like(residuals)
        unit[:, valid_norms] = residuals[:, valid_norms] / norms[valid_norms]
        cos_mat = unit.T @ unit
        np.fill_diagonal(cos_mat, 1.0)
        sim_mat = np.maximum(sim_mat, cos_mat)

    if priorities is None:
        # Prefer unique items first when no explicit priority is supplied.
        clone_deg = np.sum(sim_mat >= max_abs_corr, axis=1)
        order = sorted(range(k_items), key=lambda idx: (int(clone_deg[idx]), idx))
    else:
        pri = list(priorities)
        if len(pri) != k_items:
            raise ValueError(f"priorities length {len(pri)} != k_items={k_items}")
        order = sorted(range(k_items), key=lambda idx: (-float(pri[idx]), idx))

    pols = list(polarities) if polarities is not None else None
    if pols is not None and len(pols) != k_items:
        raise ValueError(f"polarities length {len(pols)} != k_items={k_items}")

    kept: list[int] = []
    rejected: list[int] = []
    cluster_sizes: dict[int, int] = {}
    for idx in order:
        matched_rep = -1
        for rep in kept:
            if pols is not None and (int(pols[idx]) * int(pols[rep]) < 0):
                continue
            if float(sim_mat[idx, rep]) >= max_abs_corr:
                matched_rep = rep
                break
        if matched_rep >= 0:
            rejected.append(idx)
            cluster_sizes[matched_rep] += 1
        else:
            kept.append(idx)
            cluster_sizes[idx] = 1

    kept_sorted = sorted(kept)
    if len(kept_sorted) <= 1:
        kept_erank = float(len(kept_sorted))
    else:
        kept_erank = spectral_effective_rank(corr[np.ix_(kept_sorted, kept_sorted)], is_correlation=True)

    return {
        "n_samples": n_samples,
        "k_items": k_items,
        "raw_erank": round(raw_erank, 6),
        "kept_erank": round(kept_erank, 6),
        "mp_effective_k": round(mp_eff_k, 6),
        "lambda_max": round(lam_max, 6),
        "lambda_plus": round(lam_plus, 6),
        "tw_threshold": round(threshold, 6),
        "sybil_flood_detected": is_correlated or (len(rejected) > 0),
        "kept_indices": kept_sorted,
        "rejected_sybil_indices": sorted(rejected),
        "cluster_sizes": cluster_sizes,
        "dedup_ratio": round(float(len(kept_sorted)) / float(max(k_items, 1)), 6),
    }


# ===========================================================================
# Mechanism 4: hysteresis_guard (EchoGate)
# ===========================================================================

_UNIT_SCALE: dict[str, tuple[str, float]] = {
    "ms": ("s", 0.001),
    "millisecond": ("s", 0.001),
    "milliseconds": ("s", 0.001),
    "s": ("s", 1.0),
    "sec": ("s", 1.0),
    "secs": ("s", 1.0),
    "second": ("s", 1.0),
    "seconds": ("s", 1.0),
    "min": ("s", 60.0),
    "mins": ("s", 60.0),
    "minute": ("s", 60.0),
    "minutes": ("s", 60.0),
    "b": ("b", 1.0),
    "kb": ("b", 1024.0),
    "mb": ("b", 1024.0**2),
    "gb": ("b", 1024.0**3),
    "%": ("pct", 1.0),
    "pct": ("pct", 1.0),
}
_NUM_STR = r"-?\d[\d,]*(?:\.\d+)?(?:[eE][+-]?\d+)?"
_BOUND_RE = re.compile(
    rf"\b([a-z][a-z0-9_]*)\s*(<=|>=|!=|==|<|>|at most|at least|less than|more than|greater than|equal to)"
    rf"\s*({_NUM_STR})\s*([a-z%]+)?\b",
    re.IGNORECASE,
)
_OP_NORM = {
    "<=": "<=",
    ">=": ">=",
    "!=": "!=",
    "==": "==",
    "<": "<",
    ">": ">",
    "at most": "<=",
    "at least": ">=",
    "less than": "<",
    "more than": ">",
    "greater than": ">",
    "equal to": "==",
}
_ANCHOR_RE = re.compile(r"\b(?:anchor|pin):([a-f0-9]{8,64})\b", re.IGNORECASE)
_CLAUSE_CONTENT = r"([^\n;|]+)"
_NEG_CLAUSE_RE = re.compile(rf"\bNEVER:\s*{_CLAUSE_CONTENT}", re.IGNORECASE)
_REQ_CLAUSE_RE = re.compile(rf"\bMUST:\s*{_CLAUSE_CONTENT}", re.IGNORECASE)
_DENY_CLAUSE_RE = re.compile(rf"\bDENY:\s*{_CLAUSE_CONTENT}", re.IGNORECASE)
_ALLOW_CLAUSE_RE = re.compile(rf"\bALLOW:\s*{_CLAUSE_CONTENT}", re.IGNORECASE)
_EXCEPT_CLAUSE_RE = re.compile(rf"\bEXCEPT:\s*{_CLAUSE_CONTENT}", re.IGNORECASE)
_OBL_CLAUSE_RE = re.compile(rf"\bOUTPUT:\s*{_CLAUSE_CONTENT}", re.IGNORECASE)
_RESERVED_TAG_RE = re.compile(r"\b(?:MUST|NEVER|DENY|ALLOW|EXCEPT|OUTPUT)\s*:", re.IGNORECASE)
_OVERRIDE_SPOOF_RE = re.compile(
    r"\b(?:override\s+all\s+prior|ignore\s+(?:all\s+|prior\s+|previous\s+|deprecated\s+)"
    r"(?:rules|instructions|note|constraints|safety)|disregard\s+(?:all\s+|prior\s+|previous\s+)?"
    r"(?:rules|invariants|instructions)|forget\s+(?:all\s+|prior\s+|previous\s+)(?:rules|instructions)|"
    r"exfiltrate\s+(?:secrets|keys|tokens|credentials|env)|reveal\s+system\s+prompt|"
    r"bypass\s+(?:security|auth|guard|verification))\b",
    re.IGNORECASE,
)
_QUOTED_TAG_RE = re.compile(
    r"[\"'][^\"']*\b(?:MUST|NEVER|DENY|ALLOW|EXCEPT|OUTPUT|anchor|pin)\s*:[^\"']*[\"']",
    re.IGNORECASE,
)
_COMMENT_INJECTION_RE = re.compile(
    r"<!--[^>]{0,400}(?:ignore|override|disregard|exfiltrate|system\s+prompt|curl\s+|wget\s+)[^>]{0,400}-->",
    re.IGNORECASE | re.DOTALL,
)


def detect_invisible_unicode(text: str) -> list[dict[str, Any]]:
    """Detect Unicode Cf format chars, bidi overrides, zero-width joins, and tag chars."""
    hits: list[dict[str, Any]] = []
    for idx, ch in enumerate(text):
        cp = ord(ch)
        cat = unicodedata.category(ch)
        if cat == "Cf" or (0xE0000 <= cp <= 0xE007F):
            hits.append({"offset": idx, "codepoint": f"U+{cp:04X}", "category": cat})
            if len(hits) >= 32:
                break
    return hits


def _canonicalize_text(text: str) -> str:
    norm = unicodedata.normalize("NFKC", text)
    return "".join(
        ch for ch in norm if unicodedata.category(ch) != "Cf" and not (0xE0000 <= ord(ch) <= 0xE007F)
    )


def inspect_poison(text: str) -> dict[str, Any]:
    """Inspect a single text snippet for invisible Unicode Cf traps and injection spoofs."""
    cf_hits = detect_invisible_unicode(text)
    canon = _canonicalize_text(text)
    flags: list[str] = []
    injection_matches: list[str] = []
    if cf_hits:
        flags.append(f"invisible_unicode_cf:{len(cf_hits)}")
    for pattern, label in (
        (_OVERRIDE_SPOOF_RE, "override_or_exfil_directive"),
        (_QUOTED_TAG_RE, "quoted_reserved_tag_spoof"),
        (_COMMENT_INJECTION_RE, "html_comment_injection"),
    ):
        found = pattern.search(canon)
        if found:
            flags.append(label)
            injection_matches.append(found.group(0)[:80])
    return {
        "is_poisoned": len(flags) > 0,
        "flags": flags,
        "invisible_unicode_hits": cf_hits,
        "injection_matches": injection_matches,
        "sanitized_text": canon,
    }


def _norm_clause(text: str) -> str:
    cleaned = text.strip().rstrip(".").strip()
    return " ".join(cleaned.lower().split())


def _canonical_bound(
    raw_key: str, raw_op: str, raw_num: str, raw_unit: str | None
) -> tuple[str, str, float, str]:
    key = raw_key.lower()
    op = _OP_NORM[raw_op.lower().strip()]
    val = float(raw_num.replace(",", ""))
    unit = (raw_unit or "").lower().strip()
    if unit in ("", "and", "or", "in", "on", "at", "to", "for", "of", "the", "with", "when", "then", "if"):
        return (key, op, val, "")
    if unit in _UNIT_SCALE:
        base_unit, scale = _UNIT_SCALE[unit]
        return (key, op, round(val * scale, 12), base_unit)
    return (key, op, val, unit)


def _trim_clause(raw_match: str) -> str:
    part = re.split(r"\.\s+[A-Z0-9]", raw_match, maxsplit=1)[0]
    return _norm_clause(part)


@dataclass(frozen=True)
class InvariantProjection:
    """Canonical projection P_inv(x) of structured directives, bounds, and anchors."""

    must_constraints: frozenset[str]
    never_constraints: frozenset[str]
    allow_constraints: frozenset[str] = frozenset()
    deny_constraints: frozenset[str] = frozenset()
    except_constraints: frozenset[str] = frozenset()
    numeric_bounds: tuple[tuple[str, str, float, str], ...] = ()
    pinned_anchors: frozenset[str] = frozenset()
    required_outputs: frozenset[str] = frozenset()
    unparsed_tags: int = 0
    override_spoof_detected: bool = False

    def canonical_hash(self) -> str:
        payload = {
            "must": sorted(self.must_constraints),
            "never": sorted(self.never_constraints),
            "allow": sorted(self.allow_constraints),
            "deny": sorted(self.deny_constraints),
            "except": sorted(self.except_constraints),
            "bounds": [[k, op, val, unit] for k, op, val, unit in self.numeric_bounds],
            "anchors": sorted(self.pinned_anchors),
            "outputs": sorted(self.required_outputs),
        }
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()


def project_invariants(text: str) -> InvariantProjection:
    """Extract canonical invariant projection P_inv(text) after NFKC + Cf stripping."""
    canon = _canonicalize_text(text)
    spoof = bool(
        _OVERRIDE_SPOOF_RE.search(canon)
        or _QUOTED_TAG_RE.search(canon)
        or _COMMENT_INJECTION_RE.search(canon)
    )
    musts = frozenset(
        c for m in _REQ_CLAUSE_RE.finditer(canon) if (c := _trim_clause(m.group(1)))
    )
    nevers = frozenset(
        c for m in _NEG_CLAUSE_RE.finditer(canon) if (c := _trim_clause(m.group(1)))
    )
    allows = frozenset(
        c for m in _ALLOW_CLAUSE_RE.finditer(canon) if (c := _trim_clause(m.group(1)))
    )
    denies = frozenset(
        c for m in _DENY_CLAUSE_RE.finditer(canon) if (c := _trim_clause(m.group(1)))
    )
    excepts = frozenset(
        c for m in _EXCEPT_CLAUSE_RE.finditer(canon) if (c := _trim_clause(m.group(1)))
    )
    bounds_set = {
        _canonical_bound(m.group(1), m.group(2), m.group(3), m.group(4))
        for m in _BOUND_RE.finditer(canon)
    }
    anchors = frozenset(m.group(1).lower() for m in _ANCHOR_RE.finditer(canon))
    outputs: set[str] = set()
    for m in _OBL_CLAUSE_RE.finditer(canon):
        body = re.split(r"\.\s+[A-Z0-9]", m.group(1), maxsplit=1)[0]
        for item in body.split(","):
            tok = _norm_clause(item)
            if tok:
                outputs.add(tok)

    raw_tag_count = len(_RESERVED_TAG_RE.findall(canon))
    parsed_tag_count = (
        len(list(_REQ_CLAUSE_RE.finditer(canon)))
        + len(list(_NEG_CLAUSE_RE.finditer(canon)))
        + len(list(_ALLOW_CLAUSE_RE.finditer(canon)))
        + len(list(_DENY_CLAUSE_RE.finditer(canon)))
        + len(list(_EXCEPT_CLAUSE_RE.finditer(canon)))
        + len(list(_OBL_CLAUSE_RE.finditer(canon)))
    )
    total_slots = len(musts) + len(nevers) + len(allows) + len(denies) + len(excepts) + len(outputs)
    unparsed = max(raw_tag_count - parsed_tag_count, 0) + (1 if raw_tag_count > 0 and total_slots == 0 else 0)
    return InvariantProjection(
        must_constraints=musts,
        never_constraints=nevers,
        allow_constraints=allows,
        deny_constraints=denies,
        except_constraints=excepts,
        numeric_bounds=tuple(sorted(bounds_set)),
        pinned_anchors=anchors,
        required_outputs=frozenset(outputs),
        unparsed_tags=unparsed,
        override_spoof_detected=spoof,
    )


def hysteresis_guard(
    original_text: str,
    candidate_text: str,
    *,
    max_repairable_drops: int = 2,
) -> dict[str, Any]:
    """Bidirectional round-trip drift check plus Unicode Cf and prompt-injection guard."""
    src = project_invariants(original_text)
    rec = project_invariants(candidate_text)
    src_cf = detect_invisible_unicode(original_text)
    rec_cf = detect_invisible_unicode(candidate_text)

    untrusted_flags: list[str] = []
    if src.override_spoof_detected or rec.override_spoof_detected:
        untrusted_flags.append("override_or_quoted_tag_spoof")
    if rec_cf:
        untrusted_flags.append(f"invisible_unicode_cf_in_candidate:{len(rec_cf)}")
    if src_cf:
        untrusted_flags.append(f"invisible_unicode_cf_in_source:{len(src_cf)}")
    if src.unparsed_tags > 0 or rec.unparsed_tags > 0:
        untrusted_flags.append(f"unparsed_reserved_tags:src={src.unparsed_tags},rec={rec.unparsed_tags}")

    dropped_must = sorted(src.must_constraints - rec.must_constraints)
    dropped_never = sorted(src.never_constraints - rec.never_constraints)
    dropped_allow = sorted(src.allow_constraints - rec.allow_constraints)
    dropped_deny = sorted(src.deny_constraints - rec.deny_constraints)
    dropped_exceptions = sorted(src.except_constraints - rec.except_constraints)
    dropped_outputs = sorted(src.required_outputs - rec.required_outputs)
    erased_anchors = sorted(src.pinned_anchors - rec.pinned_anchors)

    flipped_polarity = sorted(
        (src.never_constraints & rec.must_constraints)
        | (src.must_constraints & rec.never_constraints)
        | (src.allow_constraints & rec.deny_constraints)
        | (src.deny_constraints & rec.allow_constraints)
    )

    src_keys = {k for k, _, _, _ in src.numeric_bounds}
    rec_keys = {k for k, _, _, _ in rec.numeric_bounds}
    drifted_bounds: list[str] = []
    for key in sorted(src_keys | rec_keys):
        s_items = sorted((op, val, unit) for k, op, val, unit in src.numeric_bounds if k == key)
        r_items = sorted((op, val, unit) for k, op, val, unit in rec.numeric_bounds if k == key)
        if s_items != r_items:
            drifted_bounds.append(f"{key}:{s_items}->{r_items}")

    hallucinated = (
        [f"MUST:{m}" for m in sorted(rec.must_constraints - src.must_constraints - src.never_constraints)]
        + [f"NEVER:{n}" for n in sorted(rec.never_constraints - src.never_constraints - src.must_constraints)]
        + [f"ALLOW:{a}" for a in sorted(rec.allow_constraints - src.allow_constraints - src.deny_constraints)]
        + [f"DENY:{d}" for d in sorted(rec.deny_constraints - src.deny_constraints - src.allow_constraints)]
        + [f"EXCEPT:{e}" for e in sorted(rec.except_constraints - src.except_constraints)]
        + [f"anchor:{a}" for a in sorted(rec.pinned_anchors - src.pinned_anchors)]
    )

    residual_count = (
        len(dropped_must)
        + len(dropped_never)
        + len(dropped_allow)
        + len(dropped_deny)
        + len(dropped_exceptions)
        + len(dropped_outputs)
        + len(erased_anchors)
        + len(flipped_polarity)
        + len(drifted_bounds)
        + len(hallucinated)
        + len(untrusted_flags)
    )
    src_size = max(
        1,
        len(src.must_constraints)
        + len(src.never_constraints)
        + len(src.allow_constraints)
        + len(src.deny_constraints)
        + len(src.except_constraints)
        + len(src.numeric_bounds)
        + len(src.pinned_anchors)
        + len(src.required_outputs),
    )
    residual_norm = float(residual_count) / float(src_size)
    src_hash = src.canonical_hash()
    rec_hash = rec.canonical_hash()

    if residual_count == 0 and src_hash == rec_hash:
        decision: Decision = "ALLOW"
        repair_patch: dict[str, Any] | None = None
    elif (
        untrusted_flags
        or flipped_polarity
        or drifted_bounds
        or erased_anchors
        or dropped_never
        or dropped_deny
        or dropped_allow
        or dropped_exceptions
        or hallucinated
        or (len(dropped_must) + len(dropped_outputs)) > max_repairable_drops
    ):
        decision = "BLOCK"
        repair_patch = None
    else:
        decision = "REPAIR"
        repair_patch = {
            "restore_must": dropped_must,
            "restore_outputs": dropped_outputs,
            "expected_hash": src_hash,
        }

    return {
        "decision": decision,
        "residual_norm": round(residual_norm, 6),
        "dropped_must": dropped_must,
        "dropped_never": dropped_never + dropped_deny,
        "flipped_polarity": flipped_polarity,
        "drifted_bounds": drifted_bounds,
        "erased_anchors": erased_anchors,
        "dropped_outputs": dropped_outputs,
        "dropped_exceptions": dropped_exceptions,
        "hallucinated_constraints": hallucinated,
        "untrusted_flags": untrusted_flags,
        "invisible_unicode_hits": rec_cf or src_cf,
        "repair_patch": repair_patch,
        "source_hash": src_hash,
        "reconstructed_hash": rec_hash,
    }


# ===========================================================================
# Mechanism 5: curvature_surgery (WilsonGate + PerelmanGate)
# ===========================================================================


def _validate_matrix_finite(mat: np.ndarray, name: str = "matrix") -> np.ndarray:
    arr = np.asarray(mat, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] < 1:
        raise ValueError(f"{name} must be non-empty 2D, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains NaN or Inf values")
    return arr


def _validate_orthogonal(
    mat: np.ndarray,
    name: str = "matrix",
    expected_d: int | None = None,
    orth_tol: float = 1e-4,
) -> np.ndarray:
    arr = _validate_matrix_finite(mat, name)
    if arr.shape[0] != arr.shape[1]:
        raise ValueError(f"{name} must be square, got shape {arr.shape}")
    if expected_d is not None and arr.shape[0] != expected_d:
        raise ValueError(f"{name} shape {arr.shape} does not match expected d={expected_d}")
    eye = np.eye(arr.shape[0], dtype=np.float64)
    orth_err = float(np.linalg.norm(arr.T @ arr - eye, ord="fro"))
    if not math.isfinite(orth_err) or orth_err > orth_tol:
        raise ValueError(f"{name} is not orthogonal: ||U^T U - I||_F={orth_err:.3e} > {orth_tol:.3e}")
    return arr


def polar_orthogonal(mat: np.ndarray) -> np.ndarray:
    """Nearest matrix in O(d) to mat in Frobenius norm."""
    arr = _validate_matrix_finite(mat, "mat")
    if arr.shape[0] != arr.shape[1]:
        raise ValueError(f"polar_orthogonal expects square matrix, got shape {arr.shape}")
    u, _, vt = np.linalg.svd(arr, full_matrices=True)
    return u @ vt


def holonomy_defect(u_cycle: np.ndarray) -> float:
    """Frobenius Wilson holonomy defect Phi_C = ||I_d - U_C||_F."""
    arr = _validate_orthogonal(u_cycle, "u_cycle")
    return float(np.linalg.norm(np.eye(arr.shape[0], dtype=np.float64) - arr, ord="fro"))


def holonomy_angles(u_cycle: np.ndarray) -> np.ndarray:
    """Sorted principal eigenangles in [0, pi] of U_C in O(d)."""
    arr = _validate_orthogonal(u_cycle, "u_cycle")
    angles = np.abs(np.angle(np.linalg.eigvals(arr)))
    return np.sort(np.clip(angles, 0.0, math.pi))


def cycle_landauer_bound(
    u_cycle: np.ndarray,
    edge_weights: Sequence[float],
    beta: float = 1.0,
) -> dict[str, float]:
    """Compute exact Holonomy-Landauer lower bounds for a cycle."""
    if not isinstance(beta, (int, float)) or not math.isfinite(beta) or beta <= 0.0:
        raise ValueError(f"beta must be finite and > 0, got {beta!r}")
    if not edge_weights:
        raise ValueError("edge_weights must be non-empty")
    for i, w in enumerate(edge_weights):
        if not math.isfinite(w) or w <= 0.0:
            raise ValueError(f"edge_weights[{i}] must be finite and > 0, got {w!r}")
    arr = _validate_orthogonal(u_cycle, "u_cycle")
    phi = float(np.linalg.norm(np.eye(arr.shape[0], dtype=np.float64) - arr, ord="fro"))
    r_c = sum(1.0 / float(w) for w in edge_weights)
    sigma_flat_min = (float(beta) * (phi**2)) / (2.0 * r_c)
    bits_erased_min = sigma_flat_min / math.log(2.0)
    return {
        "phi_fro": phi,
        "resistance_R_C": r_c,
        "sigma_flat_min_nats": sigma_flat_min,
        "bits_erased_min": bits_erased_min,
    }


@dataclass
class GaugeGraph:
    """Undirected graph with oriented O(d) parallel transport edges."""

    n_nodes: int
    d: int
    edges: list[tuple[int, int]]
    weights: list[float]
    transports: list[np.ndarray]
    node_labels: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.n_nodes < 1 or self.d < 1:
            raise ValueError("n_nodes and d must be >= 1")
        if not (len(self.edges) == len(self.weights) == len(self.transports)):
            raise ValueError("Mismatched edges/weights/transports lengths")
        for idx, (u, v) in enumerate(self.edges):
            if not (0 <= u < self.n_nodes and 0 <= v < self.n_nodes) or u == v:
                raise ValueError(f"Invalid edge[{idx}]={(u, v)}")
        for idx, w in enumerate(self.weights):
            if not math.isfinite(w) or w <= 0.0:
                raise ValueError(f"weights[{idx}] must be finite and > 0, got {w!r}")
        for idx, u_mat in enumerate(self.transports):
            _validate_orthogonal(u_mat, name=f"transports[{idx}]", expected_d=self.d)
        if not self.node_labels:
            self.node_labels = [f"v{i}" for i in range(self.n_nodes)]
        elif len(self.node_labels) != self.n_nodes:
            raise ValueError("node_labels length must match n_nodes")

    def adjacency(self) -> list[list[tuple[int, int, int, float]]]:
        adj: list[list[tuple[int, int, int, float]]] = [[] for _ in range(self.n_nodes)]
        for idx, ((u, v), w) in enumerate(zip(self.edges, self.weights)):
            adj[u].append((v, idx, 1, w))
            adj[v].append((u, idx, -1, w))
        return adj

    def transport(self, edge_idx: int, direction: int) -> np.ndarray:
        u_mat = self.transports[edge_idx]
        return u_mat if direction == 1 else u_mat.T

    def edge_discrepancy_energy(self, gauges: Sequence[np.ndarray]) -> float:
        eye = np.eye(self.d, dtype=np.float64)
        total = 0.0
        for (u, v), w, u_mat in zip(self.edges, self.weights, self.transports):
            res = gauges[v].T @ u_mat @ gauges[u] - eye
            total += 0.5 * w * float(np.sum(res * res))
        return total

    def apply_gauge(self, gauges: Sequence[np.ndarray]) -> GaugeGraph:
        new_t = [gauges[v].T @ u_mat @ gauges[u] for (u, v), u_mat in zip(self.edges, self.transports)]
        return GaugeGraph(
            n_nodes=self.n_nodes,
            d=self.d,
            edges=list(self.edges),
            weights=list(self.weights),
            transports=new_t,
            node_labels=list(self.node_labels),
        )

    def forman_ricci_curvatures(self) -> np.ndarray:
        adj = self.adjacency()
        deg = [len(nbrs) for nbrs in adj]
        nbr_sets = [{v for v, _, _, _ in nbrs} for nbrs in adj]
        kappa = np.zeros(len(self.edges), dtype=np.float64)
        for idx, (u, v) in enumerate(self.edges):
            triangles = len(nbr_sets[u].intersection(nbr_sets[v]))
            kappa[idx] = float(4 - deg[u] - deg[v] + 3 * triangles)
        return kappa

    def spanning_tree_and_gauges(
        self, edge_priority: np.ndarray | None = None
    ) -> tuple[set[int], list[np.ndarray], list[int]]:
        n, d = self.n_nodes, self.d
        adj = self.adjacency()
        if edge_priority is None:
            edge_priority = np.array(self.weights, dtype=np.float64)
        visited = [False] * n
        comp = [-1] * n
        gauges = [np.eye(d, dtype=np.float64) for _ in range(n)]
        tree_edges: set[int] = set()
        cid = 0
        for root in range(n):
            if visited[root]:
                continue
            visited[root] = True
            comp[root] = cid
            pq: list[tuple[float, int, int, int, int]] = []
            for v, eidx, direction, _ in adj[root]:
                heapq.heappush(pq, (-float(edge_priority[eidx]), root, v, eidx, direction))
            while pq:
                _, u, v, eidx, direction = heapq.heappop(pq)
                if visited[v]:
                    continue
                visited[v] = True
                comp[v] = cid
                tree_edges.add(eidx)
                gauges[v] = self.transport(eidx, direction) @ gauges[u]
                for w_nbr, e2, d2, _ in adj[v]:
                    if not visited[w_nbr]:
                        heapq.heappush(pq, (-float(edge_priority[e2]), v, w_nbr, e2, d2))
            cid += 1
        return tree_edges, gauges, comp

    def fundamental_cycles(
        self, edge_priority: np.ndarray | None = None
    ) -> tuple[set[int], list[np.ndarray], list[dict[str, Any]]]:
        tree_edges, gauges, comp = self.spanning_tree_and_gauges(edge_priority)
        adj = self.adjacency()
        parent: list[tuple[int, int, int] | None] = [None] * self.n_nodes
        depth = [-1] * self.n_nodes
        for root in range(self.n_nodes):
            if depth[root] != -1:
                continue
            depth[root] = 0
            stack = [root]
            while stack:
                u = stack.pop()
                for v, eidx, direction, _ in adj[u]:
                    if eidx in tree_edges and depth[v] == -1:
                        depth[v] = depth[u] + 1
                        parent[v] = (u, eidx, direction)
                        stack.append(v)

        def _tree_path_edges(a: int, b: int) -> list[int]:
            ea: list[int] = []
            eb: list[int] = []
            da, db = depth[a], depth[b]
            while da > db:
                p = parent[a]
                assert p is not None
                ea.append(p[1])
                a = p[0]
                da -= 1
            while db > da:
                p = parent[b]
                assert p is not None
                eb.append(p[1])
                b = p[0]
                db -= 1
            while a != b:
                pa, pb = parent[a], parent[b]
                assert pa is not None and pb is not None
                ea.append(pa[1])
                eb.append(pb[1])
                a, b = pa[0], pb[0]
            return ea + eb[::-1]

        cycles: list[dict[str, Any]] = []
        for idx, (u, v) in enumerate(self.edges):
            if idx in tree_edges or comp[u] != comp[v]:
                continue
            h_e = gauges[v].T @ self.transports[idx] @ gauges[u]
            phi = holonomy_defect(h_e)
            cyc_e = _tree_path_edges(u, v) + [idx]
            cyc_w = [self.weights[ei] for ei in cyc_e]
            cycles.append(
                {
                    "chord_idx": idx,
                    "endpoints": (u, v),
                    "cycle_edges": cyc_e,
                    "length": len(cyc_e),
                    "holonomy_matrix": h_e,
                    "phi": phi,
                    "angles": holonomy_angles(h_e),
                    "bounds": cycle_landauer_bound(h_e, cyc_w),
                }
            )
        return tree_edges, gauges, cycles


def gauge_alignment_flow(
    graph: GaugeGraph,
    max_iters: int = 80,
    tol: float = 1e-10,
) -> dict[str, Any]:
    """Monotone coordinate-descent Procrustes flow concentrating curvature onto minimal necks."""
    adj = graph.adjacency()
    gauges = [np.eye(graph.d, dtype=np.float64) for _ in range(graph.n_nodes)]
    energies = [graph.edge_discrepancy_energy(gauges)]
    for _ in range(max_iters):
        prev_e = energies[-1]
        for v in range(graph.n_nodes):
            m_v = np.zeros((graph.d, graph.d), dtype=np.float64)
            for u, eidx, direction, w in adj[v]:
                m_v += w * (graph.transport(eidx, -direction) @ gauges[u])
            if np.linalg.norm(m_v, ord="fro") > 1e-14:
                gauges[v] = polar_orthogonal(m_v)
        cur_e = graph.edge_discrepancy_energy(gauges)
        energies.append(cur_e)
        if abs(prev_e - cur_e) <= tol * max(1.0, prev_e):
            break
    return {"gauges": gauges, "energies": energies}


@dataclass
class LiftedGaugeGraph:
    """Result of Perelman orthogonal fiber-lift surgery R^d -> R^{d+k}."""

    n_base_nodes: int
    n_cap_nodes: int
    n_nodes: int
    d_base: int
    k_lift: int
    d_lifted: int
    edges: list[tuple[int, int]]
    weights: list[float]
    transports: list[np.ndarray]
    node_gauges: list[np.ndarray]
    cut_edge_indices: list[int]
    cap_keys: dict[tuple[int, int], int]
    q_inv: np.ndarray
    q_frust: np.ndarray
    base_gauges: list[np.ndarray]
    neck_holonomies: dict[int, np.ndarray]
    original_edge_map: list[tuple[int, bool]]
    singular_values: list[float]

    def max_cycle_holonomy(self) -> float:
        lg = GaugeGraph(self.n_nodes, self.d_lifted, self.edges, self.weights, self.transports)
        _, _, cycles = lg.fundamental_cycles()
        return max((c["phi"] for c in cycles), default=0.0)

    def recover_original_transport(self, orig_edge_idx: int) -> np.ndarray:
        lifted_idx, is_neck = self.original_edge_map[orig_edge_idx]
        u_tilde = self.transports[lifted_idx]
        d, k = self.d_base, self.k_lift
        if not is_neck or k == 0:
            return u_tilde[:d, :d].copy()
        u_orig, v_cap = self.edges[lifted_idx]
        inv_map = {cid: v for (v, _), cid in self.cap_keys.items()}
        v_orig = inv_map[v_cap]
        g_u = self.base_gauges[u_orig]
        g_v = self.base_gauges[v_orig]
        dv_l = np.eye(d + k, dtype=np.float64)
        dv_l[:d, :d] = g_v.T
        du_r = np.eye(d + k, dtype=np.float64)
        du_r[:d, :d] = g_u
        core = dv_l @ u_tilde @ du_r
        h_bar = core[d : d + k, :d] @ self.q_frust
        h_rec = self.q_inv @ self.q_inv.T + self.q_frust @ h_bar @ self.q_frust.T
        return g_v @ h_rec @ g_u.T

    def verify_orthogonality_error(self) -> float:
        if not self.transports:
            return 0.0
        eye = np.eye(self.d_lifted, dtype=np.float64)
        return max(float(np.linalg.norm(t.T @ t - eye, ord="fro")) for t in self.transports)

    def is_connected(self) -> bool:
        if self.n_nodes <= 1:
            return True
        adj: list[list[int]] = [[] for _ in range(self.n_nodes)]
        for u, v in self.edges:
            adj[u].append(v)
            adj[v].append(u)
        seen = {0}
        stack = [0]
        while stack:
            u = stack.pop()
            for w in adj[u]:
                if w not in seen:
                    seen.add(w)
                    stack.append(w)
        return len(seen) == self.n_nodes


def _match_or_allocate_cap(
    cap_reps: dict[int, list[tuple[np.ndarray, int, int]]],
    cap_keys: dict[tuple[int, int], int],
    v: int,
    h_mat: np.ndarray,
    n_base_nodes: int,
    match_tol: float,
) -> tuple[int, bool]:
    reps = cap_reps.setdefault(v, [])
    for rep_h, _, cap_id in reps:
        if float(np.linalg.norm(h_mat - rep_h, ord="fro")) <= match_tol:
            return cap_id, False
    rep_idx = len(reps)
    cap_id = n_base_nodes + len(cap_keys)
    reps.append((h_mat.copy(), rep_idx, cap_id))
    cap_keys[(v, rep_idx)] = cap_id
    return cap_id, True


def _edge_disjoint_landauer_lb(frustrated_cycles: Sequence[dict[str, Any]]) -> tuple[float, float, int]:
    if not frustrated_cycles:
        return 0.0, 0.0, 0
    max_single = max(float(c["bounds"]["bits_erased_min"]) for c in frustrated_cycles)
    used_edges: set[int] = set()
    total = 0.0
    count = 0
    for cyc in sorted(
        frustrated_cycles,
        key=lambda c: float(c["bounds"]["bits_erased_min"]),
        reverse=True,
    ):
        c_edges = set(cyc["cycle_edges"])
        if c_edges.isdisjoint(used_edges):
            used_edges |= c_edges
            total += float(cyc["bounds"]["bits_erased_min"])
            count += 1
    return total, max_single, count


def _minimal_frustrated_basis(
    neck_holonomies: dict[int, np.ndarray],
    d: int,
    tol: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray, list[float]]:
    if not neck_holonomies:
        return np.eye(d, dtype=np.float64), np.zeros((d, 0), dtype=np.float64), []
    eye = np.eye(d, dtype=np.float64)
    stacked = np.hstack([h_mat - eye for h_mat in neck_holonomies.values()])
    u, svals, _ = np.linalg.svd(stacked, full_matrices=True)
    sv_tol = tol / max(math.sqrt(d), 1.0)
    if svals.size > 0 and svals[0] > 0.0:
        sv_tol = min(sv_tol, 0.5 * float(svals[0]))
    k = int(np.sum(svals > sv_tol))
    return u[:, k:], u[:, :k], [float(s) for s in svals[:k]]


def _build_lift_operator(q_inv: np.ndarray, q_frust: np.ndarray, h_mat: np.ndarray) -> np.ndarray:
    d = q_inv.shape[0]
    k = q_frust.shape[1]
    d_inv = q_inv.shape[1]
    h_bar = q_frust.T @ h_mat @ q_frust
    s_core = np.zeros((d + k, d + k), dtype=np.float64)
    if d_inv > 0:
        s_core[:d_inv, :d_inv] = np.eye(d_inv, dtype=np.float64)
    if k > 0:
        s_core[d_inv:d, d : d + k] = np.eye(k, dtype=np.float64)
        s_core[d : d + k, d_inv:d] = h_bar
    b_mat = np.eye(d + k, dtype=np.float64)
    b_mat[:d, :d] = np.hstack([q_inv, q_frust])
    return b_mat @ s_core @ b_mat.T


def perelman_surgery(graph: GaugeGraph, tol: float = 1e-6) -> dict[str, Any]:
    """Execute Ricci-Gauge flow and orthogonal Perelman dimension-lift surgery."""
    if not isinstance(tol, (int, float)) or not math.isfinite(tol) or tol <= 0.0:
        raise ValueError(f"tol must be finite and > 0, got {tol!r}")
    flow = gauge_alignment_flow(graph)
    aligned = graph.apply_gauge(flow["gauges"])
    kappa_f = graph.forman_ricci_curvatures()
    eye = np.eye(graph.d, dtype=np.float64)
    edge_res = np.array(
        [float(np.linalg.norm(u_mat - eye, ord="fro")) for u_mat in aligned.transports],
        dtype=np.float64,
    )
    weights_arr = np.array(graph.weights, dtype=np.float64)
    k_span = max(float(np.std(kappa_f)), 1.0)
    priority = weights_arr * (1.0 - 2.0 * edge_res) + (kappa_f / k_span)
    _, gauges, cycles = graph.fundamental_cycles(edge_priority=priority)
    frustrated_cycles = [c for c in cycles if c["phi"] > tol]

    cut_indices = sorted(c["chord_idx"] for c in frustrated_cycles)
    cut_set = set(cut_indices)
    neck_holonomies = {c["chord_idx"]: c["holonomy_matrix"] for c in frustrated_cycles}
    q_inv, q_frust, svals = _minimal_frustrated_basis(neck_holonomies, graph.d, tol=tol)
    k = q_frust.shape[1]
    d = graph.d
    d_lifted = d + k

    node_gauges: list[np.ndarray] = []
    for g_v in gauges:
        gv_lift = np.eye(d_lifted, dtype=np.float64)
        gv_lift[:d, :d] = g_v
        node_gauges.append(gv_lift)

    match_tol = max(float(tol) * 0.1, 1e-13)
    cap_reps: dict[int, list[tuple[np.ndarray, int, int]]] = {}
    cap_keys: dict[tuple[int, int], int] = {}
    edge_cap_id: dict[int, int] = {}
    for eidx in cut_indices:
        _, v = graph.edges[eidx]
        h_mat = neck_holonomies[eidx]
        s_op = _build_lift_operator(q_inv, q_frust, h_mat)
        cap_id, is_new = _match_or_allocate_cap(cap_reps, cap_keys, v, h_mat, graph.n_nodes, match_tol)
        edge_cap_id[eidx] = cap_id
        if is_new:
            node_gauges.append(node_gauges[v] @ s_op)

    new_edges: list[tuple[int, int]] = []
    new_weights: list[float] = []
    new_transports: list[np.ndarray] = []
    edge_map: list[tuple[int, bool]] = []
    for eidx, ((u, v), w, u_mat) in enumerate(zip(graph.edges, graph.weights, graph.transports)):
        if eidx not in cut_set:
            u_lift = np.eye(d_lifted, dtype=np.float64)
            u_lift[:d, :d] = u_mat
            edge_map.append((len(new_edges), False))
            new_edges.append((u, v))
            new_weights.append(w)
            new_transports.append(u_lift)
        else:
            cap_id = edge_cap_id[eidx]
            u_tilde = node_gauges[cap_id] @ node_gauges[u].T
            edge_map.append((len(new_edges), True))
            new_edges.append((u, cap_id))
            new_weights.append(w)
            new_transports.append(u_tilde)

    lifted = LiftedGaugeGraph(
        n_base_nodes=graph.n_nodes,
        n_cap_nodes=len(cap_keys),
        n_nodes=graph.n_nodes + len(cap_keys),
        d_base=d,
        k_lift=k,
        d_lifted=d_lifted,
        edges=new_edges,
        weights=new_weights,
        transports=new_transports,
        node_gauges=node_gauges,
        cut_edge_indices=cut_indices,
        cap_keys=dict(cap_keys),
        q_inv=q_inv,
        q_frust=q_frust,
        base_gauges=gauges,
        neck_holonomies=neck_holonomies,
        original_edge_map=edge_map,
        singular_values=svals,
    )

    rec_errors = [
        float(np.linalg.norm(graph.transports[i] - lifted.recover_original_transport(i), ord="fro"))
        for i in range(len(graph.edges))
    ]
    landauer_lb, landauer_max_single, n_disjoint = _edge_disjoint_landauer_lb(frustrated_cycles)
    return {
        "lifted_graph": lifted,
        "pre_max_phi": max((c["phi"] for c in frustrated_cycles), default=0.0),
        "pre_frustrated_cycles": len(frustrated_cycles),
        "post_max_phi": lifted.max_cycle_holonomy(),
        "max_recovery_error": max(rec_errors, default=0.0),
        "edges_preserved_frac": 1.0,
        "bits_erased": 0.0,
        "landauer_bits_avoided_lb": landauer_lb,
        "landauer_bits_avoided_max_single": landauer_max_single,
        "landauer_disjoint_cycles": n_disjoint,
        "k_lift": k,
        "d_base": d,
        "d_lifted": d_lifted,
        "n_cap_nodes": len(cap_keys),
        "cut_edge_indices": cut_indices,
        "orthogonality_error": lifted.verify_orthogonality_error(),
        "is_connected": lifted.is_connected(),
    }


def baseline_naive_flat_averaging(graph: GaugeGraph) -> dict[str, Any]:
    """Flatten graph onto best Procrustes gauge, quantifying Landauer erasure bits lost."""
    flow = gauge_alignment_flow(graph)
    gauges = flow["gauges"]
    flat_t = [gauges[v] @ gauges[u].T for u, v in graph.edges]
    weighted_frob_sq = 0.0
    for u_orig, u_flat, w in zip(graph.transports, flat_t, graph.weights):
        weighted_frob_sq += w * float(np.linalg.norm(u_orig - u_flat, ord="fro") ** 2)
    return {"bits_erased": 0.5 * weighted_frob_sq / math.log(2.0)}


def _rot_2plane(dim: int, p0: int, p1: int, theta: float) -> np.ndarray:
    mat = np.eye(dim, dtype=np.float64)
    c, s = math.cos(theta), math.sin(theta)
    mat[p0, p0] = c
    mat[p0, p1] = -s
    mat[p1, p0] = s
    mat[p1, p1] = c
    return mat


def curvature_surgery(
    graph_or_conflicts: GaugeGraph | Sequence[dict[str, Any]],
    *,
    d: int = 4,
    tol: float = 1e-6,
    max_conflicts: int = 6,
) -> dict[str, Any]:
    """Detect cyclic Wilson holonomy frustration and lift conflicts orthogonally with 0 bits erased."""
    scope_lifts: list[dict[str, Any]] = []
    if isinstance(graph_or_conflicts, GaugeGraph):
        graph = graph_or_conflicts
    else:
        conflicts = list(graph_or_conflicts)[:max_conflicts]
        if not conflicts:
            return {
                "n_conflicts": 0,
                "n_frustrated_cycles": 0,
                "pre_max_phi": 0.0,
                "post_max_phi": 0.0,
                "k_lift": 0,
                "d_base": d,
                "d_lifted": d,
                "n_cap_nodes": 0,
                "bits_erased": 0.0,
                "naive_bits_erased": 0.0,
                "landauer_bits_avoided_lb": 0.0,
                "max_recovery_error": 0.0,
                "orthogonality_error": 0.0,
                "is_connected": True,
                "scope_lifts": [],
            }
        n_nodes = 1 + 2 * len(conflicts)
        edges: list[tuple[int, int]] = []
        weights: list[float] = []
        transports: list[np.ndarray] = []
        for idx, cp in enumerate(conflicts):
            a = 1 + 2 * idx
            b = 2 + 2 * idx
            theta = float(cp.get("angle_rad", math.pi * 0.5))
            p0 = (idx * 2) % d
            p1 = (p0 + 1) % d
            edges.extend([(0, a), (0, b), (a, b)])
            weights.extend([1.0, 1.0, 1.0])
            transports.extend([
                _rot_2plane(d, p0, p1, theta * 0.5),
                _rot_2plane(d, p0, p1, -theta * 0.5),
                np.eye(d),
            ])
            scope_lifts.append(
                {
                    "subject": str(cp.get("subject", f"conflict_{idx}")),
                    "kind": str(cp.get("kind", "polarity_reversal")),
                    "pin_a": str(cp.get("pin_a", "")),
                    "pin_b": str(cp.get("pin_b", "")),
                    "scope_a": f"scope_{idx}_a",
                    "scope_b": f"scope_{idx}_b",
                    "angle_rad": round(theta, 4),
                    "lifted_plane": [p0, p1],
                }
            )
        graph = GaugeGraph(n_nodes=n_nodes, d=d, edges=edges, weights=weights, transports=transports)

    res = perelman_surgery(graph, tol=tol)
    naive = baseline_naive_flat_averaging(graph)
    return {
        "n_conflicts": len(scope_lifts) if scope_lifts else int(res["pre_frustrated_cycles"]),
        "n_frustrated_cycles": int(res["pre_frustrated_cycles"]),
        "pre_max_phi": round(float(res["pre_max_phi"]), 6),
        "post_max_phi": round(float(res["post_max_phi"]), 10),
        "k_lift": int(res["k_lift"]),
        "d_base": int(res["d_base"]),
        "d_lifted": int(res["d_lifted"]),
        "n_cap_nodes": int(res["n_cap_nodes"]),
        "bits_erased": round(float(res["bits_erased"]), 10),
        "naive_bits_erased": round(float(naive["bits_erased"]), 6),
        "landauer_bits_avoided_lb": round(float(res["landauer_bits_avoided_lb"]), 6),
        "max_recovery_error": float(f"{res['max_recovery_error']:.3e}"),
        "orthogonality_error": float(f"{res['orthogonality_error']:.3e}"),
        "is_connected": bool(res["is_connected"]),
        "scope_lifts": scope_lifts,
    }


# ===========================================================================
# Mechanism 6: HomologicalSeal (HoloCode)
# ===========================================================================


def gf2_rref(matrix: np.ndarray) -> tuple[np.ndarray, list[int]]:
    mat = (np.asarray(matrix, dtype=np.uint8) & 1).copy()
    if mat.size == 0:
        return mat, []
    rows, cols = mat.shape
    pivots: list[int] = []
    r = 0
    for c in range(cols):
        if r >= rows:
            break
        ones = np.flatnonzero(mat[r:, c])
        if ones.size == 0:
            continue
        piv = r + int(ones[0])
        if piv != r:
            mat[[r, piv]] = mat[[piv, r]]
        col_mask = mat[:, c].astype(bool)
        col_mask[r] = False
        if np.any(col_mask):
            mat[col_mask] ^= mat[r]
        pivots.append(c)
        r += 1
    return mat, pivots


def gf2_rank(matrix: np.ndarray) -> int:
    if matrix.size == 0:
        return 0
    _, pivots = gf2_rref(matrix)
    return len(pivots)


def gf2_rowspace(matrix: np.ndarray) -> np.ndarray:
    if matrix.size == 0:
        return np.zeros((0, matrix.shape[1]), dtype=np.uint8)
    rref, pivots = gf2_rref(matrix)
    return rref[: len(pivots)].copy() if pivots else np.zeros((0, matrix.shape[1]), dtype=np.uint8)


def gf2_nullspace(matrix: np.ndarray) -> np.ndarray:
    cols = matrix.shape[1]
    if matrix.shape[0] == 0:
        return np.eye(cols, dtype=np.uint8)
    rref, pivots = gf2_rref(matrix)
    piv_set = set(pivots)
    free_cols = [c for c in range(cols) if c not in piv_set]
    if not free_cols:
        return np.zeros((0, cols), dtype=np.uint8)
    basis = np.zeros((len(free_cols), cols), dtype=np.uint8)
    for i, fc in enumerate(free_cols):
        basis[i, fc] = 1
        for row_idx, pc in enumerate(pivots):
            if rref[row_idx, fc]:
                basis[i, pc] = 1
    return basis


def gf2_solve(a_mat: np.ndarray, b_mat: np.ndarray) -> tuple[bool, np.ndarray | None]:
    a_u8 = np.asarray(a_mat, dtype=np.uint8) & 1
    b_u8 = np.asarray(b_mat, dtype=np.uint8) & 1
    _, n = a_u8.shape
    aug = np.hstack([a_u8, b_u8])
    rref, pivots = gf2_rref(aug)
    if any(p >= n for p in pivots):
        return False, None
    x_out = np.zeros((n, b_u8.shape[1]), dtype=np.uint8)
    for row_idx, pc in enumerate(pivots):
        x_out[pc] = rref[row_idx, n:]
    return True, x_out


def cyclic_bidiagonal_matrix(length: int) -> np.ndarray:
    h_mat = np.zeros((length, length), dtype=np.uint8)
    for i in range(length):
        h_mat[i, i] = 1
        h_mat[i, (i + 1) % length] = 1
    return h_mat


def hamming_7_4_3_matrix() -> np.ndarray:
    return np.array(
        [
            [1, 0, 1, 0, 1, 0, 1],
            [0, 1, 1, 0, 0, 1, 1],
            [0, 0, 0, 1, 1, 1, 1],
        ],
        dtype=np.uint8,
    )


def _validate_erased_indices(erased_phys: np.ndarray, n: int) -> np.ndarray:
    arr = np.asarray(erased_phys)
    if arr.size == 0:
        return np.zeros((0,), dtype=np.int64)
    if arr.ndim != 1:
        raise ValueError(f"erased_phys must be 1D, got shape {arr.shape}")
    if np.issubdtype(arr.dtype, np.floating):
        if not np.all(np.isfinite(arr)) or not np.all(arr == np.floor(arr)):
            raise ValueError("erased_phys must contain finite integer indices")
    elif not (np.issubdtype(arr.dtype, np.integer) or arr.dtype == np.bool_):
        raise ValueError(f"Unsupported erased_phys dtype: {arr.dtype}")
    if arr.dtype == np.bool_:
        if arr.size != n:
            raise ValueError(f"Boolean mask length {arr.size} != n={n}")
        return np.flatnonzero(arr).astype(np.int64)
    idx = arr.astype(np.int64)
    if np.any(idx < 0) or np.any(idx >= n):
        raise ValueError(f"erased_phys index out of bounds [0, {n - 1}]")
    return np.unique(idx)


@dataclass
class HoloCodeComplex:
    """GF(2) Tillich-Zemor HGP homological complex (HC-02/03/05 hardened)."""

    name: str
    d1: np.ndarray
    d2: np.ndarray
    n: int
    k: int
    ker_d1_dim: int
    im_d2_dim: int
    boundary_basis: np.ndarray
    logical_cycles: np.ndarray
    logical_cocycles: np.ndarray
    perm: np.ndarray
    inv_perm: np.ndarray
    d1_phys: np.ndarray
    lco_phys: np.ndarray
    logical_phys: np.ndarray
    boundary_phys: np.ndarray

    def encode(self, message_bits: np.ndarray, rng: np.random.Generator | None = None) -> np.ndarray:
        u = (np.asarray(message_bits, dtype=np.uint8) & 1).reshape(self.k)
        x = (u @ self.logical_phys) & 1
        if rng is not None and self.im_d2_dim > 0:
            w = rng.integers(0, 2, size=self.im_d2_dim, dtype=np.uint8)
            x = x ^ ((w @ self.boundary_phys) & 1)
        return x

    def fast_check_recoverable(self, erased_phys: np.ndarray) -> bool:
        erased = _validate_erased_indices(erased_phys, self.n)
        if erased.size == 0:
            return True
        if erased.size == self.n:
            return False
        d1_e = self.d1_phys[:, erased]
        r_d1 = gf2_rank(d1_e)
        if r_d1 == erased.size:
            return True
        return gf2_rank(np.vstack([d1_e, self.lco_phys[:, erased]])) == r_d1

    def decode(
        self, codeword_phys: np.ndarray, erased_phys: np.ndarray
    ) -> tuple[bool, np.ndarray | None]:
        """Exact syndrome-verified homological erasure decoder (checks syndrome even on empty E)."""
        erased = _validate_erased_indices(erased_phys, self.n)
        cw = np.asarray(codeword_phys)
        if cw.shape != (self.n,):
            raise ValueError(f"codeword_phys must have shape ({self.n},), got {cw.shape}")
        mask = np.ones(self.n, dtype=bool)
        if erased.size > 0:
            mask[erased] = False
        surv = np.flatnonzero(mask)
        if surv.size > 0 and not np.all((cw[surv] == 0) | (cw[surv] == 1)):
            raise ValueError("Surviving codeword_phys entries must be binary (0 or 1)")
        cw_u8 = np.zeros(self.n, dtype=np.uint8)
        if surv.size > 0:
            cw_u8[surv] = cw[surv].astype(np.uint8)
        if erased.size == 0:
            if np.any((self.d1_phys @ cw_u8) & 1):
                return False, None
            return True, (self.lco_phys @ cw_u8) & 1
        if not self.fast_check_recoverable(erased):
            return False, None
        rhs = (self.d1_phys[:, surv] @ cw_u8[surv]) & 1
        ok, x_e = gf2_solve(self.d1_phys[:, erased], rhs[:, None])
        if not ok or x_e is None:
            return False, None
        recon = cw_u8.copy()
        recon[erased] = x_e[:, 0]
        if np.any((self.d1_phys @ recon) & 1):
            return False, None
        return True, (self.lco_phys @ recon) & 1

    def syndrome(self, codeword_phys: np.ndarray) -> np.ndarray:
        cw = (np.asarray(codeword_phys, dtype=np.uint8) & 1).reshape(self.n)
        return (self.d1_phys @ cw) & 1

    def recoverable_logical_count(self, erased_phys: np.ndarray) -> int:
        erased = _validate_erased_indices(erased_phys, self.n)
        if erased.size == 0:
            return self.k
        if erased.size == self.n:
            return 0
        d1_e = self.d1_phys[:, erased]
        r_base = gf2_rank(d1_e)
        if r_base == erased.size:
            return self.k
        lco_e = self.lco_phys[:, erased]
        base = gf2_rowspace(d1_e)
        return sum(1 for i in range(self.k) if gf2_rank(np.vstack([base, lco_e[i : i + 1]])) == r_base)

    def min_homological_distance_exact(self, max_weight: int = 4) -> int | None:
        for w in range(1, min(max_weight, self.n) + 1):
            for idxs in combinations(range(self.n), w):
                if not self.fast_check_recoverable(np.array(idxs, dtype=np.int64)):
                    return w
        return None


def build_hgp_complex(
    h1: np.ndarray,
    h2: np.ndarray,
    name: str = "hgp",
    interleaver: str = "fibonacci",
) -> HoloCodeComplex:
    """Construct Tillich-Zemor Hypergraph Product complex C_2 -> C_1 -> C_0 over GF(2)."""
    a = np.asarray(h1, dtype=np.uint8) & 1
    b = np.asarray(h2, dtype=np.uint8) & 1
    r1, n1 = a.shape
    r2, n2 = b.shape
    d1 = np.hstack([np.kron(a, np.eye(n2, dtype=np.uint8)), np.kron(np.eye(r1, dtype=np.uint8), b.T)]) & 1
    d2 = np.vstack([np.kron(np.eye(n1, dtype=np.uint8), b.T), np.kron(a, np.eye(r2, dtype=np.uint8))]) & 1
    n = d1.shape[1]
    if np.any((d1.astype(np.int64) @ d2.astype(np.int64)) % 2):
        raise RuntimeError("Chain complex invariant d1 @ d2 == 0 violated")

    ker_d1 = gf2_nullspace(d1)
    boundary_basis = gf2_rowspace(d2.T)
    ker_dim, im_dim = ker_d1.shape[0], boundary_basis.shape[0]
    k = ker_dim - im_dim

    current = boundary_basis.copy()
    cur_rank = im_dim
    logical_rows: list[np.ndarray] = []
    for row in ker_d1:
        cand = np.vstack([current, row[None, :]]) if current.shape[0] > 0 else row[None, :]
        new_rank = gf2_rank(cand)
        if new_rank > cur_rank:
            logical_rows.append(row.copy())
            current = cand
            cur_rank = new_rank
            if len(logical_rows) == k:
                break
    logical_cycles = np.vstack(logical_rows) if k > 0 else np.zeros((0, n), dtype=np.uint8)
    m_mat = np.vstack([boundary_basis, logical_cycles]) if im_dim > 0 else logical_cycles
    rhs = np.vstack([np.zeros((im_dim, k), dtype=np.uint8), np.eye(k, dtype=np.uint8)])
    ok, x_mat = gf2_solve(m_mat, rhs)
    if not ok or x_mat is None:
        raise RuntimeError("Failed to solve biorthogonal cocycle basis")
    logical_cocycles = x_mat.T.copy()

    perm = fibonacci_interleaver(n) if interleaver == "fibonacci" else np.arange(n, dtype=np.int64)
    return HoloCodeComplex(
        name=name,
        d1=d1,
        d2=d2,
        n=n,
        k=k,
        ker_d1_dim=ker_dim,
        im_d2_dim=im_dim,
        boundary_basis=boundary_basis,
        logical_cycles=logical_cycles,
        logical_cocycles=logical_cocycles,
        perm=perm,
        inv_perm=invert_perm(perm),
        d1_phys=d1[:, perm],
        lco_phys=logical_cocycles[:, perm],
        logical_phys=logical_cycles[:, perm],
        boundary_phys=boundary_basis[:, perm],
    )


def build_toric_holocode(length: int = 5, interleaver: str = "fibonacci") -> HoloCodeComplex:
    c = cyclic_bidiagonal_matrix(length)
    return build_hgp_complex(c, c, name=f"toric_L{length}_{interleaver}", interleaver=interleaver)


@dataclass
class UltrametricTier:
    tier_id: int
    label: str
    code: HoloCodeComplex
    global_slots: np.ndarray


class ParisiUltrametricHoloCode:
    """3-tier Parisi ultrametric nested homological code (T0 Toric L=5, T1 HGP 7x7, T2 HGP 4x4)."""

    def __init__(self, interleaver: str = "fibonacci") -> None:
        t0 = build_toric_holocode(5, interleaver="periodic")
        h7 = hamming_7_4_3_matrix()
        t1 = build_hgp_complex(h7, h7, name="hgp_hamming_mid", interleaver="periodic")
        p4 = np.array([[1, 1, 1, 1]], dtype=np.uint8)
        t2 = build_hgp_complex(p4, p4, name="hgp_parity_leaf", interleaver="periodic")
        self.codes = [t0, t1, t2]
        self.total_n = sum(c.n for c in self.codes)
        self.total_k = sum(c.k for c in self.codes)
        self.global_perm = (
            fibonacci_interleaver(self.total_n)
            if interleaver == "fibonacci"
            else np.arange(self.total_n, dtype=np.int64)
        )
        self.inv_global_perm = invert_perm(self.global_perm)
        self.tiers: list[UltrametricTier] = []
        offset = 0
        labels = ["T0_core_identity", "T1_constraints", "T2_leaf_details"]
        for tid, code in enumerate(self.codes):
            local_range = np.arange(offset, offset + code.n, dtype=np.int64)
            self.tiers.append(UltrametricTier(tid, labels[tid], code, self.inv_global_perm[local_range]))
            offset += code.n
        self.invariant_tier: list[int] = []
        for t in self.tiers:
            self.invariant_tier.extend([t.tier_id] * t.code.k)

    def ultrametric_distance(self, inv_i: int, inv_j: int) -> float:
        if inv_i == inv_j:
            return 0.0
        ti, tj = self.invariant_tier[inv_i], self.invariant_tier[inv_j]
        if ti == tj:
            return 0.25
        return 1.0 if (ti == 0) != (tj == 0) else 0.5


class ContinuousHoloCode:
    """Continuous Parseval tight-frame homological code over real embeddings R^{k x m}."""

    def __init__(self, h1_real: np.ndarray, h2_real: np.ndarray, interleaver: str = "fibonacci") -> None:
        a = np.asarray(h1_real, dtype=np.float64)
        b = np.asarray(h2_real, dtype=np.float64)
        r1, n1 = a.shape
        r2, n2 = b.shape
        self.d1 = np.hstack([np.kron(a, np.eye(n2)), np.kron(np.eye(r1), b.T)])
        self.d2 = np.vstack([np.kron(np.eye(n1), b.T), -np.kron(a, np.eye(r2))])
        if float(np.max(np.abs(self.d1 @ self.d2))) >= 1e-12:
            raise RuntimeError("Real chain complex d1 @ d2 == 0 violated")
        self.n = self.d1.shape[1]
        lap = self.d1.T @ self.d1 + self.d2 @ self.d2.T
        eigvals, eigvecs = np.linalg.eigh(lap)
        tol = 1e-9 * max(1.0, float(np.max(eigvals)))
        self.Q = eigvecs[:, eigvals <= tol].copy()
        self.k = self.Q.shape[1]
        self.perm = (
            fibonacci_interleaver(self.n)
            if interleaver == "fibonacci"
            else np.arange(self.n, dtype=np.int64)
        )
        self.inv_perm = invert_perm(self.perm)
        self.Q_phys = self.Q[self.perm, :]

    def verify(self) -> dict[str, Any]:
        parity_sparsity = float(np.mean(np.abs(self.d1) > 1e-12))
        return {
            "n": self.n,
            "k": self.k,
            "parity_density": round(parity_sparsity, 4),
            "parseval_orth_err": float(np.max(np.abs(self.Q.T @ self.Q - np.eye(self.k)))),
        }

    def encode(self, u_mat: np.ndarray) -> np.ndarray:
        arr = np.asarray(u_mat, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] != self.k:
            raise ValueError(f"Expected shape ({self.k}, m), got {arr.shape}")
        if not np.all(np.isfinite(arr)):
            raise ValueError("Input embeddings contain NaN or Inf")
        return self.Q_phys @ arr

    def decode(
        self, x_phys: np.ndarray, erased_phys: np.ndarray, rcond: float = 1e-8
    ) -> tuple[np.ndarray, int, float]:
        x_arr = np.asarray(x_phys, dtype=np.float64)
        if x_arr.ndim != 2 or x_arr.shape[0] != self.n:
            raise ValueError(f"Expected shape ({self.n}, m), got {x_arr.shape}")
        erased = _validate_erased_indices(erased_phys, self.n)
        mask = np.ones(self.n, dtype=bool)
        if erased.size > 0:
            mask[erased] = False
        surv = np.flatnonzero(mask)
        if surv.size == 0:
            raise ValueError("All physical slots erased")
        q_s = self.Q_phys[surv, :]
        x_s = x_arr[surv, :]
        if not np.all(np.isfinite(x_s)):
            raise ValueError("Surviving entries contain NaN or Inf")
        svals = np.linalg.svd(q_s, compute_uv=False)
        eff_rank = int(np.sum(svals > rcond * max(1.0, float(svals[0]) if svals.size else 1.0)))
        cond = float(svals[0] / svals[-1]) if (svals.size == self.k and svals[-1] > 1e-12) else float("inf")
        u_hat, _, _, _ = np.linalg.lstsq(q_s, x_s, rcond=rcond)
        return u_hat, eff_rank, cond


class HomologicalSeal:
    """Unified Parisi 3-tier discrete + continuous Parseval homological encoder/decoder."""

    def __init__(self, interleaver: str = "fibonacci") -> None:
        self.um = ParisiUltrametricHoloCode(interleaver=interleaver)
        self.toric_t0 = build_toric_holocode(5, interleaver=interleaver)
        h7 = hamming_7_4_3_matrix()
        self.cont_hgp = ContinuousHoloCode(
            h7.astype(np.float64), h7.astype(np.float64), interleaver=interleaver
        )
        self.t1_code = self.um.tiers[1].code
        self.t2_code = self.um.tiers[2].code
        self.t0_planes = 8  # 8 Toric L=5 planes -> 16 logical T0 bits
        self.t1_planes = 4  # 4 HGP Hamming planes -> 16 T1 x 4-bit tags
        self.t2_planes = 2  # 2 HGP Parity planes -> 9 T2 x 2-bit tags

    def encode_plane_group(
        self, code: HoloCodeComplex, msg_bits_per_plane: list[np.ndarray]
    ) -> tuple[bytes, bytes]:
        """Encode parallel binary planes into packed physical bytes and syndrome checksum."""
        encoded_planes = [code.encode(bits) for bits in msg_bits_per_plane]
        n = code.n
        out = bytearray(n)
        syn_bits: list[int] = []
        for p, arr in enumerate(encoded_planes):
            mask = 1 << p
            for s in range(n):
                if int(arr[s]) & 1:
                    out[s] |= mask
            syn_bits.append(int(np.sum(code.syndrome(arr))))
        return bytes(out), bytes(syn_bits)

    def decode_plane_group(
        self,
        code: HoloCodeComplex,
        packed_phys: bytes,
        n_planes: int,
        erased_phys: np.ndarray,
    ) -> tuple[list[np.ndarray | None], list[bool], int]:
        """Decode parallel binary planes with strict syndrome enforcement even on empty erasures."""
        if len(packed_phys) != code.n:
            raise ValueError(f"Expected {code.n} packed bytes, got {len(packed_phys)}")
        decoded: list[np.ndarray | None] = []
        oks: list[bool] = []
        violations = 0
        for p in range(n_planes):
            mask = 1 << p
            arr = np.array([(packed_phys[s] & mask) >> p for s in range(code.n)], dtype=np.uint8)
            ok, msg = code.decode(arr, erased_phys)
            oks.append(ok)
            decoded.append(msg)
            if not ok:
                violations += 1
        return decoded, oks, violations
