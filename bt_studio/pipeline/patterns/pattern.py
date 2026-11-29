#! /usr/bin/env python3

import logging
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import polars as pl

from .astc import get_candidate_motifs, prepare_curves
from .fsm import evaluate_and_build_fsm, positive_pool_mask, prepare_fsm_base_df
from bt_studio.utils.io import collect_lazy_safe
from bt_studio.utils.math_func import resolve_search_hyperparams

logger = logging.getLogger(__name__)


def _select_positive_motif_curves(
    curves_2d: np.ndarray,
    base_df: pl.DataFrame,
    m: int,
    common_config: dict,
) -> np.ndarray:
    """Select training curves from directional T+1 outperformers (with T+1 intraday continuation guard)."""
    topk = max(1, int(common_config.get("topk", 5)))
    max_curves = max(m + 1, topk * 30)

    raw_traj = base_df["raw_trajectory"].fill_null(np.nan).to_numpy()
    mom_traj = (
        base_df["momentum_trajectory"].fill_null(0.0).to_numpy()
        if "momentum_trajectory" in base_df.columns
        else np.zeros_like(raw_traj)
    )

    sign = -1.0 if common_config.get("alternative", "greater") == "less" else 1.0
    dir_raw = sign * raw_traj
    dir_mom = sign * mom_traj

    # A-share T+1 continuation filter: require cross-sectional top quantile, positive holding return,
    # and non-negative T+1 open-to-exit continuation (with graceful fallback on tiny samples).
    base_pos_mask = positive_pool_mask(base_df, common_config)
    pos_idx = np.empty(0, dtype=np.int64)
    for tier_idx, tier_mask in enumerate((base_pos_mask & (dir_mom >= 0.0), base_pos_mask, np.isfinite(dir_raw))):
        pos_idx = np.flatnonzero(tier_mask)
        if len(pos_idx) > m:
            if tier_idx > 0:
                logger.debug("[pattern] Positive pool relaxed to tier %d (n=%d, m=%d)", tier_idx, len(pos_idx), m)
            break
    if len(pos_idx) == 0:
        return curves_2d[:max_curves]

    if len(pos_idx) > max_curves:
        top_order = np.argsort(-dir_raw[pos_idx], kind="stable")[:max_curves]
        pos_idx = np.sort(pos_idx[top_order])

    return curves_2d[pos_idx]


def discover_motifs(
    panel_df: pl.DataFrame,
    downsample: int,
    m: int,
    common_config: dict,
) -> Tuple[Optional[np.ndarray], Optional[pl.DataFrame], List[np.ndarray]]:
    panel_df = panel_df.sort(["day", "sid"]).filter(pl.col("lag_0").is_not_null())
    curves_2d = prepare_curves(panel_df, {"downsample": downsample, "m": m}, common_config)
    base_df = prepare_fsm_base_df(panel_df, common_config)
    if base_df is None:
        return curves_2d, None, []
    pos_curves = _select_positive_motif_curves(curves_2d, base_df, m, common_config)
    motifs = get_candidate_motifs(pos_curves, {"m": m}, common_config)
    return curves_2d, base_df, motifs


def evaluate_motifs(
    motifs: List[np.ndarray],
    curves_2d: np.ndarray,
    base_df: pl.DataFrame,
    local_tune_cfg: dict,
    common_config: dict,
) -> Dict[str, Any]:
    best_result: Optional[Dict[str, Any]] = None
    highest_score: float = -500.0
    fail_reasons: Counter = Counter()

    for motif in motifs:
        result = evaluate_and_build_fsm(
            panel_df=base_df,
            curves_2d=curves_2d,
            motif=motif,
            tune_config=local_tune_cfg,
            common_config=common_config,
        )
        if result.get("status") == "success" and result.get("metrics_score", -500.0) > highest_score:
            highest_score = result["metrics_score"]
            best_result = result
        else:
            fail_reasons[str(result.get("reason", "unknown"))[:90]] += 1

    if best_result is not None:
        return best_result

    summary = "; ".join(f"{r} ×{n}" for r, n in fail_reasons.most_common(3))
    return {
        "status": "failed",
        "reason": f"All {len(motifs)} candidate motifs failed: {summary}",
        "metrics_score": -500.0,
    }


def discover_fsm_pattern(
    panel_lf: pl.LazyFrame,
    tune_config: dict,
    common_config: dict,
) -> Dict[str, Any]:
    local_tune_cfg = resolve_search_hyperparams(tune_config)
    m = local_tune_cfg["m"]

    if m < 3:
        return {
            "status": "failed",
            "reason": f"Motif length m={m} too short (< 3)",
            "metrics_score": -500.0,
        }

    panel_df = collect_lazy_safe(panel_lf)  # sort/filter 在 discover_motifs 内 (与网格路径共享)

    curves_2d, base_df, motifs = discover_motifs(panel_df, int(local_tune_cfg["downsample"]), m, common_config)
    if base_df is None:
        return {"status": "failed", "reason": "panel has no raw_* target columns", "metrics_score": -500.0}
    if not motifs:
        return {"status": "failed", "reason": "STUMPY returned no valid candidate motifs", "metrics_score": -500.0}

    return evaluate_motifs(motifs, curves_2d, base_df, local_tune_cfg, common_config)
