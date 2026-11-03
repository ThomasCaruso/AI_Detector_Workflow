"""Training-side logging at the draft protocol's every-5-personal-update cadence.

Matches the vanilla ``logging_steps=5`` rhythm in PERSONAL-update terms, so the two
runs' trajectories stay directly comparable. The ratio is computed from token SUMS
rather than from logged means, because reconstructing it from means is only valid if
the means covered exactly the same loss-bearing tokens.

Nothing here touches holdout data, generations or scores. Training-side only.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

LOG_INTERVAL_PERSONAL_UPDATES = 5


def _bad(x) -> bool:
    try:
        return math.isnan(float(x)) or math.isinf(float(x))
    except (TypeError, ValueError):
        return False


@dataclass
class ArrTrainingLogger:
    """Accumulates per-update quantities and emits one entry every N updates."""

    beta: float
    interval: int = LOG_INTERVAL_PERSONAL_UPDATES
    entries: list[dict[str, Any]] = field(default_factory=list)
    _replay_window: list[dict[str, Any]] = field(default_factory=list)
    _cum_personal_tokens: int = 0
    _cum_replay_tokens: int = 0

    def record_replay(self, replay_group: int, loss: float,
                      loss_bearing_tokens: int) -> None:
        self._cum_replay_tokens += int(loss_bearing_tokens)
        self._replay_window.append({"replay_group": replay_group,
                                    "loss": float(loss),
                                    "loss_bearing_tokens": int(loss_bearing_tokens)})

    def record_personal(self, *, personal_update: int, total_optimizer_step: int,
                        sft_nll_sum: float, sft_loss_mean: float, kl_sum: float,
                        kl_mean: float, grad_norm: float, learning_rate: float,
                        active_tokens: int, adapter_update_norm: float) -> None:
        self._cum_personal_tokens += int(active_tokens)
        if personal_update % self.interval:
            return

        window = list(self._replay_window)
        self._replay_window.clear()
        ratio = ((self.beta * float(kl_sum) / float(sft_nll_sum))
                 if sft_nll_sum not in (0, 0.0) and not _bad(sft_nll_sum) else None)
        self.entries.append({
            "personal_update": personal_update,
            "total_optimizer_step": total_optimizer_step,
            "sft_nll_sum": sft_nll_sum,
            "sft_loss_mean": sft_loss_mean,
            "kl_sum": kl_sum,
            "kl_mean": kl_mean,
            "beta_kl": self.beta * float(kl_sum) if not _bad(kl_sum) else kl_sum,
            "beta_kl_over_sft_ratio": ratio,
            "replay_loss_summary": {
                "groups": len(window),
                "loss_bearing_tokens": sum(w["loss_bearing_tokens"] for w in window),
                "mean_loss": (sum(w["loss"] for w in window) / len(window))
                             if window else None},
            "grad_norm": grad_norm,
            "adapter_update_norm": adapter_update_norm,
            "learning_rate": learning_rate,
            "cumulative_rho": (self._cum_replay_tokens / self._cum_personal_tokens)
                              if self._cum_personal_tokens else 0.0,
            "cumulative_personal_tokens": self._cum_personal_tokens,
            "cumulative_replay_tokens": self._cum_replay_tokens,
            "nan_or_inf": bool(_bad(sft_nll_sum) or _bad(kl_sum)
                               or _bad(grad_norm)),
        })
