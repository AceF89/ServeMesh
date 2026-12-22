"""Small, dependency-free statistics for benchmark summaries."""
from __future__ import annotations

import math
from collections.abc import Iterable, Sequence

from .types import Outcome, Priority


def quantile(values: Sequence[float], q: float) -> float:
    """Linear-interpolated quantile; NaN for an empty sample."""
    if not values:
        return math.nan
    xs = sorted(values)
    pos = (len(xs) - 1) * q
    lo = math.floor(pos)
    hi = math.ceil(pos)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def summarize(outcomes: Iterable[Outcome], duration_s: float,
              priority: Priority | None = Priority.INTERACTIVE) -> dict[str, float]:
    """SLO attainment counts every request of the class, including refused ones: a
    request turned away did not get served within its objective either."""
    outs = [o for o in outcomes if priority is None or o.priority == priority]
    n = len(outs)
    ok = [o for o in outs if o.status == "ok"]
    met = [o for o in outs if o.slo_met]
    ttft = [o.ttft for o in ok if o.ttft is not None]
    tpot = [t for t in (o.tpot for o in ok) if t is not None]
    prompt = sum(o.prompt_tokens for o in ok)
    return {
        "requests": n,
        "served": len(ok),
        "slo_attainment": len(met) / n if n else math.nan,
        "goodput_rps": len(met) / duration_s if duration_s > 0 else math.nan,
        "refused": sum(o.status in ("rejected", "shed") for o in outs) / n if n else math.nan,
        "failed": sum(o.status in ("failed", "error") for o in outs) / n if n else math.nan,
        "ttft_p50": quantile(ttft, 0.5),
        "ttft_p99": quantile(ttft, 0.99),
        "tpot_p50": quantile(tpot, 0.5),
        "tpot_p99": quantile(tpot, 0.99),
        "prefix_hit": sum(o.cached_tokens for o in ok) / prompt if prompt else math.nan,
    }
