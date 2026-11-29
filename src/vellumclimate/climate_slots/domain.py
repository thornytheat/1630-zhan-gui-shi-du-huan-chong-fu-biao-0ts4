from math import ceil

from ..settings import ACTION_LABEL, FIELD_BOUNDS, TARGET
from .contracts import Request

# 连续与计数类目标依靠预测区间判断可兑现收益；事件类目标本身不产出区间。
INTERVAL_TARGETS = frozenset({"continuous", "count", "censored"})


def project_request(card, gate, calendar_day=None) -> Request:
    record = card.signal.record
    values = {
        key: record.reported[key]
        if record.reported.get(key) is not None
        else (lo + hi) / 2
        for key, (lo, hi) in FIELD_BOUNDS.items()
    }
    buffer_days = values["buffer_days"]
    visiting = values["visiting"]
    fragile = values["fragile"]
    score = card.estimate if gate.allowed else card.prior
    blocked = fragile >= 1 and visiting < 50
    priority = max(0, score - 4) * (1 + 0.55 * fragile) * (1 + buffer_days / 140)
    units = 1 + int(fragile > 0) + int(buffer_days > 62)
    # 没有预测区间就无从判断可兑现收益，这类展柜转人工，不占用工位。
    interval = (card.lower, card.upper) if gate.allowed else (None, None)
    has_interval = interval[0] is not None and interval[1] is not None
    needs_interval = TARGET in INTERVAL_TARGETS
    status = "candidate"
    reason = "RULE_ELIGIBLE"
    details = ()
    if blocked and all(
        record.reported.get(k) is not None for k in ("visiting", "fragile")
    ):
        status, reason, details = "held", "BUSINESS_LOCK", ("馆藏出柜须保护员到场",)
    elif not gate.allowed:
        status, reason, details = "manual", "TRUST_REVIEW", gate.reasons
    elif needs_interval and not has_interval:
        status, reason, details = "manual", "TRUST_REVIEW", ("模型未给出预测区间",)
    elif priority <= 0:
        status, reason, details = "monitor", "BELOW_ACTION", ("预计收益未达到处置阈值",)
    if status == "candidate" and units * 15 > visiting:
        status, reason, details = (
            "held",
            "WINDOW_TOO_SHORT",
            ("完整作业时长超过许可窗口",),
        )
    if status == "candidate" and record.clock + units > 96:
        status, reason, details = "held", "CROSS_SHIFT", ("作业跨过本班日边界",)
    return Request(
        record.case_id,
        record.group,
        record.day if calendar_day is None else calendar_day,
        record.clock,
        record.group,
        units,
        round(score, 7),
        round(card.lower, 7) if gate.allowed and card.lower is not None else None,
        round(card.upper, 7) if gate.allowed and card.upper is not None else None,
        round(priority, 7),
        gate.source,
        status,
        reason,
        details,
        ACTION_LABEL,
    )


def resource_limit(day_budget: int) -> int:
    return max(1, day_budget // 2)
