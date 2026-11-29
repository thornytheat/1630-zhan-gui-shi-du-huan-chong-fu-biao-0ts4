from dataclasses import replace

import pytest

from vellumclimate.climate_slots.contracts import Request
from vellumclimate.climate_slots.domain import project_request, resource_limit
from vellumclimate.climate_slots.service import allocate_requests


def case(case_id="A", cohort="one", priority=8.0, unit=1, slot=37, status="candidate"):
    source = "incumbent" if status == "manual" else "trained"
    return Request(
        case_id,
        cohort,
        12,
        slot,
        cohort,
        unit,
        priority,
        None,
        None,
        priority,
        source,
        status,
        "BASE",
        (),
        "待复核",
    )


def booking(case_id, *, slot=0, unit=1, estimate=8.0, low=None, high=None, day=12,
            cohort="one", status="candidate"):
    return Request(
        case_id,
        cohort,
        day,
        slot,
        cohort,
        unit,
        estimate,
        low,
        high,
        estimate,
        "trained" if status == "candidate" else "incumbent",
        status,
        "BASE",
        (),
        "待复核",
    )


def test_prohibited_entries_never_spend():
    # TRAP-19
    prohibited = [
        case("C", status="manual"),
        case("B", status="held"),
        case("D", status="monitor"),
    ]
    attempt = allocate_requests([*prohibited, case("A")], 15)
    assert attempt.used == 1
    assert [row.case_id for row in attempt.decisions if row.status == "allocated"] == [
        "A"
    ]
    assert {r.status for r in attempt.decisions if r.case_id != "A"} == {
        "manual",
        "held",
        "monitor",
    }


def test_quota_cannot_fragment_one_case():
    batch = allocate_requests([case("A", unit=3), case("B", unit=2)], 1)
    assert batch.used == 0 and len(batch.decisions) == 2
    assert {r.units for r in batch.decisions} == {2, 3}
    assert all(row.status == "deferred" for row in batch.decisions)


def test_resource_caps_bound_even_when_total_remains():
    cases = [case(str(i), slot=2 * i) for i in range(20)]
    batch = allocate_requests(cases, 20)
    assert batch.resource_use.get("one", 0) == resource_limit(20)
    assert batch.used < batch.capacity


def test_invalid_quota_and_duplicate_case_are_rejected():
    for capacity in (-1, 101, 3.1, True):
        with pytest.raises(ValueError, match="额度"):
            allocate_requests([], capacity)
    with pytest.raises(ValueError, match="重复"):
        allocate_requests([case(), case(priority=0.3)], 9)


def test_equal_priorities_produce_same_plan_in_any_order():
    listings = [
        case("E", slot=55),
        case("A", slot=55),
        case("C", cohort="two", slot=55),
    ]
    assert allocate_requests(listings, 12) == allocate_requests(listings[::-1], 12)


def test_seeded_default_respects_all_resource_limits(report):
    body = report.body
    assert body["summary"]["proposed"] > 0
    assert sum(body["resource"].values()) == body["summary"]["used"]
    assert all(
        c <= resource_limit(body["summary"]["capacity"])
        for c in body["resource"].values()
    )
    permitted = {r["case_id"] for r in body["decisions"] if r["status"] == "allocated"}
    assert all(not body["row_evidence"][key]["trust_reasons"] for key in permitted)


def test_zero_capacity_preserves_existing_hard_lock():
    items = [case("A"), case("B", status="held")]
    batch = allocate_requests(items, 0)
    assert batch.used == 0
    assert [(row.case_id, row.status) for row in batch.decisions] == [
        ("A", "deferred"),
        ("B", "held"),
    ]


def test_overlapping_intervals_prefer_realizable_short_bookings():
    # 一笔高估的长预约（区间很宽、可兑现下界低）不应挤走几笔更稳的短预约。
    overestimated = booking("LONG", slot=0, unit=4, estimate=40.0, low=1.0, high=80.0)
    steady = [
        booking(f"S{j}", slot=j, estimate=7.0, low=6.5, high=7.5)
        for j in range(4)
    ]
    batch = allocate_requests([overestimated, *steady], 13)
    assert sorted(r.case_id for r in batch.decisions if r.status == "allocated") == [
        "S0",
        "S1",
        "S2",
        "S3",
    ]


def test_confident_long_booking_wins_disjoint_interval():
    confident = booking("LONG", slot=0, unit=4, estimate=40.0, low=39.0, high=41.0)
    steady = [
        booking(f"S{j}", slot=j, estimate=7.0, low=6.5, high=7.5)
        for j in range(4)
    ]
    batch = allocate_requests([confident, *steady], 13)
    assert [r.case_id for r in batch.decisions if r.status == "allocated"] == ["LONG"]


def test_portfolio_beats_greedy_on_conflicting_windows():
    # 长作业单笔收益更高，但会占满整条通道；同窗口的几笔短作业合计更划算。
    long = booking("LONG", slot=10, unit=3, estimate=30.0, low=15.0, high=45.0)
    short = [
        booking(f"S{j}", slot=10 + j, estimate=9.0, low=8.0, high=10.0)
        for j in range(3)
    ]
    batch = allocate_requests([long, *short], 13)
    issued = {r.case_id for r in batch.decisions if r.status == "allocated"}
    assert issued == {"S0", "S1", "S2"}
    assert sum(r.units for r in batch.decisions if r.status == "allocated") <= 13


def test_same_lane_same_day_bookings_never_overlap():
    window = [booking(f"W{j}", slot=j, unit=2, estimate=5.0, low=4.0, high=6.0) for j in range(3)]
    batch = allocate_requests(window, 13)
    issued = [r for r in batch.decisions if r.status == "allocated"]
    spans = sorted((r.tick, r.tick + r.units) for r in issued)
    assert all(left[1] <= right[0] for left, right in zip(spans, spans[1:]))
    assert len(issued) < len(window)


def test_display_rounding_does_not_change_schedule():
    def issued(offset):
        batch = allocate_requests(
            [
                booking("A", slot=3, estimate=9.004 + offset, low=8.001, high=9.999),
                booking("B", slot=3, estimate=9.003 + offset, low=8.002, high=9.998),
                booking("C", slot=3, estimate=9.001 + offset, low=8.003, high=9.997),
            ],
            13,
        )
        return [
            (row.case_id, row.status, row.reason) for row in batch.decisions
        ]

    baseline = issued(0.0)
    assert issued(1e-9) == baseline
    assert issued(-1e-9) == baseline


def test_permutation_keeps_the_same_portfolio():
    rows = [
        booking("A", slot=4, estimate=9.0, low=8.0, high=10.0),
        booking("B", slot=4, estimate=8.0, low=7.5, high=8.5),
        booking("C", slot=4, estimate=6.0, low=5.0, high=7.0),
        booking("D", slot=5, estimate=7.0, low=6.0, high=8.0),
    ]
    first = allocate_requests(rows, 13)
    assert first == allocate_requests(rows[::-1], 13)
    assert first == allocate_requests([rows[2], rows[0], rows[3], rows[1]], 13)


class _Record:
    def __init__(self, case_id):
        self.case_id = case_id
        self.group = "纸本手稿"
        self.day = 145
        self.clock = 40
        self.reported = {
            "current_rh": 50.0,
            "setpoint": 50.0,
            "ambient": 50.0,
            "buffer_days": 10.0,
            "open_min": 5.0,
            "visiting": 120.0,
            "fragile": 0.0,
        }


class _Signal:
    def __init__(self, case_id):
        self.record = _Record(case_id)


class _Card:
    def __init__(self, case_id, lower, upper):
        self.signal = _Signal(case_id)
        self.estimate = 12.0
        self.prior = 12.0
        self.lower = lower
        self.upper = upper


class _Gate:
    allowed = True
    reasons = ()
    source = "trained"


def test_missing_prediction_interval_routes_to_manual_and_frees_slot():
    # 模型给不出预测区间时无从判断可兑现收益，转人工且不占工位。
    empty = project_request(_Card("NO-INTERVAL", None, None), _Gate())
    assert (empty.status, empty.reason) == ("manual", "TRUST_REVIEW")
    assert empty.low is None and empty.high is None
    with_interval = project_request(_Card("HAS-INTERVAL", 10.5, 13.5), _Gate())
    assert with_interval.status == "candidate"
    batch = allocate_requests([empty, with_interval], 13)
    assert [r.case_id for r in batch.decisions if r.status == "allocated"] == [
        "HAS-INTERVAL"
    ]
    assert batch.used == with_interval.units
