"""工位预约的组合式分派。

逐单贪心会先排一笔高优先级的长作业，再因为额度或工位被占而挤掉几笔
更稳的短作业。这里把整批候选一起看，在总额度、组内上限、同工位同日
不重叠和许可时段约束下取总收益最高的组合。

收益按两段比较：先看模型给出区间的可兑现下界，再看预测收益本身。区间
完全分开时，可兑现下界与预测收益的大小关系一致，取到的就是预测收益更
高的组合；区间互相覆盖时，这一顺序会保住更能兑现的组合，不会被一笔高
估的长预约带偏。
"""

from bisect import bisect_right
from collections import Counter, defaultdict
from math import floor, isfinite

# 工作台以两位小数展示估计与区间。把每笔收益先按这一显示精度四舍五入到
# 整数分再求和：同一份单据无论原值保留几位小数，落到同一档后结果一致；
# 整数求和也不受浮点累加顺序影响。显示出来的方案与内部排程因此一致。
SCALE = 100

# 一个工作班次共有 96 个 15 分钟时段。
SHIFT_TICKS = 96


def _tier(value) -> int:
    number = 0.0 if value is None else float(value)
    if not isfinite(number):
        number = 0.0
    # 与显示一致按“四舍五入”向上进位；0.5 处显式补偿二进制浮点误差。
    return int(floor(number * SCALE + 0.5 + 1e-9))


def _benefit(row):
    """返回 (可兑现下界, 预测收益, 估计值) 的整数档位。

    预测收益取模型点估计 ``estimate``，可兑现下界取同一尺度的区间下端
    ``low``；没有区间时退回预测收益。组合层面的收益区间由各单区间相加得到：
    两套组合区间互不覆盖时，可兑现下界与预测收益的大小关系一致，取到的就是
    预测收益更高的组合；区间互相覆盖时，可兑现下界先起作用，保住更能兑现
    的组合，不会被一笔高估的长预约带偏。
    """
    predicted = row.estimate if row.estimate is not None else row.priority
    realizable = predicted if row.low is None else row.low
    return (_tier(realizable), _tier(predicted), _tier(row.priority))


def _single(row):
    return (*_benefit(row), (row.case_id,))


def ranking(row):
    """逐单展示与回读共用的排序键，先把收益落到显示档位再比较。

    这样单据顺序或显示精度引起的舍入都不会改变队列次序。
    """
    return (
        -_tier(row.priority),
        -_tier(row.estimate),
        row.calendar_day,
        row.tick,
        row.case_id,
    )


def _preferred(left, right) -> bool:
    """收益更高的组合优先；收益相同时按单号固定顺序，保证可复现。"""
    if left is None:
        return False
    if right is None:
        return True
    if left[:3] != right[:3]:
        return left[:3] > right[:3]
    return left[3] < right[3]


def _merge(left, right):
    return (
        left[0] + right[0],
        left[1] + right[1],
        left[2] + right[2],
        tuple(sorted(left[3] + right[3])),
    )


def _empty():
    return (0, 0, 0, ())


def _lane_options(items, cap):
    """同一工位同日的非重叠窗口选择，按占用格数返回最优组合。

    以结束时段排序后做加权区间调度：任取一笔作业，兼容的前序只可能是
    更早结束的那些，因此先取 ``ends <= tick`` 的前缀再叠加。
    """
    ordered = sorted(
        items, key=lambda row: (row.tick + row.units, row.tick, row.case_id)
    )
    ends = [row.tick + row.units for row in ordered]
    size = len(ordered)
    table = [[None] * (cap + 1) for _ in range(size + 1)]
    table[0][0] = _empty()
    for i, row in enumerate(ordered):
        compatible = bisect_right(ends, row.tick, 0, i)
        for used in range(cap + 1):
            current = table[i][used]
            if current is not None and _preferred(current, table[i + 1][used]):
                table[i + 1][used] = current
            if row.units <= used:
                base = table[compatible][used - row.units]
                if base is not None:
                    candidate = _merge(base, _single(row))
                    if _preferred(candidate, table[i + 1][used]):
                        table[i + 1][used] = candidate
    return table[size]


def _combine(left, right, cap):
    result = [None] * (cap + 1)
    for a, first in enumerate(left):
        if first is None:
            continue
        for b, second in enumerate(right):
            if second is None or a + b > cap:
                continue
            candidate = _merge(first, second)
            if _preferred(candidate, result[a + b]):
                result[a + b] = candidate
    return result


def _best(options):
    winner = None
    for value in options:
        if _preferred(value, winner):
            winner = value
    return winner


def _select(candidates, capacity, resource_cap):
    lanes = defaultdict(list)
    for row in candidates:
        if row.status != "candidate":
            continue
        if row.units < 1 or row.units > resource_cap or row.units > capacity:
            continue
        if row.tick < 0 or row.tick + row.units > SHIFT_TICKS:
            continue
        lanes[(row.resource, row.calendar_day)].append(row)
    by_resource = defaultdict(list)
    for key in sorted(lanes):
        by_resource[key[0]].append(_lane_options(lanes[key], resource_cap))
    total = [_empty()]
    for resource in sorted(by_resource):
        local = [_empty()]
        for options in by_resource[resource]:
            local = _combine(local, options, resource_cap)
        total = _combine(total, local, capacity)
    winner = _best(total)
    return set(winner[3] if winner else ())


def reservations(candidates, remaining, resource_cap):
    """在额度、组内上限、窗口和业务前置约束下取总收益最高的组合。"""
    selected = _select(candidates, remaining, resource_cap)
    usage = Counter()
    taken = defaultdict(set)
    for row in candidates:
        if row.case_id in selected:
            usage[row.resource] += row.units
            taken[(row.resource, row.calendar_day)].update(
                range(row.tick, row.tick + row.units)
            )
    total = sum(usage.values())
    issued = set()
    reasons = {}
    for row in candidates:
        if row.case_id in selected:
            issued.add(row.case_id)
            continue
        slots = set(range(row.tick, row.tick + row.units))
        lane = (row.resource, row.calendar_day)
        if row.tick < 0 or row.tick + row.units > SHIFT_TICKS:
            reasons[row.case_id] = "CROSS_SHIFT"
        elif total + row.units > remaining:
            reasons[row.case_id] = "QUOTA_REACHED"
        elif usage[row.resource] + row.units > resource_cap:
            reasons[row.case_id] = "RESOURCE_CEILING"
        elif taken[lane] & slots:
            reasons[row.case_id] = "WINDOW_COLLISION"
        else:
            reasons[row.case_id] = "PORTFOLIO_CAPACITY"
    return issued, reasons
