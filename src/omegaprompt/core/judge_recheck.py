"""Plan independent rechecks after compare_objective defers with truth_unknown.

Before either evaluation, commit to the same dataset, rule, context and gain
with bind_objective twice. Use max_bad_rows=1 for the complete primary table
and 0 for certified evidence. Keep the original role pins and bind each table
separately with bind_verdicts, the same rule and the appropriate error bound.
Keep the mapping from changed outputs in dataset order to IDs and the check
history independently. This planner validates only the schedule and the math.

Require complete primary labels, at most one wrong row and an independent,
error-free verifier blinded to side and previous labels using the same rule.
Abstain if the bound, blinding, freshness or provenance cannot be established.
Shared mistakes in the rule or verifier can invalidate these assumptions.

For n changes with d = new_ok - old_ok and T = sum(d), the required gain is
ceil(min_gain_bp * total_items / 10000). One bad row can change both bits,
so the exact interval is [T - max(1+d), T + max(1-d)] (zero if empty).
A discrepancy stops immediately, making all matches the worst case.
If T meets the goal, the checked-only floor starts at -n. Each match adds
1+d, so descending order maximizes the floor for each prefix length.
Otherwise every row with T-d+1 at least the goal can still rescue the result
and must be checked. Ascending order checks only those rows. Ties use the
lowest index. This minimizes worst-case checks for these stopping rules,
with no claim about expected cost or other rules.
"""

__all__ = ["recheck_step"]

_INVALID = "Invalid recheck input."


def _validate(observations, total_items, min_gain_bp, checks) -> None:
    if (
        type(observations) is not list
        or type(checks) is not list
        or type(total_items) is not int
        or total_items < 1
        or not len(checks) <= len(observations) <= total_items
        or type(min_gain_bp) is not int
        or not 1 <= min_gain_bp <= 10_000
    ):
        raise ValueError(_INVALID)
    for pair in observations:
        if (
            type(pair) is not tuple or len(pair) != 2
            or type(pair[0]) is not bool or type(pair[1]) is not bool
        ):
            raise ValueError(_INVALID)
    for check in checks:
        if (
            type(check) is not tuple or len(check) != 3
            or type(check[0]) is not int or not 0 <= check[0] < len(observations)
            or type(check[1]) is not bool or type(check[2]) is not bool
        ):
            raise ValueError(_INVALID)


def recheck_step(
    *,
    observations: list[tuple[bool, bool]],
    total_items: int,
    min_gain_bp: int,
    checks: list[tuple[int, bool, bool]],
) -> dict:
    """Replay a strict prefix of (index, old_ok, new_ok) checks in linear time.

    Supply (old_ok, new_ok) pairs for changes only. Include unchanged items
    in total_items. Only ASK requests a check at a zero-based next_index.
    PRIMARY retains the initial policy. BELOW cannot meet the target.
    SUBSET uses only checked rows. The first differing pair, even a tie
    flip, takes precedence over SUBSET. CORRECTED uses the full table with
    just that row replaced, relying on the one-error and perfect-check bounds.

    CORRECTED says nothing about whether checked rows alone suffice. To
    assess that separately, call verdict_bounds with (None, None) for each
    unchecked change and max_bad_rows=0 for error-free checks. Require
    lower * 10000 >= min_gain_bp * total_items before using that subset.
    Bind certified evidence afresh and run compare_objective with the full
    scoring budget. No planner state authorizes a switch.
    """
    _validate(observations, total_items, min_gain_bp, checks)
    used = 0

    def result(state: str, next_index: int | None = None) -> dict:
        if used != len(checks):
            raise ValueError(_INVALID)
        return {"state": state, "next_index": next_index, "checked": used}

    # Even one basis point would exceed all possible wins. Avoid arithmetic
    # on an arbitrarily large denominator once the inputs have been validated.
    if total_items > 10_000 * len(observations):
        return result("BELOW")
    required = (min_gain_bp * total_items + 9_999) // 10_000
    total = drop = rise = 0
    for old, new in observations:
        delta = new - old
        total += delta
        drop = max(drop, delta + 1)
        rise = max(rise, 1 - delta)

    if total - drop >= required:
        return result("PRIMARY")
    if total + rise < required:
        return result("BELOW")

    meets = total >= required
    subset_floor = -len(observations)
    # Each pass preserves original indices within a single delta.
    for delta in ((1, 0, -1) if meets else (-1, 0, 1)):
        if not meets and total - delta + 1 < required:
            break
        for index, pair in enumerate(observations):
            if pair[1] - pair[0] != delta:
                continue
            if used == len(checks):
                return result("ASK", index)
            requested, old, new = checks[used]
            if requested != index:
                raise ValueError(_INVALID)
            used += 1
            if (old, new) != pair:
                corrected = total - delta + (new - old)
                return result("CORRECTED" if corrected >= required else "BELOW")
            if meets:
                subset_floor += 1 + delta
                if subset_floor >= required:
                    return result("SUBSET")

    # All possible rescuing rows agreed. The upper bound is now below target.
    return result("BELOW")
