"""Exact 0/1 knapsack solver, built for speed (Python 3.13, stdlib only).

Reads the batch from /input/<id>.in (the only file in /input) and writes
one answer per case to /output/<id>.out. With no /input directory it falls
back to stdin/stdout for local testing.

Per case it picks the cheapest exact method for the bound that case meets:
  - every usable item fits          -> sum of values
  - DP over capacities, SWAR packed -> the whole DP table is one big int,
    one lane per capacity; each item is a handful of C big-int ops
    (shift, add, lane-wise max via guard bits) instead of O(W) cell visits
  - DP over values, SWAR packed     -> lanes hold (offset - min weight)
    for exactly that value; same lane-wise max machinery
  - nondominated frontier           -> Pareto-optimal (weight, value)
    states merged item by item; tiny when values are not proportional
    to weights, aborted to meet-in-the-middle if it grows too large
  - meet in the middle              -> subsets encoded as single ints,
    dominance pruning, sort + prefix-max + bisect, for small n with
    huge W and values
Items heavier than W or with value 0 are dropped first. When W is small
and n is huge, items are first compressed by weight: for weight w only
the floor(W/w) most valuable items can ever be taken.
"""

import os
from bisect import bisect_right


def solve_capacity(items, W, total_value):
    """SWAR DP over capacities. Lane c holds the best value with weight
    at most c; lanes are L bits wide with the top bit a guard bit."""
    L = total_value.bit_length() + 1
    lanes = W + 1
    total_mask = (1 << (lanes * L)) - 1
    ones = total_mask // ((1 << L) - 1)
    guard = ones << (L - 1)
    dp = 0
    for w, v in items:
        cand = ((dp + v * ones) << (w * L)) & total_mask
        t = ((dp | guard) - cand) & guard
        m = t - (t >> (L - 1))
        dp = cand ^ ((dp ^ cand) & m)
    return dp >> (W * L)


def solve_value(items, W, total_value):
    """SWAR DP over values. Lane x holds C + (W + 1 - min weight) over
    subsets of value exactly x with weight at most W, and at most C for
    unreachable or overweight lanes, where C = W + 1. Every stored lane
    is at least C, which exceeds any single item's weight, so the
    per-item subtraction never borrows from a neighbouring lane; a
    candidate at or below C is overweight and loses the lane-wise max.
    The answer is the largest x whose lane exceeds C, read off the
    highest guard bit a lane-wise compare sets."""
    C = W + 1
    top = 2 * C
    L = top.bit_length() + 1
    lanes = total_value + 1
    total_mask = (1 << (lanes * L)) - 1
    ones = total_mask // ((1 << L) - 1)
    guard = ones << (L - 1)
    dp = C * ones + C
    shifted_ones = {}
    for w, v in items:
        so = shifted_ones.get(v)
        if so is None:
            so = ones << (v * L)
            shifted_ones[v] = so
        cand = ((dp << (v * L)) & total_mask) - w * so
        t = ((dp | guard) - cand) & guard
        m = t - (t >> (L - 1))
        dp = cand ^ ((dp ^ cand) & m)
    feasible = ((dp | guard) - (C + 1) * ones) & guard
    return (feasible.bit_length() - 1) // L


def solve_frontier(items, W, cap=4000):
    """Merge items into the list of nondominated (weight, value) states,
    sorted by weight with values strictly increasing. Returns None if
    the frontier grows past cap states (the caller falls back)."""
    states = [(0, 0)]
    for w, v in items:
        shifted = [(sw + w, sv + v) for sw, sv in states if sw + w <= W]
        merged = []
        i = j = 0
        best = -1
        a, b = states, shifted
        while i < len(a) or j < len(b):
            if j == len(b) or (i < len(a) and a[i][0] <= b[j][0]):
                s = a[i]
                i += 1
            else:
                s = b[j]
                j += 1
            if s[1] > best:
                best = s[1]
                merged.append(s)
        if len(merged) > cap:
            return None
        states = merged
    return states[-1][1]


def solve_mitm(items, W, total_value):
    """Subsets are encoded as single ints (weight << shift | value), so
    enumeration is one int addition and compare per subset."""
    shift = total_value.bit_length()
    mask = (1 << shift) - 1
    limit = (W << shift) | mask

    def subsets(part):
        subs = [0]
        for w, v in part:
            d = (w << shift) | v
            subs += [x + d for x in subs if x + d <= limit]
        return subs

    half = len(items) // 2
    left = subsets(items[:half])
    right = subsets(items[half:])
    right.sort()
    rweights = []
    rvalues = []
    best = -1
    for s in right:
        v = s & mask
        if v > best:
            best = v
            rweights.append(s >> shift)
            rvalues.append(v)
    ans = 0
    for s in left:
        total = (s & mask) + rvalues[bisect_right(rweights,
                                                   W - (s >> shift)) - 1]
        if total > ans:
            ans = total
    return ans


def solve_case(ws, vs, W):
    if sum(ws) <= W:
        return sum(vs)
    items = [(w, v) for w, v in zip(ws, vs) if w <= W and v]
    if not items:
        return 0
    iws, ivs = zip(*items)
    total_weight = sum(iws)
    total_value = sum(ivs)
    if total_weight <= W:
        return total_value
    n = len(items)
    # Compress by weight when W is small and n is huge: for weight w,
    # more than floor(W/w) items of that weight can never all be taken,
    # so keep only the most valuable ones.
    if W <= 3000 and n > 1500:
        counts = [0] * (W + 1)
        kept = []
        for v, w in sorted(zip(ivs, iws), reverse=True):
            if counts[w] < W // w:
                counts[w] += 1
                kept.append((w, v))
        items = kept
        n = len(items)
        total_value = sum(v for _, v in items)
        total_weight = sum(w for w, _ in items)
        if total_weight <= W:
            return total_value
    cap_cost = n * (W + 1) * (total_value.bit_length() + 1)
    val_cost = n * (total_value + 1) * ((2 * W + 2).bit_length() + 1)
    if n <= 34:
        mitm_cost = (1 << (n // 2 + 1)) * 400
        if mitm_cost <= cap_cost and mitm_cost <= val_cost:
            # The frontier stays tiny unless values track weights closely;
            # only try it when the value/weight ratios spread out, and
            # fall back to meet-in-the-middle if it still grows too large.
            ratios = [v / w for w, v in items]
            if max(ratios) > 4 * min(ratios):
                ans = solve_frontier(items, W)
                if ans is not None:
                    return ans
            return solve_mitm(items, W, total_value)
    if cap_cost <= val_cost:
        return solve_capacity(items, W, total_value)
    return solve_value(items, W, total_value)


def main():
    try:
        name = os.listdir("/input")[0]
        with open("/input/" + name, "rb") as f:
            data = f.read()
    except OSError:
        name = None
        chunks = []
        while True:
            chunk = os.read(0, 1 << 20)
            if not chunk:
                break
            chunks.append(chunk)
        data = b"".join(chunks)
    ints = list(map(int, data.split()))
    if not ints:
        out = ""
    else:
        answers = []
        pos = 1
        for _ in range(ints[0]):
            n, W = ints[pos], ints[pos + 1]
            pos += 2
            end = pos + 2 * n
            answers.append(str(solve_case(ints[pos:end:2],
                                          ints[pos + 1:end:2], W)))
            pos = end
        out = "\n".join(answers) + "\n"
    if name is not None:
        os.makedirs("/output", exist_ok=True)
        out_name = name[:-2] + "out" if name.endswith(".in") else name + ".out"
        with open("/output/" + out_name, "w") as f:
            f.write(out)
    else:
        os.write(1, out.encode())


if __name__ == "__main__":
    main()
