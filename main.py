"""Futoshiki Blitz solver (revision 1: MRV + forward checking).

Reads the batch from the only file in $MAKEFUN_INPUT_DIR
(default /input) and writes solved grids to the matching
<id>.out in $MAKEFUN_OUTPUT_DIR (default /output). With no
input file (local sample run) it reads stdin and prints.

Domains are bitmasks (bit v-1 set means value v is possible).
Propagation: singleton values are removed from row/column
peers and inequality bounds are tightened (a < b caps a below
b's maximum and floors b above a's minimum) to a fixed point.
Branching picks the open cell with fewest candidates (MRV).
"""

import os
import sys

sys.setrecursionlimit(10000)


def solve_one(n, givens, ineqs):
    m = n * n
    full = (1 << n) - 1
    peers = []
    for i in range(m):
        r, c = divmod(i, n)
        ps = [r * n + cc for cc in range(n) if cc != c]
        ps += [rr * n + c for rr in range(n) if rr != r]
        peers.append(ps)
    lt_mask = [(1 << k) - 1 for k in range(n + 2)]          # values < k
    gt_mask = [full & ~((1 << k) - 1) for k in range(n + 2)]  # values > k

    def propagate(dom):
        changed = True
        while changed:
            changed = False
            for i in range(m):
                d = dom[i]
                if d == 0:
                    return None
                if d & (d - 1) == 0:  # singleton: clear peers
                    for p in peers[i]:
                        if dom[p] & d:
                            if dom[p] == d:
                                return None  # same value twice in a unit
                            dom[p] &= ~d
                            if dom[p] == 0:
                                return None
                            changed = True
            for a, b in ineqs:  # a < b
                da, db = dom[a], dom[b]
                na = da & lt_mask[db.bit_length()]
                nb = db & gt_mask[(da & -da).bit_length() - 1]
                if na == 0 or nb == 0:
                    return None
                if na != da:
                    dom[a] = na
                    changed = True
                if nb != db:
                    dom[b] = nb
                    changed = True
        return dom

    def search(dom):
        dom = propagate(dom)
        if dom is None:
            return None
        best, best_count = -1, n + 1
        for i in range(m):
            cnt = bin(dom[i]).count("1")
            if 1 < cnt < best_count:
                best, best_count = i, cnt
        if best < 0:
            return dom
        d = dom[best]
        while d:
            bit = d & -d
            d ^= bit
            child = dom[:]
            child[best] = bit
            got = search(child)
            if got is not None:
                return got
        return None

    dom = [full] * m
    for i, v in enumerate(givens):
        if v:
            dom[i] = 1 << (v - 1)
    solved = search(dom)
    return [d.bit_length() for d in solved]


def solve_batch(data):
    nums = list(map(int, data.split()))
    if not nums:
        return ""
    pos = 1
    out = []
    for _ in range(nums[0]):
        n, k = nums[pos], nums[pos + 1]
        pos += 2
        givens = nums[pos:pos + n * n]
        pos += n * n
        ineqs = []
        for _ in range(k):
            r1, c1, r2, c2 = nums[pos:pos + 4]
            pos += 4
            ineqs.append((r1 * n + c1, r2 * n + c2))
        grid = solve_one(n, givens, ineqs)
        for r in range(n):
            out.append(" ".join(map(str, grid[r * n:(r + 1) * n])))
    return "\n".join(out) + "\n"


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    name = None
    if os.path.isdir(in_dir):
        files = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
        if files:
            name = files[0]
    if name is None:
        sys.stdout.write(solve_batch(sys.stdin.read()))
        return
    with open(os.path.join(in_dir, name), encoding="utf-8") as f:
        result = solve_batch(f.read())
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, name[:-3] + ".out"), "w", encoding="utf-8") as f:
        f.write(result)


if __name__ == "__main__":
    main()
