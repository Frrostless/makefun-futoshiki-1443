"""Futoshiki Blitz solver (revision 2, champion).

Reads the batch from the only file in $MAKEFUN_INPUT_DIR
(default /input) and writes solved grids to the matching
<id>.out in $MAKEFUN_OUTPUT_DIR (default /output). With no
input file (local sample run) it reads stdin and prints.

Bitmask domains (bit v-1 = value v possible) with queue-driven
propagation to a fixed point:
  * singleton values cleared from row/column peers,
  * inequality bounds (a < b caps a below b's maximum and
    floors b above a's minimum, chaining through paths),
  * hidden singles in every row and column.
At the root, one probing pass (singleton consistency) tries
every candidate of every open cell under propagation and
deletes candidates that contradict. Search then
branches MRV (fewest candidates first). Structures per grid
size are cached across the batch.
"""

import os
import sys

sys.setrecursionlimit(10000)

_CACHE = {}


def structures(n):
    got = _CACHE.get(n)
    if got is not None:
        return got
    m = n * n
    peers = []
    for i in range(m):
        r, c = divmod(i, n)
        peers.append([r * n + cc for cc in range(n) if cc != c]
                     + [rr * n + c for rr in range(n) if rr != r])
    units = [[r * n + c for c in range(n)] for r in range(n)]
    units += [[r * n + c for r in range(n)] for c in range(n)]
    full = (1 << n) - 1
    lt_mask = [(1 << k) - 1 for k in range(n + 2)]
    gt_mask = [full & ~((1 << k) - 1) for k in range(n + 2)]
    got = (peers, units, full, lt_mask, gt_mask)
    _CACHE[n] = got
    return got


def solve_one(n, givens, ineqs):
    m = n * n
    peers, units, full, lt_mask, gt_mask = structures(n)
    # ineq_adj[i]: (other, True) if i < other, (other, False) if other < i
    ineq_adj = [[] for _ in range(m)]
    for a, b in ineqs:
        ineq_adj[a].append((b, True))
        ineq_adj[b].append((a, False))

    def propagate(dom, seed):
        """Shrink dom in place to the propagation fixed point.

        seed lists cells whose domains just shrank. Returns dom,
        or None on contradiction.
        """
        queue = list(seed)
        in_queue = bytearray(m)
        for i in queue:
            in_queue[i] = 1
        while True:
            while queue:
                i = queue.pop()
                in_queue[i] = 0
                d = dom[i]
                if d == 0:
                    return None
                if d & (d - 1) == 0:  # singleton: clear peers
                    for p in peers[i]:
                        if dom[p] & d:
                            if dom[p] == d:
                                return None
                            dom[p] &= ~d
                            if dom[p] == 0:
                                return None
                            if not in_queue[p]:
                                queue.append(p)
                                in_queue[p] = 1
                for other, i_is_less in ineq_adj[i]:
                    if i_is_less:  # i < other
                        cap = lt_mask[dom[other].bit_length()]
                        if d & ~cap:
                            d &= cap
                            if d == 0:
                                return None
                            dom[i] = d
                            if not in_queue[i]:
                                queue.append(i)
                                in_queue[i] = 1
                        floor = gt_mask[(d & -d).bit_length() - 1]
                        if dom[other] & ~floor:
                            dom[other] &= floor
                            if dom[other] == 0:
                                return None
                            if not in_queue[other]:
                                queue.append(other)
                                in_queue[other] = 1
                    else:  # other < i
                        cap = lt_mask[d.bit_length()]
                        if dom[other] & ~cap:
                            dom[other] &= cap
                            if dom[other] == 0:
                                return None
                            if not in_queue[other]:
                                queue.append(other)
                                in_queue[other] = 1
                        floor = gt_mask[(dom[other] & -dom[other]).bit_length() - 1]
                        if d & ~floor:
                            d &= floor
                            if d == 0:
                                return None
                            dom[i] = d
                            if not in_queue[i]:
                                queue.append(i)
                                in_queue[i] = 1
            # Hidden singles: a value fitting one cell of a unit goes there.
            progressed = False
            for unit in units:
                once = 0
                twice = 0
                for i in unit:
                    d = dom[i]
                    twice |= once & d
                    once |= d
                if once != full:
                    return None  # some value fits nowhere in this unit
                hidden = once & ~twice
                if not hidden:
                    continue
                for i in unit:
                    hit = dom[i] & hidden
                    if hit and dom[i] != hit:
                        if hit & (hit - 1):
                            return None  # two hidden singles, one cell
                        dom[i] = hit
                        progressed = True
                        if not in_queue[i]:
                            queue.append(i)
                            in_queue[i] = 1
            if not progressed:
                return dom

    def probe(dom):
        """One pass: delete candidates whose trial assignment contradicts."""
        if True:
            for i in range(m):
                d = dom[i]
                if d & (d - 1) == 0:
                    continue
                rest = d
                while rest:
                    bit = rest & -rest
                    rest ^= bit
                    trial = dom[:]
                    trial[i] = bit
                    if propagate(trial, [i]) is None:
                        dom[i] &= ~bit
                        if dom[i] == 0:
                            return None
                        if propagate(dom, [i]) is None:
                            return None
                        d = dom[i]
                        if d & (d - 1) == 0:
                            break
        return dom

    def search(dom, seed):
        dom = propagate(dom, seed)
        if dom is None:
            return None
        best, best_count = -1, n + 1
        for i in range(m):
            cnt = dom[i].bit_count()
            if 1 < cnt < best_count:
                best, best_count = i, cnt
                if cnt == 2:
                    break
        if best < 0:
            return dom
        rest = dom[best]
        while rest:
            bit = rest & -rest
            rest ^= bit
            child = dom[:]
            child[best] = bit
            got = search(child, [best])
            if got is not None:
                return got
        return None

    dom = [full] * m
    seed = []
    for i, v in enumerate(givens):
        if v:
            dom[i] = 1 << (v - 1)
            seed.append(i)
    dom = propagate(dom, seed if seed else list(range(m)))
    if dom is not None and any(d & (d - 1) for d in dom):
        dom = probe(dom)
    solved = search(dom, []) if dom is not None else None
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
