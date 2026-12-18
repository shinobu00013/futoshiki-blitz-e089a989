"""Futoshiki batch solver.

Mechanism: every cell carries a bitmask of the values it can still take.
A work queue pushes two kinds of deduction until they stop firing:

* a settled cell (one bit left) removes its value from its row and column,
  and every inequality trims the larger side below the smaller side's
  floor and the smaller side above the larger side's ceiling;
* whenever the queue drains, only the rows and columns that actually
  changed are rescanned for hidden singles -- a value that fits in just
  one cell of a unit is placed there, which feeds the queue again.

Search branches on the open cell with the fewest remaining values (MRV),
copying the mask list per guess.  Interleaving the unit rescan with the
queue, instead of running either to exhaustion alone, is what keeps the
node count down on sparse 7x7 and 8x8 grids.
"""

import os
import sys

POP = [bin(i).count("1") for i in range(256)]
LOW = [(i & -i).bit_length() - 1 if i else 0 for i in range(256)]
HIGH = [i.bit_length() - 1 for i in range(256)]

_TABLES = {}


def tables(n):
    """Peer lists, unit lists and row/column index per cell, cached by size."""
    hit = _TABLES.get(n)
    if hit is not None:
        return hit
    peers = []
    for r in range(n):
        for c in range(n):
            peers.append(
                [r * n + k for k in range(n) if k != c]
                + [k * n + c for k in range(n) if k != r]
            )
    units = [[r * n + c for c in range(n)] for r in range(n)]
    units += [[r * n + c for r in range(n)] for c in range(n)]
    rows = [i // n for i in range(n * n)]
    cols = [i % n for i in range(n * n)]
    _TABLES[n] = (peers, units, rows, cols)
    return _TABLES[n]


def solve_one(n, grid, less_pairs):
    """Return the solved grid as a flat list, or None if unsatisfiable."""
    nn = n * n
    full = (1 << n) - 1
    dom = [full] * nn
    adj = [[] for _ in range(nn)]
    for a, b in less_pairs:  # a < b
        adj[a].append((b, 1))
        adj[b].append((a, 0))
    seed = []
    for i, v in enumerate(grid):
        if v:
            dom[i] = 1 << (v - 1)
            seed.append(i)
    peers, units, rows, cols = tables(n)
    dirty = [0]  # bitmask of units touched by the last queue drain

    def drain(dom, stack):
        """Queue propagation; records which units changed along the way."""
        in_queue = bytearray(nn)
        for i in stack:
            in_queue[i] = 1
        touched = 0
        while stack:
            i = stack.pop()
            in_queue[i] = 0
            d = dom[i]
            if d == 0:
                return False
            if d & (d - 1) == 0:  # settled: evict value from row/column
                keep = ~d
                for j in peers[i]:
                    dj = dom[j]
                    if dj & d:
                        dj &= keep
                        if dj == 0:
                            return False
                        dom[j] = dj
                        touched |= (1 << rows[j]) | (1 << (n + cols[j]))
                        if not in_queue[j]:
                            stack.append(j)
                            in_queue[j] = 1
            edges = adj[i]
            if edges:
                lo = LOW[d]
                hi = HIGH[d]
                for j, is_smaller in edges:
                    dj = dom[j]
                    if is_smaller:  # i < j, so j must clear i's floor
                        ndj = dj & ~((1 << (lo + 1)) - 1)
                    else:  # j < i, so j must stay under i's ceiling
                        ndj = dj & ((1 << hi) - 1)
                    if ndj != dj:
                        if ndj == 0:
                            return False
                        dom[j] = ndj
                        touched |= (1 << rows[j]) | (1 << (n + cols[j]))
                        if not in_queue[j]:
                            stack.append(j)
                            in_queue[j] = 1
        dirty[0] = touched
        return True

    def hidden_singles(dom, unit_mask):
        """Place values that fit in exactly one cell of a touched unit."""
        changed = []
        u = 0
        while unit_mask:
            if unit_mask & 1:
                unit = units[u]
                once = 0
                twice = 0
                settled = 0
                for i in unit:
                    d = dom[i]
                    twice |= once & d
                    once |= d
                    if d & (d - 1) == 0:
                        settled |= d
                hidden = once & ~twice & ~settled
                while hidden:
                    bit = hidden & -hidden
                    hidden ^= bit
                    for i in unit:
                        if dom[i] & bit:
                            if dom[i] != bit:
                                dom[i] = bit
                                changed.append(i)
                            break
            unit_mask >>= 1
            u += 1
        return changed

    def propagate(dom, stack, scan_all=False):
        """Alternate queue drains and unit rescans to a fixed point."""
        while True:
            if not drain(dom, stack):
                return False
            mask = (1 << (2 * n)) - 1 if scan_all else dirty[0]
            scan_all = False
            changed = hidden_singles(dom, mask)
            if not changed:
                return True
            stack = changed

    def search(dom):
        best = -1
        best_mask = 0
        best_count = 99
        for i, d in enumerate(dom):
            c = POP[d]
            if 1 < c < best_count:
                best_count = c
                best = i
                best_mask = d
        if best < 0:
            return dom
        m = best_mask
        while m:
            bit = m & -m
            m ^= bit
            branch = dom[:]
            branch[best] = bit
            if propagate(branch, [best]):
                solved = search(branch)
                if solved is not None:
                    return solved
        return None

    if not propagate(dom, seed, scan_all=True):
        return None
    solved = search(dom)
    if solved is None:
        return None
    return [HIGH[d] + 1 for d in solved]


def run_batch(text):
    nums = list(map(int, text.split()))
    if not nums:
        return ""
    total = nums[0]
    p = 1
    lines = []
    for _ in range(total):
        n = nums[p]
        k = nums[p + 1]
        p += 2
        grid = nums[p:p + n * n]
        p += n * n
        pairs = []
        for _ in range(k):
            pairs.append((nums[p] * n + nums[p + 1],
                          nums[p + 2] * n + nums[p + 3]))
            p += 4
        sol = solve_one(n, grid, pairs)
        for r in range(n):
            lines.append(" ".join(map(str, sol[r * n:(r + 1) * n])))
    return "\n".join(lines) + "\n"


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    names = []
    if os.path.isdir(in_dir):
        names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    if names:
        for name in names:
            with open(os.path.join(in_dir, name), "rb") as fh:
                text = fh.read().decode()
            os.makedirs(out_dir, exist_ok=True)
            out_name = name[:-3] + ".out"
            with open(os.path.join(out_dir, out_name), "w") as fh:
                fh.write(run_batch(text))
    else:  # manual run: stdin to stdout
        sys.stdout.write(run_batch(sys.stdin.buffer.read().decode()))


if __name__ == "__main__":
    main()
