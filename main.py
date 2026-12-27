import os
import sys

sys.setrecursionlimit(10000)
D = 4096


def waterfill_w(U, sets, es_idx, rate):
    # Dual weights: raise w_e at rate 1/deg(e); when a set becomes tight
    # (sum of w over it = 1), freeze its elements. Feasible dual solution.
    M = len(sets)
    ss = [0.0] * M
    sr = [0.0] * M
    active = [True] * U
    nact = U
    for si, s in enumerate(sets):
        tot = 0.0
        m = s
        while m:
            b = m & -m
            tot += rate[b.bit_length() - 1]
            m ^= b
        sr[si] = tot
    tcur = 0.0
    freeze = [0.0] * U
    while nact:
        bt = 1e18
        bs = -1
        for si in range(M):
            r = sr[si]
            if r > 1e-12:
                t = (1.0 - ss[si]) / r
                if t < bt:
                    bt = t
                    bs = si
        if bs < 0:
            break
        tcur += bt
        ss = [a + b * bt for a, b in zip(ss, sr)]
        m = sets[bs]
        while m:
            b = m & -m
            e = b.bit_length() - 1
            m ^= b
            if active[e]:
                active[e] = False
                nact -= 1
                freeze[e] = tcur
                for si in es_idx[e]:
                    sr[si] -= rate[e]
    return [rate[e] * freeze[e] for e in range(U)]


def polish(U, sets, es_idx, conflict, w, max_transfers=16):
    # Integer dual weights (set sums <= D), improved by coordinate ascent
    # plus weight transfers: halve a heavy element, refill its neighbours.
    iw = [int(x * D) for x in w]
    slack = [0] * len(sets)
    for si, s in enumerate(sets):
        m = s
        tot = 0
        while m:
            b = m & -m
            tot += iw[b.bit_length() - 1]
            m ^= b
        slack[si] = D - tot
    get = slack.__getitem__
    for si in range(len(sets)):
        if slack[si] < 0:
            m = sets[si]
            be = -1
            bv = -1
            while m:
                b = m & -m
                e = b.bit_length() - 1
                if iw[e] > bv:
                    bv = iw[e]
                    be = e
                m ^= b
            dec = -slack[si]
            if dec > bv:
                dec = bv
            iw[be] -= dec
            for sj in es_idx[be]:
                slack[sj] += dec
    order = sorted(range(U), key=lambda e: len(es_idx[e]))
    for e in order:
        r = min(map(get, es_idx[e]))
        if r > 0:
            iw[e] += r
            for si in es_idx[e]:
                slack[si] -= r
    best = iw[:]
    bestsum = sum(iw)
    neigh = []
    for e in range(U):
        nb = []
        m = conflict[e] & ~(1 << e)
        while m:
            b = m & -m
            nb.append(b.bit_length() - 1)
            m ^= b
        nb.sort(key=lambda f: len(es_idx[f]))
        neigh.append(nb)
    trans = sorted(order, key=lambda e: -iw[e])[:max_transfers]
    for e in trans:
        if iw[e] < 64:
            continue
        delta = iw[e] // 2
        iw[e] -= delta
        for si in es_idx[e]:
            slack[si] += delta
        for f in neigh[e]:
            r = min(map(get, es_idx[f]))
            if r > 0:
                iw[f] += r
                for si in es_idx[f]:
                    slack[si] -= r
        ssum = sum(iw)
        if ssum > bestsum:
            bestsum = ssum
            best = iw[:]
    return best


def make_tabs(iw, U):
    tabs = []
    for c in range(4):
        tab = [0]
        base = c * 10
        for i in range(10):
            e = base + i
            v = iw[e] if e < U else 0
            tab += [x + v for x in tab]
        tabs.append(tab)
    return tabs


def solve_one(U, sets_in):
    full = (1 << U) - 1
    if not full:
        return 0
    sets = list({s for s in sets_in if s})
    if not sets:
        return -1
    union = 0
    for s in sets:
        union |= s
    if union != full:
        return -1
    # renumber elements by degree ascending: branching element = lowest bit
    deg = [0] * U
    for s in sets:
        m = s
        while m:
            b = m & -m
            deg[b.bit_length() - 1] += 1
            m ^= b
    perm = sorted(range(U), key=lambda e: deg[e])
    newbit = [0] * U
    for i, e in enumerate(perm):
        newbit[e] = 1 << i
    nsets = []
    for s in sets:
        ns = 0
        m = s
        while m:
            b = m & -m
            ns |= newbit[b.bit_length() - 1]
            m ^= b
        nsets.append(ns)
    sets = nsets
    sizes = [s.bit_count() for s in sets]
    if max(sizes) - min(sizes) >= 4:
        kept = []
        for i in sorted(range(len(sets)), key=lambda i: -sizes[i]):
            s = sets[i]
            for t in kept:
                if s | t == t:
                    break
            else:
                kept.append(s)
        sets = kept
    M = len(sets)
    es_idx = [[] for _ in range(U)]
    cover_mask = [0] * U
    for si, s in enumerate(sets):
        m = s
        while m:
            b = m & -m
            e = b.bit_length() - 1
            es_idx[e].append(si)
            cover_mask[e] |= 1 << si
            m ^= b
    conflict = [0] * U
    for e in range(U):
        c = 0
        for si in es_idx[e]:
            c |= sets[si]
        conflict[e] = c
    # greedy upper bound
    u = full
    ub = 0
    while u:
        keys = [(s & u).bit_count() for s in sets]
        u &= ~sets[keys.index(max(keys))]
        ub += 1
    rate = [1.0 / len(es_idx[e]) for e in range(U)]
    w = waterfill_w(U, sets, es_idx, rate)
    if -(-int(sum(w) * D) // D) >= ub:
        return ub
    iw = polish(U, sets, es_idx, conflict, w, 12)
    t0, t1, t2, t3 = make_tabs(iw, U)
    Wfull = t0[full & 1023] + t1[(full >> 10) & 1023] + t2[(full >> 20) & 1023] + t3[full >> 30]
    lb = -(-Wfull // D)
    if ub == lb:
        return ub
    slack = [D - (t0[s & 1023] + t1[(s >> 10) & 1023] + t2[(s >> 20) & 1023] + t3[s >> 30])
             for s in sets]
    cand = []
    for e in range(U):
        lst = [(slack[si], sets[si], 1 << si) for si in es_idx[e]]
        lst.sort()
        cand.append(lst)
    maxsz = max(s.bit_count() for s in sets)
    by_slack = sorted(range(M), key=lambda si: slack[si])

    # Decision search: can u be covered by k sets whose total dual waste
    # (sum of D - W(set & uncovered-at-choice)) is at most budget?
    # Exclusion branching on the lowest uncovered element.
    def dfs(u, k, budget, avail, cand=cand, cover_mask=cover_mask,
            conflict=conflict, t0=t0, t1=t1, t2=t2, t3=t3,
            maxsz=maxsz, slack=slack):
        if k == 1:
            a = avail
            m = u
            while m:
                b = m & -m
                a &= cover_mask[b.bit_length() - 1]
                if not a:
                    return False
                m ^= b
            while a:
                b = a & -a
                if slack[b.bit_length() - 1] <= budget:
                    return True
                a ^= b
            return False
        cs = cand[(u & -u).bit_length() - 1]
        if k == 2:
            for sl, s, bit in cs:
                if sl > budget:
                    break
                if not avail & bit:
                    continue
                su = s & u
                waste = D - (t0[su & 1023] + t1[(su >> 10) & 1023]
                             + t2[(su >> 20) & 1023] + t3[su >> 30])
                if waste > budget:
                    continue
                a = avail
                m = u ^ su
                while m:
                    b = m & -m
                    a &= cover_mask[b.bit_length() - 1]
                    if not a:
                        break
                    m ^= b
                rem = budget - waste
                while a:
                    b = a & -a
                    if slack[b.bit_length() - 1] <= rem:
                        return True
                    a ^= b
            return False
        if u.bit_count() > k * maxsz:
            return False
        # packing bound: elements pairwise sharing no set need distinct sets
        c = 0
        m = u
        while m:
            b = m & -m
            c += 1
            if c > k:
                return False
            m &= ~conflict[b.bit_length() - 1]
        for sl, s, bit in cs:
            if sl > budget:
                break
            if not avail & bit:
                continue
            avail ^= bit
            su = s & u
            waste = D - (t0[su & 1023] + t1[(su >> 10) & 1023]
                         + t2[(su >> 20) & 1023] + t3[su >> 30])
            if waste > budget:
                continue
            nu = u ^ su
            if not nu:
                return True
            if dfs(nu, k - 1, budget - waste, avail):
                return True
        return False

    for k in range(lb, ub):
        budget = k * D - Wfull
        avail = 0
        for si in by_slack:
            if slack[si] > budget:
                break
            avail |= 1 << si
        if dfs(full, k, budget, avail):
            return k
    return ub


def solve(data):
    nums = list(map(int, data.split()))
    if not nums:
        return ""
    idx = 1
    out = []
    for _ in range(nums[0]):
        U = nums[idx]
        M = nums[idx + 1]
        idx += 2
        sets = []
        for _ in range(M):
            k = nums[idx]
            idx += 1
            s = 0
            for _ in range(k):
                s |= 1 << nums[idx]
                idx += 1
            sets.append(s)
        out.append(str(solve_one(U, sets)))
    return "\n".join(out) + "\n"


def main():
    # make.fun graders: /input/<id>.in -> /output/<id>.out; else argv/stdin
    try:
        names = os.listdir("/input")
    except OSError:
        names = []
    name = None
    for nm in names:
        if nm.endswith(".in"):
            name = nm
            break
    if name is not None:
        with open("/input/" + name, "rb") as f:
            data = f.read()
        res = solve(data)
        os.makedirs("/output", exist_ok=True)
        with open("/output/" + name[:-3] + ".out", "w") as f:
            f.write(res)
    elif len(sys.argv) > 2:
        with open(sys.argv[1], "rb") as f:
            data = f.read()
        with open(sys.argv[2], "w") as f:
            f.write(solve(data))
    else:
        sys.stdout.write(solve(sys.stdin.buffer.read()))


if __name__ == "__main__":
    main()
