"""The "second look": group all insertions made so far, from scratch.

While the needle moves, the tracker has to decide with very little sound. At
every pause there is time to look at all finished insertions together: which of
them are the same tissue? Early mistakes get repaired this way.

Each insertion is one row: its average sound, and how uncertain that average
is. A grouping is good if

  - the insertions inside a group are close together, measured against how much
    one tissue varies from insertion to insertion, and
  - it does not use more groups than necessary (every extra group costs).

The search starts from two groupings - the live one, and one built from scratch
by merging the closest pairs - and then moves single insertions and merges
groups as long as that improves the result. The better of the two wins.
"""
import numpy as np


def _group_fit(p, q, r, centre, between):
    """Log-likelihood of groups from their running sums over insertions:
    p = sum(1/var), q = sum(x/var), r = sum(x*x/var). Works on one group or on
    many at once (last axis = directions). An empty group scores 0."""
    empty = p[..., 0] <= 0
    p = np.where(p > 0, p, 1.0)
    w = q / p
    fit = -0.5 * (r - q * w + np.log(1.0 + between * p)
                  + (w - centre) ** 2 / (between + 1.0 / p)).sum(-1)
    return np.where(empty, 0.0, fit)


def _cost(n_groups, n, new):
    """Extra groups must pay for themselves."""
    return n_groups * np.log(new) - n * np.log(n_groups + 1.0 + new)


def _polish(x, var, lab, centre, between, new, max_groups):
    """Improve `lab` (1..max_groups) step by step; returns (score, labels)."""
    n, d = x.shape
    lab = lab.copy()
    ip, iq, ir = 1.0 / var, x / var, x * x / var
    k = max_groups + 1
    p, q, r = np.zeros((k, d)), np.zeros((k, d)), np.zeros((k, d))
    np.add.at(p, lab, ip)
    np.add.at(q, lab, iq)
    np.add.at(r, lab, ir)
    size = np.bincount(lab, minlength=k)
    fit = _group_fit(p, q, r, centre, between)

    def used():
        return int((size[1:] > 0).sum())

    for _ in range(15):
        changed = False
        for i in range(n):                              # move one insertion
            g = lab[i]
            rest = _group_fit(p[g] - ip[i], q[g] - iq[i], r[g] - ir[i],
                              centre, between) if size[g] > 1 else 0.0
            joined = _group_fit(p + ip[i], q + iq[i], r + ir[i],
                                centre, between)
            groups = used() - (size[g] == 1) + (size == 0)
            value = rest + joined - fit + _cost(groups, n, new)
            value[g] = fit[g] + _cost(used(), n, new) + 1e-6
            value[0] = -np.inf
            h = int(np.argmax(value))
            if h != g:
                for total, part in ((p, ip), (q, iq), (r, ir)):
                    total[g] -= part[i]
                    total[h] += part[i]
                size[g] -= 1
                size[h] += 1
                if size[g] == 0:
                    p[g] = q[g] = r[g] = 0.0
                fit[g], fit[h] = rest, joined[h]
                lab[i] = h
                changed = True
        for g in range(1, k):                           # merge two groups
            for h in range(g + 1, k):
                if size[g] == 0 or size[h] == 0:
                    continue
                both = float(_group_fit(p[g] + p[h], q[g] + q[h], r[g] + r[h],
                                        centre, between))
                gain = both - fit[g] - fit[h] \
                    + _cost(used() - 1, n, new) - _cost(used(), n, new)
                if gain > 1e-6:
                    lab[lab == h] = g
                    for total in (p, q, r):
                        total[g] += total[h]
                        total[h] = 0.0
                    size[g] += size[h]
                    size[h] = 0
                    fit[g], fit[h] = both, 0.0
                    changed = True
        if not changed:
            break
    return float(fit[1:].sum() + _cost(used(), n, new)), lab


def _merge_from_scratch(x, var, between, max_groups):
    """Start with every insertion on its own and merge the closest pair again
    and again, until the remaining groups are clearly different."""
    n = len(x)
    c, w = x.copy(), 1.0 / var
    member = np.arange(n)
    alive = np.ones(n, dtype=bool)

    def distance(i, others):
        v = 1.0 / w[i] + 1.0 / w[others]
        return ((c[i] - c[others]) ** 2 / v
                - np.log(1.0 + 2.0 * between / v)).sum(-1)

    dist = np.full((n, n), np.inf)
    for i in range(n - 1):
        dist[i, i + 1:] = distance(i, np.arange(i + 1, n))
    while alive.sum() > 1:
        i, j = np.unravel_index(int(np.argmin(dist)), dist.shape)
        if dist[i, j] > 0 and alive.sum() <= max_groups:
            break
        c[i] = (c[i] * w[i] + c[j] * w[j]) / (w[i] + w[j])
        w[i] += w[j]
        alive[j] = False
        member[member == j] = i
        dist[j, :] = dist[:, j] = np.inf
        others = np.flatnonzero(alive & (np.arange(n) != i))
        if others.size:
            new = distance(i, others)
            dist[np.minimum(i, others), np.maximum(i, others)] = new
    _, lab = np.unique(member, return_inverse=True)
    return lab.reshape(-1) + 1


def _keep_numbers(lab, old, max_groups):
    """Give every group the number most of its insertions had before, so
    "Tissue 1" stays Tissue 1. Really new groups get the lowest free number."""
    k = max_groups + 2
    overlap = np.zeros((k, k))
    n = len(lab)
    np.add.at(overlap, (lab, old), 1.0 + 1e-3 * (n - np.arange(n)))
    overlap[0, :] = overlap[:, 0] = 0.0
    number = np.zeros(k, dtype=int)
    while overlap.max() > 0:
        g, o = np.unravel_index(int(np.argmax(overlap)), overlap.shape)
        number[g] = o
        overlap[g, :] = overlap[:, o] = 0.0
    for g in lab:                                       # in order of time
        if number[g] == 0:
            number[g] = min(set(range(1, k)) - set(number.tolist()))
    return number[lab]


def regroup(x, var, old, centre, between, new, max_groups):
    """x: (insertions, directions) average sound of every finished insertion
    var: same shape, how uncertain each average is
    old: tissue number each insertion has now (1..max_groups)
    Returns the repaired tissue numbers."""
    old = np.asarray(old, dtype=int)
    scratch = _merge_from_scratch(x, var, between, max_groups)
    best = max((_polish(x, var, start, centre, between, new, max_groups)
                for start in (old, scratch)), key=lambda result: result[0])
    return _keep_numbers(best[1], old, max_groups)
