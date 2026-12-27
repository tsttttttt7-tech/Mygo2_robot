"""Step 6 of tissue clustering, the "second look": group all insertions made so far
again, from scratch.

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


class Order:
    """In which order were the tissues met? A grouping is more likely if

      - two layers with a border between them are different tissues (`border` says
        how clear that border was), and
      - the needle always meets the tissues in the same order. Every transition
        "tissue a, then b" costs something the first time. The first one that leads
        to a new tissue is free."""

    def __init__(self, visit, border, cost):
        visit = np.asarray(visit)
        self.first = np.r_[True, visit[1:] != visit[:-1]]    # begins an insertion
        self.border = np.where(self.first, 0.0, border)
        self.cost = cost

    def total(self, lab):
        before = np.where(self.first, 0, np.r_[0, lab[:-1]])
        same = before == lab
        k = int(lab.max()) + 1
        kinds = np.unique(before[~same] * k + lab[~same]).size
        return self.border[same].sum() \
            + self.cost * (kinds - np.unique(lab).size)

    def options(self, lab, i, groups):
        """The cost if layer i were in group 0, 1, 2 ...; groups: how many
        tissues there would be then."""
        k = groups.size
        before = np.where(self.first, 0, np.r_[0, lab[:-1]])
        ends = i + 1 >= lab.size or self.first[i + 1]        # last of its insertion
        other = before != lab
        other[i] = False
        if not ends:
            other[i + 1] = False
        seen = np.zeros((k, k), dtype=bool)
        seen[before[other], lab[other]] = True
        p, h = before[i], np.arange(k)
        kinds = seen.sum() + (~seen[p, h] & (h != p))
        cost = np.where(h == p, self.border[i], 0.0)
        if not ends:
            q = lab[i + 1]
            kinds = kinds + (~seen[h, q] & (h != q))
            cost = cost + np.where(h == q, self.border[i + 1], 0.0)
        return cost + self.cost * (kinds - groups)


def _polish(x, var, lab, centre, between, new, max_groups, order):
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
            groups[g] = used()
            value = rest + joined - fit
            value[g] = fit[g] + 1e-6
            value += _cost(groups, n, new) - order.options(lab, i, groups)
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
                gain = both - fit[g] - fit[h] + order.total(lab) \
                    - order.total(np.where(lab == h, g, lab)) \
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
    return float(fit[1:].sum() + _cost(used(), n, new) - order.total(lab)), lab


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


def keep_numbers(lab, old, length, max_groups):
    """Numbers on screen should stay. Every old number goes to the group that has
    most of its time now. If a group gets several, because two tissues turned out
    to be one, the older (lower) number stays - unless it was only a small part.
    Really new groups get the lowest free number."""
    k = max_groups + 2
    time = np.zeros((k, k))                            # group x old number
    np.add.at(time, (lab, old), length)
    time[:, 0] = 0.0
    goes_to = time.argmax(axis=0)
    number = np.zeros(k, dtype=int)
    for g in np.unique(lab):
        got = [o for o in range(1, k) if goes_to[o] == g and time[g, o] > 0.0]
        large = [o for o in got if time[g, o] > 0.3 * time[g].sum()]
        if got:
            number[g] = min(large) if large else max(got, key=lambda o: time[g, o])
    for g in lab:                                      # in order of time
        if number[g] == 0:
            number[g] = min(set(range(1, k)) - set(number.tolist()))
    return number[lab]


def regroup(x, var, old, length, centre, between, new, max_groups,
            visit=None, border=0.0, order_cost=0.0):
    """x: (insertions, directions) average sound of every finished insertion
    var: same shape, how uncertain each average is
    old: tissue number each insertion has now (1..max_groups)
    length: how long each insertion was
    visit: rows with the same number here are layers of one insertion
    border: how clear the border before each layer was
    order_cost: how much the order of the layers counts (see Order)
    Returns the repaired tissue numbers."""
    old = np.asarray(old, dtype=int)
    order = Order(np.arange(len(old)) if visit is None else visit,
                  np.broadcast_to(border, len(old)), order_cost)
    starts = [old, _merge_from_scratch(x, var, between, max_groups)]
    if not order.first.all():        # "first layer, second layer ..." as a start
        begin = np.maximum.accumulate(np.where(order.first,
                                               np.arange(len(old)), 0))
        starts.append(np.minimum(np.arange(len(old)) - begin + 1, max_groups))
    best = max((_polish(x, var, start, centre, between, new, max_groups, order)
                for start in starts), key=lambda result: result[0])
    return keep_numbers(best[1], old, np.asarray(length, float), max_groups)
