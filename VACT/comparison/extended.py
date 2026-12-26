"""VA with more numbers: next to its 26 gated band levels, VA also compares other features. The
decisions (borders, numbers, second look, order) stay exactly those of VA."""
from drive import *
from offline import LATE as SHOWN_LATE

class MoreMetric:
    """TissueMetric whose last columns are extra numbers, already in units of "usual change of one tissue"."""
    def __init__(self, metric, noise, between, share):
        self.m, self.k = metric, noise.size; self.share = share         # share: how much they count
        b = metric.project.shape[1]; P = np.zeros((metric.project.shape[0] + self.k, b + self.k)); P[:-self.k, :b] = metric.project
        P[-self.k:, b:] = np.eye(self.k); self.project = P
        self.nx, self.bx = noise / share, between; self.noise = np.r_[metric.noise, self.nx]
        self.between = np.r_[metric.between, between]; self.allow(metric_variation(metric))
    def allow(self, variation): self.m.allow(variation); self.one_tissue = np.r_[self.m.one_tissue, np.full(self.k, 1 / self.share)]
    def place(self, levels): return np.concatenate([self.m.place(levels[..., :-self.k]), levels[..., -self.k:]], -1)
    fit, change = TissueMetric.fit, TissueMetric.change
def metric_variation(m): return cfg.TISSUE_VARIATION

class MoreTracker(TissueTracker):
    def __init__(self, noise, extra, table, share, settings=None):
        self.extra, self.table, self.share = extra, table, share; super().__init__(noise, settings=settings)
        self._metric = MoreMetric(self._metric, table["noise"], table["between"], share); self.set_sensitivity(self._s["TISSUE_SENSITIVITY"]); self.reset()
    def _gate(self, levels): return np.r_[super()._gate(levels), self.extra[min(self.frame, len(self.extra) - 1)]]

def run_tracker(tr, va):
    h, n = tr.heard, tr.n; live = np.zeros(n, int)
    for t in range(n):
        slow = h.slow[t]; va.step(h.levels[t], bool(h.lost[t]), None if np.isnan(slow) else slow)
        if t >= LATE: live[t - LATE] = max(va._labels[t - LATE], 0)
    lab = np.maximum(va.labels[:n].astype(int), 0); live[n - LATE:] = lab[n - LATE:]
    return lab, live
