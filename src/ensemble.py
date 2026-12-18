"""Per-condition ensemble posterior: equal-weight mixture of bootstrap-trained NPE members."""
import os, glob
import numpy as np, torch
import jetsim

TIER = 39


class Ensemble:
    def __init__(self, folder, cond):
        self.members = [torch.load(f, weights_only=False) for f in sorted(glob.glob(os.path.join(folder, f"{cond}_m*.pt")))]
        assert self.members, f"no members for {cond}"
        self.idx = self.members[0]["idx"]
        self.names = [jetsim.NAMES[i] for i in self.idx]
        self.lo = torch.tensor(jetsim.LO[self.idx], dtype=torch.float32)
        self.hi = torch.tensor(jetsim.HI[self.idx], dtype=torch.float32)
        self.cond = cond

    def _one(self, est, x, n):
        out, got = [], 0
        with torch.no_grad():
            for _ in range(30):
                try:
                    s = est.sample((int(n * 1.5) + 20,), condition=x).reshape(-1, len(self.idx))
                except AssertionError:          # rare spline inversion failure: retry in small batches
                    ok = []
                    for _ in range(20):
                        try:
                            ok.append(est.sample((50,), condition=x).reshape(-1, len(self.idx)))
                        except AssertionError:
                            pass
                    if not ok:
                        continue
                    s = torch.cat(ok)
                s = s[((s >= self.lo) & (s <= self.hi)).all(1)]
                out.append(s); got += len(s)
                if got >= n:
                    break
        s = torch.cat(out) if out else torch.empty(0, len(self.idx))
        if len(s) < n:                       # pad by resampling accepted draws (logged by callers if frequent)
            s = s[torch.randint(len(s), (n,))] if len(s) else (self.lo + (self.hi - self.lo) * torch.rand(n, len(self.idx)))
        return s[:n]

    def sample(self, x, n):
        """x: summary vector of length 156 (no one-hot) or 161 (one-hot is dropped)."""
        x = np.atleast_2d(x)[:, :156]
        x = torch.as_tensor(x, dtype=torch.float32)
        k = len(self.members)
        parts = [self._one(m["posterior"].posterior_estimator, x, n // k + (1 if j < n % k else 0)) for j, m in enumerate(self.members)]
        s = torch.cat(parts).numpy()
        return s[np.random.default_rng(0).permutation(len(s))]

    def full(self, s):
        """embed subset samples into the full parameter vector (dropped parameters at prior midpoint)."""
        out = np.tile((jetsim.LO + jetsim.HI) / 2, (len(s), 1))
        out[:, self.idx] = s
        return out


def mask(x, keep):
    x = np.array(x, dtype=np.float32, copy=True)
    for k in range(1, 4):
        if not keep[k]:
            x[..., k * TIER:(k + 1) * TIER] = 0.0
    return x
