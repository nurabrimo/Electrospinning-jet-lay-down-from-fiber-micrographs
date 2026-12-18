"""Per-condition NPE ensemble member with a validation split BY SIMULATION (no leakage).
Every simulation contributes one intact row and K tier-masked rows; train and validation sets are disjoint
in simulations, so early stopping sees genuinely unseen fields. Members differ by seed and split.
usage: train.py SIMDIR COND MEMBER OUTDIR"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch
from torch import nn
from sbi.neural_nets import posterior_nn
from sbi.inference.posteriors import DirectPosterior
from sbi.utils import BoxUniform
import jetsim
from augment import augment
from split import split, param_index

if __name__ == "__main__":
    simdir, cond, member, outdir = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "4")))
    torch.manual_seed(member); rng = np.random.default_rng(2000 + member)
    th, x, tth, tx = split(simdir, cond)
    os.makedirs(outdir, exist_ok=True)
    if member == 0:
        np.savez_compressed(os.path.join(outdir, f"{cond}_test.npz"), theta=tth, x=tx)
    perm = rng.permutation(len(th)); nv = len(th) // 10
    vi, ti = perm[:nv], perm[nv:]
    tta, txa = augment(th[ti], x[ti], rng, K=3)
    vta, vxa = augment(th[vi], x[vi], np.random.default_rng(99), K=3)
    T = lambda a: torch.tensor(a, dtype=torch.float32)
    tta, txa, vta, vxa = T(tta), T(txa), T(vta), T(vxa)
    idx = param_index(cond)
    prior = BoxUniform(T(jetsim.LO[idx]), T(jetsim.HI[idx]))
    emb = nn.Sequential(nn.Linear(x.shape[1], 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, 64))
    est = posterior_nn(model="nsf", embedding_net=emb, hidden_features=128, num_transforms=6)(tta[:5000], txa[:5000])
    opt = torch.optim.Adam(est.parameters(), lr=5e-4)
    best, best_state, wait, ep = np.inf, None, 0, 0
    maxep = int(os.environ.get("MAXEP", "1000")); patience = 30
    t0 = time.time()
    while ep < maxep and wait < patience:
        est.train()
        p = torch.randperm(len(tta))
        for b in range(0, len(p), 256):
            j = p[b:b + 256]
            loss = est.loss(tta[j], condition=txa[j]).mean()
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(est.parameters(), 5.0)
            opt.step()
        est.eval()
        with torch.no_grad():
            vl = float(torch.cat([est.loss(vta[b:b + 2048], condition=vxa[b:b + 2048]) for b in range(0, len(vta), 2048)]).mean())
        ep += 1
        if vl < best - 1e-4:
            best, wait = vl, 0
            best_state = {k: v.detach().clone() for k, v in est.state_dict().items()}
        else:
            wait += 1
        if ep % 10 == 0:
            print(f"epoch {ep} val {vl:.4f} best {best:.4f} ({time.time() - t0:.0f}s)", flush=True)
    est.load_state_dict(best_state)
    post = DirectPosterior(posterior_estimator=est, prior=prior)
    torch.save(dict(posterior=post, cond=cond, member=member, idx=idx, n_train=len(ti), n_val=len(vi), best_val=best, epochs=ep),
               os.path.join(outdir, f"{cond}_m{member}.pt"))
    print("saved", cond, member, "epochs", ep, "best val", best)
