# Simulations

`sim_0.npz` … `sim_449.npz`: 200 simulations each (90,000 in total), produced by `src/simulate.py` with seeds 5000–5449.

Arrays in each file:

- `theta` (200 × 19): parameters, in the order of `jetsim.NAMES`
- `x` (200 × 161): summary vector (4 magnifications × 39 numbers, then a 5-number condition code)
- `cond` (200): index into `control, r1, r10, r100, r1000`
- `px` (200 × 4): pixel sizes of the four rendered magnifications, in µm
