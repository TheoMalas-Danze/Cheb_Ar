"""Bit-flip rate of the eliminated memory-only Lindbladian on the ats_rate_vs_alpha_all grid, against the full ATS.

Usage: python scripts/eliminated_memory_vs_ats.py [--N 60] [--two-mode] [--out results/eliminated_memory_vs_ats.pkl]
CPU only (numpy/scipy); see eliminated_memory_rates.py for the model.
"""

import argparse
import pathlib
import pickle
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from eliminated_memory_rates import rate_eliminated, rate_two_mode  # noqa: E402

REPO = pathlib.Path(__file__).resolve().parents[1]


def load(name):
    with open(REPO / "results" / f"{name}.pkl", "rb") as f:
        return pickle.load(f)


def ats_rates():
    """{(alpha_sq, eps_p): dict(rate, rel, ok)}, as results/ats_rate_vs_alpha_all.png (steady_state_nbar.ipynb)."""
    R1, R2, R3 = (load(n) for n in ("sweep_alpha_eps_rate_rule", "sweep_alpha_eps_rate_rule_round2",
                                    "sweep_alpha_eps_rate_rule_round3"))
    FT, FF, FS = load("front_test_a4_6"), load("front_full_grid"), load("front_small_cats")

    def last(o):
        h = (o or {}).get("history") or []
        if not h:
            return None
        ch = next((x["change"] for x in reversed(h) if x["change"] is not None), None)
        return h[-1]["rate"], None if ch is None else abs(ch)

    rows = {}
    for k in list(R1) + list(FS):
        key = (round(float(k[0]), 3), round(float(k[1]), 3))
        acc = next((o for o in (FS.get(k), FF.get(k), FT.get(k), R3.get(k), R2.get(k), R1.get(k))
                    if (o or {}).get("accepted")), None)
        if acc is not None:
            rows[key] = dict(rate=acc["history"][-1]["rate"], rel=0.0, ok=True)
            continue
        old = next((last(R[k]) for R in (R3, R2, R1) if last(R.get(k))), None)
        cands = [c for c in (last(FS.get(k)), last(FF.get(k)), old) if c is not None]
        best = min(cands, key=lambda c: c[1] if c[1] is not None else float("inf"))
        rel = max([best[1] or 0.0] + [abs(c[0] / best[0] - 1) for c in cands if c is not best])
        rows[key] = dict(rate=best[0], rel=rel, ok=False)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--N", type=int, default=80)
    ap.add_argument("--N-check", type=int, default=100, help="second truncation (cells alpha_sq >= 6.5 only)")
    ap.add_argument("--two-mode", action="store_true", help="also the two-mode H_eff (slower)")
    ap.add_argument("--D-a", action="store_true", help="add the second-order memory shift D_a n_a (ats._rwa_shifts)")
    ap.add_argument("--D-b", action="store_true", help="add the second-order buffer shift D_b n_b (ats._rwa_shifts)")
    ap.add_argument("--extra", default="", help="extra cells without ATS rate, 'a:e,a:e' (e.g. 6.5:0.9,7:0.9)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    if args.out is None:
        args.out = str(REPO / "results" / f"eliminated_memory_vs_ats{'_Da' if args.D_a else ''}{'_Db' if args.D_b else ''}.pkl")
    ats = ats_rates()
    for c in filter(None, args.extra.split(",")):
        a, e = (round(float(x), 3) for x in c.split(":"))
        ats.setdefault((a, e), dict(rate=np.nan, rel=np.nan, ok=False))
    kw = dict(D_a_on=args.D_a, D_b_on=args.D_b)
    out = {}
    for k in sorted(ats):
        a, e = k
        t = time.time()
        row = dict(ats=ats[k])
        row["SFS"], lam, p = rate_eliminated(a, e, N=args.N, **kw)
        row["lam"] = lam
        row["SFS_check"] = rate_eliminated(a, e, N=args.N_check, **kw)[0] if a >= 6.5 else np.nan
        row["sym"], _, _ = rate_eliminated(a, e, N=args.N, ordering="sym", **kw)
        row["no_kappa1"], _, _ = rate_eliminated(a, e, N=args.N, kappa_1_on=False, **kw)
        row["chi0"], _, _ = rate_eliminated(a, e, N=args.N, chi_scale=0.0, **kw)
        if args.two_mode:
            row["two_mode"], _, _ = rate_two_mode(a, e, Na=args.N, Nb=12)
        row["params"] = p
        out[k] = row
        print(f"({a:4.1f},{e:3.1f}) ATS {ats[k]['rate']:.3e}  elim {row['SFS']:.3e} (N{args.N_check} "
              f"{row['SFS_check'] / row['SFS'] - 1:+.1e}, sym {row['sym'] / row['SFS'] - 1:+.1e})  "
              f"chi=0 {row['chi0']:.3e}  no k1 {row['no_kappa1']:.3e}"
              + (f"  two-mode {row['two_mode']:.3e}" if args.two_mode else "")
              + f"  ratio elim/ATS {row['SFS'] / ats[k]['rate']:.3g}  [{time.time() - t:.1f}s]", flush=True)
        with open(args.out, "wb") as f:
            pickle.dump(out, f)


if __name__ == "__main__":
    main()
