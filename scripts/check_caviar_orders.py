"""Convergence of the Caviar effective Hamiltonian in its expansion and RWA orders.

**Runs locally, on CPU.** At a few ``(eps_p, alpha_sq)`` points, rebuilds the
effective Hamiltonian at ``shift_a*`` (read from
``<results>/caviar_models_eps_p<eps_p>.pkl``, built at
``scripts/build_caviar_models.py``'s orders) at higher ``expansion`` and
``rwa_order`` and compares it with the reference orders: the leftover ``a†a``
(how far ``shift_a*`` would move, ``c / D_a``) and the relative change of the
largest terms on the cat. Each run gets its own process, so one that runs out
of memory or time is reported and the next goes on.

Writes ``<results>/caviar_order_check.pkl``:
``{(eps_p, alpha_sq, expansion, rwa_order): {"terms", "seconds"} or {"error"}}``.
"""

import argparse
import pathlib
import pickle
import time
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool

import numpy as np

from build_caviar_models import ORDERS, REPO, _import_caviar

REF = (ORDERS["expansion"], ORDERS["rwa_order"])


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--eps-p", type=float, nargs="+", default=[0.1, 0.7, 1.3])
    p.add_argument("--alpha-sq", type=float, nargs="+", default=[6.0])
    p.add_argument("--orders", nargs="+", default=["9,5", "11,5", "7,6", "7,7"],
                   help="expansion,rwa_order pairs checked against the reference")
    p.add_argument("--results", type=pathlib.Path, default=REPO / "results")
    p.add_argument("--time-limit", type=float, default=1800.0, help="per Caviar run, s")
    p.add_argument("--max-product", type=float, default=5e7,
                   help="Caviar's maximum_product_size (memory guard)")
    p.add_argument("--n-top", type=int, default=20, help="largest terms compared")
    return p.parse_args()


def run_point(eps_p, alpha_sq, shift_a, expansion, rwa_order, time_limit, max_product):
    ac = _import_caviar()
    t0 = time.time()
    terms, params = ac.effective_hamiltonian(
        expansion=expansion, rwa_order=rwa_order, alpha_sq=alpha_sq, epsilon_p=eps_p,
        shift_a=shift_a, time_limit=time_limit, maximum_product_size=int(max_product))
    return {"terms": terms, "D_a": params["D_a"], "seconds": time.time() - t0}


def compare(ref, other, alpha_sq, n_top):
    """Leftover a†a / D_a, and the largest relative change among the n_top largest terms on the cat."""
    def on_cat(k, c):
        return abs(c) * alpha_sq ** ((k[0] + k[1]) / 2)

    top = sorted((k for k in ref["terms"] if k != (0, 0, 0, 0)),
                 key=lambda k: -on_cat(k, ref["terms"][k]))[:n_top]
    rel = {k: abs(other["terms"].get(k, 0) - ref["terms"][k]) / abs(ref["terms"][k]) for k in top}
    worst = max(rel, key=rel.get)
    d_shift = other["terms"].get((1, 1, 0, 0), 0).real / ref["D_a"]
    return d_shift, worst, rel[worst], np.median(list(rel.values()))


def main():
    args = parse_args()
    _import_caviar()  # the cached models unpickle here too
    orders =[REF] + [tuple(int(x) for x in o.split(",")) for o in args.orders]
    out_path = args.results / "caviar_order_check.pkl"
    out = {}
    if out_path.exists():
        with open(out_path, "rb") as f:
            out = pickle.load(f)
    for e in args.eps_p:
        with open(args.results / f"caviar_models_eps_p{e:g}.pkl", "rb") as f:
            models = pickle.load(f)["models"]
        for a in args.alpha_sq:
            shift = models[a]["caviar_opt"].params["shift_a"]
            for o in orders:
                key = (e, a, *o)
                if key in out and "error" not in out[key]:
                    continue
                try:
                    with ProcessPoolExecutor(1) as pool:
                        out[key] = pool.submit(run_point, e, a, shift, *o, args.time_limit,
                                               args.max_product).result()
                except BrokenProcessPool:
                    out[key] = {"error": "worker died (out of memory?)"}
                except Exception as exc:  # noqa: BLE001 - one order too costly must not stop the rest
                    out[key] = {"error": f"{type(exc).__name__}: {exc}"}
                with open(out_path, "wb") as f:
                    pickle.dump(out, f)
                r = out[key]
                head = f"eps_p = {e:g}, alpha_sq = {a:g}, orders {o}: "
                if "error" in r:
                    print(head + r["error"], flush=True)
                    continue
                ref = out[(e, a, *REF)]
                d_shift, worst, worst_rel, med = compare(ref, r, a, args.n_top)
                print(head + f"{r['seconds']:.0f} s, {len(r['terms'])} terms, "
                      f"leftover a†a / D_a = {d_shift:+.1e}, top-{args.n_top} terms: "
                      f"median change {med:.1e}, worst {worst_rel:.1e} ({worst})", flush=True)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
