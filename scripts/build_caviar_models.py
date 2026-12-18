"""Build and cache the Caviar effective models over a grid of ``eps_p``.

**Runs locally, on CPU** (Caviar, no GPU, no cluster). For each ``eps_p`` it
writes ``<results>/caviar_models_eps_p<eps_p>.pkl`` in the format of
``RWA/notebooks/sweep_alpha_RWA_caviar.ipynb``'s cache
(``{"orders", "eps_p", "models": {alpha_sq: {set-up: model}}}``), with the same
set-ups as that notebook's ``build_models``, so either can read the other's
files. An ``eps_p`` whose file exists is skipped, unless ``--redo-opt``:
then only its ``caviar_opt*`` set-ups are rebuilt (``shift_a*`` searched
again, e.g. after a change to ``compensating_shift_a``) and the file is
rewritten with the others kept.

The ``(eps_p, alpha_sq)`` points are independent and run in ``--workers``
processes (each holds ~400 MB).

Example, in the background:

    nohup python scripts/build_caviar_models.py --workers 3 > build_caviar.log 2>&1 &
"""

import argparse
import dataclasses
import pathlib
import pickle
import sys
import time
import types
from concurrent.futures import ProcessPoolExecutor, as_completed

ORDERS = dict(expansion=7, rwa_order=5, dressing_order=3)
REPO = pathlib.Path(__file__).resolve().parents[1]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--eps-p", type=float, nargs="+",
                   default=[0.02, 0.05, 0.2, 0.3, 0.5, 0.7, 0.9, 1.1, 1.3])
    p.add_argument("--alpha-sq", type=float, nargs="+", default=[2.0, 3.0, 4.0, 5.0, 6.0])
    p.add_argument("--results", type=pathlib.Path, default=REPO / "results")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--redo-opt", action="store_true",
                   help="rebuild only the caviar_opt* set-ups of existing files")
    return p.parse_args()


def _import_caviar():
    # floquet_lindblad imports dynamiqs at import time; a stub is enough off the
    # cluster (as in tests/test_ats_caviar.py).
    try:
        import dynamiqs  # noqa: F401
    except ModuleNotFoundError:
        stub = types.ModuleType("dynamiqs")
        stub.set_precision = lambda *_args, **_kwargs: None
        sys.modules["dynamiqs"] = stub
    sys.path.insert(0, str(REPO / "src"))
    from floquet_lindblad.models import ats_caviar

    return ats_caviar


def build_opt_models(alpha_sq, eps_p):
    """The ``caviar_opt*`` set-ups at one point: Caviar at its own ``shift_a*``, and two knockouts."""
    ac = _import_caviar()
    sympy_keys = set(ac.NAMED_TERMS.values())
    sympy_keys |= {(n, m, q, p) for (m, n, p, q) in sympy_keys} | {(0, 0, 0, 0)}
    kw = dict(alpha_sq=alpha_sq, epsilon_p=eps_p)
    shift_opt = ac.compensating_shift_a(expansion=ORDERS["expansion"], rwa_order=ORDERS["rwa_order"], **kw)
    opt = ac.effective_lindbladian(**ORDERS, shift_a=shift_opt, name=f"caviar_shift_{shift_opt:.4f}", **kw)
    p = opt.params
    bare = ((p["kappa_1"], "a", (((0, 1, 0, 0), 1.0),)), (p["kappa_b"], "b", (((0, 0, 0, 1), 1.0),)))
    return {
        "caviar_opt": opt,
        "caviar_opt_bare_diss": dataclasses.replace(opt, jumps=bare, name="caviar_opt_bare_diss"),
        "caviar_opt_sympy_terms": dataclasses.replace(
            opt, terms=tuple(kv for kv in opt.terms if kv[0] in sympy_keys), name="caviar_opt_sympy_terms"),
    }


def build_models(alpha_sq, eps_p):
    """Every set-up's model at one point, as ``build_models`` in sweep_alpha_RWA_caviar.ipynb."""
    ac = _import_caviar()
    kw = dict(alpha_sq=alpha_sq, epsilon_p=eps_p)
    sympy_full = ac.effective_lindbladian(expansion=3, rwa_order=2, nonlinearity="cubic",
                                          dissipators="bare", name="sympy_RWA_full", **kw)
    caviar = {s: ac.effective_lindbladian(**ORDERS, shift_a=s, name=f"caviar_shift_{s:.4f}", **kw)
              for s in (0.0, 1.0)}
    return {"sympy_RWA_full": sympy_full, "caviar_shift0": caviar[0.0], "caviar_shift1": caviar[1.0],
            **build_opt_models(alpha_sq, eps_p)}


def _timed(build, alpha_sq, eps_p):
    t0 = time.time()
    return build(alpha_sq, eps_p), time.time() - t0


def main():
    args = parse_args()
    _import_caviar()  # the parent unpickles the workers' models too
    path ={e: args.results / f"caviar_models_eps_p{e:g}.pkl" for e in args.eps_p}
    if args.redo_opt:
        todo = [e for e in args.eps_p if path[e].exists()]
        build = build_opt_models
        models = {}
        for e in todo:
            with open(path[e], "rb") as f:
                cache = pickle.load(f)
            assert cache["orders"] == ORDERS and set(cache["models"]) == set(args.alpha_sq), path[e]
            models[e] = cache["models"]
    else:
        todo = [e for e in args.eps_p if not path[e].exists()]
        build = build_models
        models = {e: {} for e in todo}
    for e in set(args.eps_p) - set(todo):
        print(f"eps_p = {e:g}: {path[e]} " + ("missing" if args.redo_opt else "exists") + ", skipped", flush=True)
    args.results.mkdir(exist_ok=True)

    done = {e: 0 for e in todo}
    t_start = time.time()
    with ProcessPoolExecutor(args.workers) as pool:
        futures = {pool.submit(_timed, build, a, e): (e, a) for e in todo for a in args.alpha_sq}
        for fut in as_completed(futures):
            e, a = futures[fut]
            built, dt = fut.result()
            models[e].setdefault(a, {}).update(built)
            done[e] += 1
            print(f"eps_p = {e:g}, alpha_sq = {a:g}: {dt:.0f} s "
                  f"(shift_a* = {models[e][a]['caviar_opt'].params['shift_a']:.4f}, "
                  f"a†a {dict(models[e][a]['caviar_opt'].terms)[(1, 1, 0, 0)].real:.1e}, "
                  f"{len(models[e][a]['caviar_opt'].terms)} H terms) "
                  f"[{time.time() - t_start:.0f} s elapsed]", flush=True)
            if done[e] == len(args.alpha_sq):
                with open(path[e], "wb") as f:
                    pickle.dump({"orders": ORDERS, "eps_p": e,
                                 "models": dict(sorted(models[e].items()))}, f)
                print(f"wrote {path[e]}", flush=True)


if __name__ == "__main__":
    main()
