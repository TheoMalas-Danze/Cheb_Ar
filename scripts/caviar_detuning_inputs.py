"""Caviar inputs of the memory / buffer detuning sweeps at one ``eps_p``.

**Runs locally, on CPU** (Caviar, no GPU, no cluster; ~12 s per Caviar RWA at
expansion 7, RWA order 5). Writes, under ``--results``:

- ``shift``: ``caviar_shift_a_eps_p<eps_p>.pkl``, ``{"eps_p", "shift_a": {alpha_sq: shift_a*}}``,
  the memory shift that cancels the effective ``a†a`` coefficient with the
  bare buffer at ``w_d`` (``ats_caviar.compensating_shift_a``; in units of
  the second-order ``D_a``, ``w_a = w_d/2 - shift_a* D_a``). Read by
  ``notebooks/sweeps/memory_buffer_detuning_ats.ipynb`` (labels ``mem``, ``mem+cat``).
- ``terms``: ``caviar_terms_eps_p<eps_p>.pkl``, the effective coefficients
  (``D_a`` from ``shift_a*``, ``b†b``, ``a†²a²``, ``a†a b†b``, ``b†²b²``,
  ``a†²b``, ``b†``, ``a†²``, in rad/ns) at ``shift_a*`` with the buffer at
  ``w_d`` and, with ``--a-c``, at ``delta_b = a_c alpha_sq``. Printed as a table.
- ``full-comp``: ``caviar_full_comp_eps_p<eps_p>.pkl``,
  ``{"eps_p", "chi", "cells": {alpha_sq: {...}}}``: the buffer at
  ``delta_b = -D_b + chi alpha_sq`` (``D_b`` the Caviar ``b†b`` coefficient
  at ``shift_a*``, buffer at ``w_d``; ``chi`` the cross-Kerr, 0.334 rad/ns at
  ``eps_p = 1.1``) and the memory at the ``shift_a`` that cancels ``a†a`` at
  that buffer frequency (``delta_a = -D_a``). Read by
  ``memory_buffer_detuning_ats.ipynb`` and ``memory_buffer_detuning_modes.ipynb``
  (label ``mem+Db+chi``).

The bare buffer offset ``delta_b`` (``w_b = w_d + delta_b``, as the ``detuned``
builder) is entered in Caviar as ``shift_b = -delta_b / D_b`` (second-order
``D_b``), since its builder has no ``delta_b``. ``kappa_b`` is scaled with
``eps_p`` as in the sweeps (``sin(eps_p) / sin(0.1) * KAPPA_B``).

Example (keep BLAS single-threaded, as for the other CPU pools here):

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python scripts/caviar_detuning_inputs.py full-comp --eps-p 1.1
"""

import argparse
import pathlib
import pickle
import sys
import types
from concurrent.futures import ProcessPoolExecutor

import numpy as np

ORDERS = dict(expansion=7, rwa_order=5)
EPS_P_REF = 0.1  # kappa_b = sin(eps_p) / sin(EPS_P_REF) * KAPPA_B, as the sweeps
REPO = pathlib.Path(__file__).resolve().parents[1]
TERMS = {"b†b": (0, 0, 1, 1), "a†a": (1, 1, 0, 0), "a†a b†b": (1, 1, 1, 1), "a†²a²": (2, 2, 0, 0),
         "b†²b²": (0, 0, 2, 2), "a†²b": (2, 0, 0, 1), "b†": (0, 0, 1, 0), "a†²": (2, 0, 0, 0)}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("command", choices=("shift", "terms", "full-comp"))
    p.add_argument("--eps-p", type=float, default=1.1)
    p.add_argument("--alpha-sq", type=float, nargs="+", default=[3.0 + 0.5 * i for i in range(11)])
    p.add_argument("--chi", type=float, default=0.334,
                   help="full-comp: cross-Kerr in delta_b = -D_b + chi alpha_sq (rad/ns)")
    p.add_argument("--a-c", type=float, default=None,
                   help="terms: also at delta_b = a_c alpha_sq (rad/ns; 0.2246 at eps_p 1.1)")
    p.add_argument("--results", type=pathlib.Path, default=REPO / "results")
    p.add_argument("--workers", type=int, default=3)
    return p.parse_args()


def _import_caviar():
    # floquet_lindblad imports dynamiqs at import time; a stub is enough off the
    # cluster (as in tests/test_ats_caviar.py and build_caviar_models.py).
    try:
        import dynamiqs  # noqa: F401
    except ModuleNotFoundError:
        stub = types.ModuleType("dynamiqs")
        stub.set_precision = lambda *_args, **_kwargs: None
        sys.modules["dynamiqs"] = stub
    sys.path.insert(0, str(REPO / "src"))
    from floquet_lindblad.models import ats_caviar

    return ats_caviar


def _model_kwargs(alpha_sq, eps_p, delta_b=0.0):
    """Caviar builder kwargs at a bare buffer offset ``delta_b`` (as ``shift_b``), and the second-order params."""
    ac = _import_caviar()
    from floquet_lindblad.models.ats import KAPPA_B

    _, p0 = ac.build_caviar_hamiltonian(alpha_sq=alpha_sq, epsilon_p=eps_p)
    kw = dict(alpha_sq=alpha_sq, epsilon_p=eps_p, shift_b=-delta_b / p0["D_b"],
              kappa_b=float(np.sin(eps_p) / np.sin(EPS_P_REF) * KAPPA_B))
    return kw, p0


def _terms_at(alpha_sq, eps_p, delta_b=0.0):
    """``shift_a`` cancelling ``a†a`` at the buffer offset ``delta_b``, and the effective coefficients there."""
    ac = _import_caviar()
    kw, p0 = _model_kwargs(alpha_sq, eps_p, delta_b)
    shift_a = float(ac.compensating_shift_a(**ORDERS, **kw))
    terms, _ = ac.effective_hamiltonian(**ORDERS, shift_a=shift_a, **kw)
    coef = {name: complex(terms.get(key, 0)).real for name, key in TERMS.items()}
    return dict(alpha_sq=alpha_sq, delta_b=float(delta_b), shift_a=shift_a, D_a_cav=shift_a * p0["D_a"],
                D_a_2nd=p0["D_a"], D_b_2nd=p0["D_b"], terms=coef, n_cat=coef["b†"] / coef["a†²b"])


def _shift(args):
    alpha_sq, eps_p = args
    return alpha_sq, _terms_at(alpha_sq, eps_p)["shift_a"]


def _terms(args):
    alpha_sq, eps_p, delta_b = args
    return _terms_at(alpha_sq, eps_p, delta_b)


def _full_comp(args):
    alpha_sq, eps_p, chi = args
    D_b_cav = _terms_at(alpha_sq, eps_p)["terms"]["b†b"]
    out = _terms_at(alpha_sq, eps_p, -D_b_cav + chi * alpha_sq)
    out["D_b_cav"] = D_b_cav
    return alpha_sq, out


def main():
    args = parse_args()
    e = args.eps_p
    args.results.mkdir(exist_ok=True)
    with ProcessPoolExecutor(args.workers) as ex:
        if args.command == "shift":
            res = dict(ex.map(_shift, [(a, e) for a in args.alpha_sq]))
            for a, s in res.items():
                print(f"alpha_sq {a:g}: shift_a* = {s:.10f}", flush=True)
            path = args.results / f"caviar_shift_a_eps_p{e:g}.pkl"
            data = {"eps_p": e, "shift_a": res}
        elif args.command == "terms":
            jobs = [(a, e, 0.0) for a in args.alpha_sq]
            if args.a_c is not None:
                jobs += [(a, e, args.a_c * a) for a in args.alpha_sq]
            res = list(ex.map(_terms, jobs))
            print(f"{'alpha_sq':>8} {'delta_b':>8} {'D_a':>8} " + " ".join(f"{n:>9}" for n in TERMS))
            for r in res:
                print(f"{r['alpha_sq']:8g} {r['delta_b']:8.4f} {r['D_a_cav']:8.4f} "
                      + " ".join(f"{r['terms'][n]:9.5f}" for n in TERMS), flush=True)
            path = args.results / f"caviar_terms_eps_p{e:g}.pkl"
            data = {"eps_p": e, "a_c": args.a_c, "rows": res}
        else:
            res = dict(ex.map(_full_comp, [(a, e, args.chi) for a in args.alpha_sq]))
            for a, r in res.items():
                c = r["terms"]
                print(f"alpha_sq {a:g}: delta_b {r['delta_b']:.4f}, shift_a {r['shift_a']:.5f} "
                      f"(D_a {r['D_a_cav']:+.4f}), a†a {c['a†a']:+.1e}, b†b {c['b†b']:+.4f}, "
                      f"cross {c['a†a b†b']:+.4f}, n_cat {r['n_cat']:.3f}, buffer detuning at the cat "
                      f"{c['b†b'] + c['a†a b†b'] * r['n_cat']:+.4f}", flush=True)
            path = args.results / f"caviar_full_comp_eps_p{e:g}.pkl"
            data = {"eps_p": e, "chi": args.chi, "cells": res}
    with open(path, "wb") as f:
        pickle.dump(data, f)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
