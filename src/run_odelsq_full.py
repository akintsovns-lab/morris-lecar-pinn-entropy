"""Run ODE-LSQ on every mask in Scenarios B and C."""
import multiprocessing as mp
import sys
from time import time

sys.path.insert(0, __file__.rsplit("\\", 1)[0])
from baselines import odelsq_run


def task(c):
    sc, rho, eta, rep = c
    t0 = time()
    fn = odelsq_run(sc, rho, eta, rep)
    return sc, rho, eta, rep, fn, time() - t0


def main():
    cases = []
    for rho in (0.50, 0.20, 0.10, 0.05):
        cases.extend(("B", rho, 0.0, rep) for rep in range(10))
    for rho in (0.20, 0.05):
        for eta in (0.01, 0.05,0.10):
            cases.extend(("C", rho, eta, rep) for rep in range(10))
    with mp.Pool(processes=12) as pool:
        for row in pool.imap_unordered(task, cases):
            print(row, flush=True)


if __name__ == "__main__":
    mp.freeze_support()
    main()
