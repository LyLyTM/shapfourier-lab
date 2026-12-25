"""Benchmark tables for shapfourier-lab.  Run: python3 -m benchmarks.bench

All numbers are exact (Fraction / integer census).  Table 2 is the full
n = 4 census over all 65,536 classifiers and takes ~30 s; the rest is fast.
"""

from collections import Counter
from fractions import Fraction

from shapfourier.core import (
    and_tt, axps, banzhaf, census, census_n4_fast, degree_profile, fourier,
    in_some_axp, linear_index, loo, majority_tt, mux_tt, nor_and_tt, or_tt,
    parity_tt, permutation_estimator_moments, polynomial_index,
    shapley_background_p, shapley_fourier,
)


def fmt(fr):
    return f"{fr} ({float(fr):.4f})" if isinstance(fr, Fraction) else str(fr)


def table1():
    print("== 1. Census n=2,3: (in some AXp, phi != 0) over all (f, x, i) ==")
    for n in (2, 3):
        res = census(n)
        c = res["shap"]
        irr = c[(False, True)] + c[(False, False)]
        print(f"n={n}: relevant&nonzero {c[(True, True)]}, "
              f"relevant&zero {c[(True, False)]}, "
              f"irrelevant&nonzero {c[(False, True)]}"
              f"/{irr} ({c[(False, True)] / irr:.1%}), "
              f"irrelevant&zero {c[(False, False)]}")
        print(f"     max |phi| on irrelevant = "
              f"{fmt(res['max_irrelevant_abs_phi'])} at {res['max_example']}")


def table2():
    print("== 2. Full census n=4 (65,536 classifiers, integer arithmetic) ==")
    res = census_n4_fast()
    c = res["shap"]
    irr = c[(False, True)] + c[(False, False)]
    print(f"relevant&nonzero {c[(True, True)]}, "
          f"relevant&zero {c[(True, False)]}, "
          f"irrelevant&nonzero {c[(False, True)]}/{irr} "
          f"({c[(False, True)] / irr:.1%}), "
          f"irrelevant&zero {c[(False, False)]}")
    print(f"max |phi| on irrelevant = {fmt(res['max_irrelevant_abs_phi'])} "
          f"at tt,x,i,phi = {res['max_example']}")
    print(f"SHAP vs Banzhaf zero-pattern disagreements: "
          f"{res['shap_banzhaf_zero_diffs']} (identical at n<=3)")


def table3():
    print("== 3. nor_and family: AXp-irrelevant feature, phi -> 1 ==")
    print("f = +1 iff x_{n-1}=0 and not all of x_0..x_{n-2} are 1; "
          "decision tree with n+1 leaves; x=(1,...,1,0), unique AXp "
          "{0,...,n-2}")
    for n in range(2, 13):
        tt = nor_and_tt(n)
        x = (1 << (n - 1)) - 1
        phi = shapley_fourier(fourier(tt, n), n, x)[n - 1]
        formula = 1 - Fraction(2, n) + Fraction(1, n * 2 ** (n - 1))
        assert phi == formula
        print(f"n={n:2d} leaves={n + 1:2d} phi_irrelevant = {fmt(phi)}")


def table4():
    print("== 4. Mux f = x_1 if x_0 else x_2: every instance ==")
    tt = mux_tt()
    F = fourier(tt, 3)
    for x in range(8):
        phi = shapley_fourier(F, 3, x)
        rel = in_some_axp(tt, 3, x)
        print(f"x={x:03b} phi={[str(p) for p in phi]} "
              f"in_axp={rel} axps={[sorted(T) for T in axps(tt, 3, x)]}")


def table5():
    print("== 5. No linear index is exact (n=3, weight grid) ==")
    cases = []
    for tt in range(256):
        F = fourier(tt, 3)
        for x in range(8):
            rel = in_some_axp(tt, 3, x)
            for i in range(3):
                cases.append((rel[i], degree_profile(F, 3, x, i)))
    grid = [Fraction(v, 2) for v in (-4, -2, -1, 0, 1, 2, 4)]
    both = only_rel_zero = exact = 0
    for w1 in grid:
        for w2 in grid:
            for w3 in grid:
                if w1 == w2 == w3 == 0:
                    continue
                w = (w1, w2, w3)
                irr_nz = any(not r and linear_index(a, w) != 0
                             for r, a in cases)
                rel_z = any(r and linear_index(a, w) == 0 for r, a in cases)
                if irr_nz and rel_z:
                    both += 1
                elif rel_z:
                    only_rel_zero += 1
                elif not irr_nz:
                    exact += 1
    print(f"342 weight vectors: {both} fail both ways, "
          f"{only_rel_zero} fail only by relevant-but-zero "
          f"(exactly the leave-one-out direction w1=w2=w3), "
          f"{exact} exact")


def table6():
    print("== 6. SHAP vs Banzhaf vs leave-one-out zero patterns, census n=3 ==")
    res = census(3)
    for name in ("shap", "banzhaf", "loo"):
        c = res[name]
        print(f"{name:8s} irrelevant&nonzero {c[(False, True)]:5d}  "
              f"relevant&zero {c[(True, False)]:5d}")


def table7():
    print("== 7. Polynomial index P_i(x): exact on census n=3 ==")
    dist = Counter()
    bad = 0
    for tt in range(256):
        for x in range(8):
            rel = in_some_axp(tt, 3, x)
            for i in range(3):
                p = polynomial_index(tt, 3, x, i)
                dist[p] += 1
                bad += (p == 0) == rel[i]
    print(f"distribution {dict(sorted(dist.items()))}, "
          f"disagreements with AXp-irrelevance: {bad}")


def table8():
    print("== 8. Non-uniform background p: census n=3 ==")
    for p in (Fraction(1, 4), Fraction(1, 3), Fraction(1, 2),
              Fraction(2, 3), Fraction(3, 4)):
        max_irr, irr_nz, rel_zero = Fraction(0), 0, 0
        for tt in range(256):
            for x in range(8):
                phi = shapley_background_p(tt, 3, x, p)
                rel = in_some_axp(tt, 3, x)
                for i in range(3):
                    if not rel[i]:
                        irr_nz += phi[i] != 0
                        max_irr = max(max_irr, abs(phi[i]))
                    elif phi[i] == 0:
                        rel_zero += 1
        print(f"p={p}: irrelevant&nonzero {irr_nz}, "
              f"max |phi| irrelevant {fmt(max_irr)}, "
              f"relevant&zero {rel_zero}")


def table9():
    print("== 9. Family scaling: phi_0 at the all-ones / all-zero point ==")
    for n in range(2, 9):
        row = []
        for name, tt, x in (("AND", and_tt(n), (1 << n) - 1),
                            ("OR", or_tt(n), 0),
                            ("PARITY", parity_tt(n), (1 << n) - 1),
                            ("MAJ", majority_tt(n), (1 << n) - 1)):
            phi = shapley_fourier(fourier(tt, n), n, x)[0]
            row.append(f"{name} {phi}")
        print(f"n={n}: " + "  ".join(row))


def table10():
    print("== 10. Sampling noise + conditional SHAP ablation ==")
    for n in range(3, 8):
        tt = nor_and_tt(n)
        x = (1 << (n - 1)) - 1
        mean, var = permutation_estimator_moments(tt, n, x, n - 1)
        print(f"nor_and n={n}: irrelevant phi = {fmt(mean)}, "
              f"permutation-estimator variance = {fmt(var)}, "
              f"sd/mean = {float(var) ** 0.5 / float(mean):.3f}")
    print("conditional SHAP, f = x_0 dictator, background x_1 = x_0 always, "
          "x=(1,1): v(empty)=0, v({0})=v({1})=v({0,1})=1 (sign scale), "
          "phi = (1/2, 1/2): the globally irrelevant feature 1 gets half "
          "the credit; interventional SHAP gives (1, 0).")


if __name__ == "__main__":
    for fn in (table1, table2, table3, table4, table5, table6, table7,
               table8, table9, table10):
        fn()
        print()
