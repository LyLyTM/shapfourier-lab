"""Exact SHAP / Fourier / formal-explanation laboratory for Boolean classifiers.

Conventions (self-contained; inspired by the abstract of arXiv:2612.40833,
which was the only part of that paper read for this lab):

* A classifier is a sign function f : {0,1}^n -> {-1,+1}, stored as a truth
  table integer ``tt`` whose bit ``x`` is 1 iff f(x) = +1.  Feature ``i``
  is bit ``i`` of ``x``.
* Fourier/Walsh-Hadamard expansion over the uniform distribution:
  f(x) = sum_S fhat(S) chi_S(x), chi_S(x) = (-1)^|x & S|,
  fhat(S) = E_x[f(x) chi_S(x)]  (exact ``Fraction``).
* SHAP means interventional SHAP under a uniform background:
  v_x(T) = E[f(x_T, X_{not T})], phi_i(x) the Shapley value of that game.
  Closed form used and cross-checked here:
      phi_i(x) = sum_{S ni i} fhat(S) chi_S(x) / |S|.
* An abductive explanation (AXp) at x is a minimal set T of features such
  that fixing x_T forces the label f(x) for every completion.
  Feature i is called *AXp-irrelevant* at x if it belongs to no AXp, and
  *globally irrelevant* if f does not depend on x_i at all (equivalently
  fhat(S) = 0 for every S containing i, equivalently influence 0).
  The abstract does not state its exact irrelevance definition, so these
  are the lab's own formalisations, stated explicitly everywhere.

Everything is exact integer / ``Fraction`` arithmetic, standard library only.
"""

from fractions import Fraction
from itertools import combinations, permutations
from math import factorial

__all__ = [
    "fval", "fourier", "walsh_int", "value", "shapley_direct",
    "shapley_fourier", "degree_profile", "linear_index", "banzhaf", "loo",
    "sufficient", "axps", "cxps", "in_some_axp", "influence",
    "globally_irrelevant", "polynomial_index", "shapley_background_p",
    "permutation_estimator_moments", "tt_of", "and_tt", "or_tt",
    "parity_tt", "majority_tt", "dictator_tt", "mux_tt", "nor_and_tt",
    "census", "census_n4_fast",
]


def fval(tt, x):
    """f(x) in {-1,+1}."""
    return 1 if (tt >> x) & 1 else -1


def _chi(S, x):
    return -1 if bin(x & S).count("1") % 2 else 1


def walsh_int(tt, n):
    """Integer Walsh sums F(S) = sum_x f(x) chi_S(x); fhat(S) = F(S)/2^n."""
    F = [fval(tt, x) for x in range(1 << n)]
    h = 1
    while h < (1 << n):
        for a in range(0, 1 << n, 2 * h):
            for j in range(a, a + h):
                u, v = F[j], F[j + h]
                F[j], F[j + h] = u + v, u - v
        h *= 2
    return F


def fourier(tt, n):
    """Exact Fourier coefficients fhat(S), S = 0..2^n-1."""
    return [Fraction(v, 1 << n) for v in walsh_int(tt, n)]


def value(tt, n, x, T):
    """v_x(T) = E[f(x_T, X_{not T})], T a set of feature indices."""
    T = set(T)
    tot, cnt = 0, 0
    for y in range(1 << n):
        if all(((y >> i) & 1) == ((x >> i) & 1) for i in T):
            tot += fval(tt, y)
            cnt += 1
    return Fraction(tot, cnt)


def shapley_direct(tt, n, x):
    """Interventional uniform-background SHAP via the subset definition."""
    phi = []
    for i in range(n):
        others = [j for j in range(n) if j != i]
        tot = Fraction(0)
        for r in range(n):
            for T in combinations(others, r):
                T = set(T)
                w = Fraction(factorial(len(T)) * factorial(n - len(T) - 1),
                             factorial(n))
                tot += w * (value(tt, n, x, T | {i}) - value(tt, n, x, T))
        phi.append(tot)
    return phi


def shapley_fourier(F, n, x):
    """phi_i(x) = sum_{S ni i} fhat(S) chi_S(x) / |S|."""
    phi = []
    for i in range(n):
        phi.append(sum(F[S] * _chi(S, x) / bin(S).count("1")
                       for S in range(1 << n) if (S >> i) & 1))
    return phi


def degree_profile(F, n, x, i):
    """a_k = sum_{S ni i, |S|=k} fhat(S) chi_S(x) for k = 1..n.

    Every attribution index that is a linear functional of the Fourier
    coefficients with weights depending only on the interaction order has
    the form sum_k w_k a_k: SHAP w_k = 1/k, Banzhaf w_k = 1/2^(k-1),
    leave-one-out w_k = 1.
    """
    a = [Fraction(0)] * (n + 1)
    for S in range(1 << n):
        if (S >> i) & 1:
            a[bin(S).count("1")] += F[S] * _chi(S, x)
    return a[1:]


def linear_index(profile, weights):
    return sum(w * a for w, a in zip(weights, profile))


def banzhaf(F, n, x):
    return [linear_index(degree_profile(F, n, x, i),
                         [Fraction(1, 2 ** (k - 1)) for k in range(1, n + 1)])
            for i in range(n)]


def loo(F, n, x):
    """Leave-one-out index sum_k a_k = (f(x) - f(x ^ e_i)) / 2."""
    return [sum(degree_profile(F, n, x, i)) for i in range(n)]


def sufficient(tt, n, x, T):
    """Fixing x_T forces label f(x) for every completion."""
    T = set(T)
    return all(fval(tt, y) == fval(tt, x)
               for y in range(1 << n)
               if all(((y >> i) & 1) == ((x >> i) & 1) for i in T))


def axps(tt, n, x):
    """All minimal sufficient sets (abductive explanations) at x."""
    res = []
    for r in range(n + 1):
        for T in combinations(range(n), r):
            T = set(T)
            if any(U <= T for U in res):
                continue
            if sufficient(tt, n, x, T):
                res.append(T)
    return res


def cxps(tt, n, x):
    """All minimal contrastive explanations: minimal T such that flipping
    a subset of T (keeping the rest) can change the label."""
    res = []
    for r in range(n + 1):
        for T in combinations(range(n), r):
            T = set(T)
            if any(U <= T for U in res):
                continue
            mask = sum(1 << i for i in T)
            if any(fval(tt, y) != fval(tt, x)
                   for y in range(1 << n) if y & ~mask == x & ~mask):
                res.append(T)
    return res


def in_some_axp(tt, n, x):
    A = axps(tt, n, x)
    return [any(i in T for T in A) for i in range(n)]


def influence(F, n, i):
    """Inf_i = sum_{S ni i} fhat(S)^2 = Pr_x[f(x) != f(x ^ e_i)]."""
    return sum(F[S] ** 2 for S in range(1 << n) if (S >> i) & 1)


def globally_irrelevant(F, n, i):
    return influence(F, n, i) == 0


def polynomial_index(tt, n, x, i):
    """Lab-constructed polynomial index vanishing exactly on AXp-irrelevant
    features:

        P_i(x) = sum_{T not containing i} suff(T + i) * (1 - suff(T)),

    where suff(T) in {0,1} is the sufficiency indicator (itself a product
    over completions, hence a polynomial in the truth-table entries).
    P_i(x) > 0 iff some minimal sufficient set contains i: if T+i is
    sufficient but T is not, a minimal sufficient subset of T+i must use i;
    conversely a minimal sufficient T+i contributes the term T.
    """
    tot = 0
    for mask in range(1 << n):
        if (mask >> i) & 1:
            continue
        T = {j for j in range(n) if (mask >> j) & 1}
        if sufficient(tt, n, x, T | {i}) and not sufficient(tt, n, x, T):
            tot += 1
    return tot


def shapley_background_p(tt, n, x, p):
    """Interventional SHAP with independent background Pr[X_i = 1] = p."""
    def v(T):
        tot = Fraction(0)
        for y in range(1 << n):
            if all(((y >> i) & 1) == ((x >> i) & 1) for i in T):
                pr = Fraction(1)
                for i in range(n):
                    if i not in T:
                        pr *= p if (y >> i) & 1 else (1 - p)
                tot += pr * fval(tt, y)
        return tot

    phi = []
    for i in range(n):
        others = [j for j in range(n) if j != i]
        tot = Fraction(0)
        for r in range(n):
            for T in combinations(others, r):
                T = set(T)
                w = Fraction(factorial(len(T)) * factorial(n - len(T) - 1),
                             factorial(n))
                tot += w * (v(T | {i}) - v(T))
        phi.append(tot)
    return phi


def permutation_estimator_moments(tt, n, x, i):
    """Mean/variance (exact) of the random-permutation marginal estimator
    of phi_i(x): draw a uniform permutation, take the marginal contribution
    of i over the features before it."""
    vals = []
    for perm in permutations(range(n)):
        T = set(perm[:perm.index(i)])
        vals.append(value(tt, n, x, T | {i}) - value(tt, n, x, T))
    mean = sum(vals) / len(vals)
    var = sum((v - mean) ** 2 for v in vals) / len(vals)
    return mean, var


# ---------------------------------------------------------------- families

def tt_of(fn, n):
    tt = 0
    for x in range(1 << n):
        if fn(x):
            tt |= 1 << x
    return tt


def and_tt(n):
    return tt_of(lambda x: x == (1 << n) - 1, n)


def or_tt(n):
    return tt_of(lambda x: x != 0, n)


def parity_tt(n):
    return tt_of(lambda x: bin(x).count("1") % 2 == 1, n)


def majority_tt(n):
    return tt_of(lambda x: 2 * bin(x).count("1") > n, n)


def dictator_tt(n, i=0):
    return tt_of(lambda x: (x >> i) & 1 == 1, n)


def mux_tt():
    """f = x_1 if x_0 = 1 else x_2 (n = 3)."""
    return tt_of(lambda x: ((x >> 1) & 1) if (x & 1) else ((x >> 2) & 1), 3)


def nor_and_tt(n):
    """f = +1 iff x_{n-1} = 0 and not all of x_0..x_{n-2} are 1.

    A decision tree with n+1 leaves.  At x = (1,...,1,0) the unique AXp is
    {0,...,n-2}, so feature n-1 is AXp-irrelevant, yet (see README)
        phi_{n-1}(x) = 1 - 2/n + 1/(n 2^{n-1})  ->  1.
    """
    return tt_of(lambda x: not (x >> (n - 1)) & 1
                 and (x & ((1 << (n - 1)) - 1)) != (1 << (n - 1)) - 1, n)


# ------------------------------------------------------------------ census

def census(n):
    """Full census over all 2^(2^n) classifiers (feasible for n <= 3).

    Returns counts keyed by (in_some_axp, phi != 0) over all (f, x, i),
    the maximum |phi_i(x)| over AXp-irrelevant features with an example,
    and the same zero-pattern counts for Banzhaf and leave-one-out.
    """
    from collections import Counter
    cnt, cnt_b, cnt_l = Counter(), Counter(), Counter()
    max_irr, max_ex = Fraction(0), None
    for tt in range(1 << (1 << n)):
        F = fourier(tt, n)
        for x in range(1 << n):
            phi = shapley_fourier(F, n, x)
            ban = banzhaf(F, n, x)
            lo = loo(F, n, x)
            rel = in_some_axp(tt, n, x)
            for i in range(n):
                cnt[(rel[i], phi[i] != 0)] += 1
                cnt_b[(rel[i], ban[i] != 0)] += 1
                cnt_l[(rel[i], lo[i] != 0)] += 1
                if not rel[i] and abs(phi[i]) > max_irr:
                    max_irr, max_ex = abs(phi[i]), (tt, x, i, phi[i])
    return {"shap": cnt, "banzhaf": cnt_b, "loo": cnt_l,
            "max_irrelevant_abs_phi": max_irr, "max_example": max_ex}


def census_n4_fast():
    """Full n = 4 census (65,536 classifiers) in integer arithmetic.

    phi_i(x) * 192 and banzhaf_i(x) * 128 are computed by Walsh transforms;
    AXps by subcube masks.  Returns the same style of summary as census().
    """
    from collections import Counter
    n, N = 4, 16
    subcube = [[0] * 16 for _ in range(16)]
    for x in range(16):
        for T in range(16):
            m = 0
            for y in range(16):
                if y & T == x & T:
                    m |= 1 << y
            subcube[x][T] = m
    order = sorted(range(16), key=lambda T: bin(T).count("1"))
    pop = [bin(S).count("1") for S in range(16)]
    cnt = Counter()
    max_irr192, max_ex = 0, None
    shap_banz_diff = 0
    for tt in range(1 << 16):
        F = walsh_int(tt, n)
        PH, BA = [], []
        for i in range(n):
            H = [F[S] * (12 // pop[S]) if (S >> i) & 1 else 0
                 for S in range(16)]
            G = [F[S] * (8 >> (pop[S] - 1)) if (S >> i) & 1 else 0
                 for S in range(16)]
            for A in (H, G):
                h = 1
                while h < 16:
                    for a in range(0, 16, 2 * h):
                        for j in range(a, a + h):
                            u, v = A[j], A[j + h]
                            A[j], A[j + h] = u + v, u - v
                    h *= 2
            PH.append(H)
            BA.append(G)
        for x in range(16):
            mins = []
            for T in order:
                if any(T & U == U for U in mins):
                    continue
                m = subcube[x][T]
                inter = tt & m
                if inter == 0 or inter == m:
                    mins.append(T)
            rel = [any((T >> i) & 1 for T in mins) for i in range(n)]
            for i in range(n):
                cnt[(rel[i], PH[i][x] != 0)] += 1
                if (PH[i][x] == 0) != (BA[i][x] == 0):
                    shap_banz_diff += 1
                if not rel[i] and abs(PH[i][x]) > max_irr192:
                    max_irr192 = abs(PH[i][x])
                    max_ex = (tt, x, i, Fraction(PH[i][x], 192))
    return {"shap": cnt,
            "max_irrelevant_abs_phi": Fraction(max_irr192, 192),
            "max_example": max_ex,
            "shap_banzhaf_zero_diffs": shap_banz_diff}
