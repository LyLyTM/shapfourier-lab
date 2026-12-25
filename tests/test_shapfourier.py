import unittest
from fractions import Fraction

from shapfourier.core import (
    axps, banzhaf, census, cxps, degree_profile, dictator_tt, fourier,
    fval, globally_irrelevant, in_some_axp, influence, linear_index, loo,
    majority_tt, mux_tt, nor_and_tt, parity_tt, permutation_estimator_moments,
    polynomial_index, shapley_background_p, shapley_direct, shapley_fourier,
    and_tt, or_tt,
)


class TestFourierShap(unittest.TestCase):
    def test_parseval_and_reconstruction_n3(self):
        for tt in range(256):
            F = fourier(tt, 3)
            self.assertEqual(sum(c * c for c in F), 1)
            for x in range(8):
                rec = sum(F[S] * (-1 if bin(x & S).count("1") % 2 else 1)
                          for S in range(8))
                self.assertEqual(rec, fval(tt, x))

    def test_shapley_fourier_matches_direct_n3(self):
        for tt in range(256):
            F = fourier(tt, 3)
            for x in range(8):
                self.assertEqual(shapley_fourier(F, 3, x),
                                 shapley_direct(tt, 3, x))

    def test_efficiency(self):
        for tt in range(256):
            F = fourier(tt, 3)
            for x in range(8):
                self.assertEqual(sum(shapley_fourier(F, 3, x)),
                                 fval(tt, x) - F[0])

    def test_dictator_and_dummy(self):
        tt = dictator_tt(3, 0)
        F = fourier(tt, 3)
        self.assertTrue(globally_irrelevant(F, 3, 1))
        self.assertTrue(globally_irrelevant(F, 3, 2))
        for x in range(8):
            phi = shapley_fourier(F, 3, x)
            self.assertEqual(phi[1], 0)
            self.assertEqual(phi[2], 0)
            self.assertEqual(phi[0], fval(tt, x))

    def test_parity_phi(self):
        for n in range(2, 7):
            tt = parity_tt(n)
            F = fourier(tt, n)
            for x in (0, (1 << n) - 1):
                phi = shapley_fourier(F, n, x)
                self.assertTrue(all(abs(p) == Fraction(1, n) for p in phi))

    def test_and_or_phi(self):
        for n in range(2, 7):
            F = fourier(and_tt(n), n)
            self.assertEqual(shapley_fourier(F, n, (1 << n) - 1)[0],
                             Fraction((1 << n) - 1, n * (1 << (n - 1))))
            F = fourier(or_tt(n), n)
            self.assertEqual(shapley_fourier(F, n, 0)[0],
                             -Fraction((1 << n) - 1, n * (1 << (n - 1))))

    def test_majority5_phi(self):
        F = fourier(majority_tt(5), 5)
        self.assertEqual(shapley_fourier(F, 5, 31), [Fraction(1, 5)] * 5)
        self.assertEqual(shapley_fourier(F, 5, 0), [Fraction(-1, 5)] * 5)

    def test_influence_is_flip_probability(self):
        for tt in range(256):
            F = fourier(tt, 3)
            for i in range(3):
                flips = sum(1 for x in range(8)
                            if fval(tt, x) != fval(tt, x ^ (1 << i)))
                self.assertEqual(influence(F, 3, i), Fraction(flips, 8))


class TestFormalExplanations(unittest.TestCase):
    def test_mux_selector_zero_but_relevant(self):
        tt = mux_tt()
        F = fourier(tt, 3)
        # Branches agree (x1 = x2 = 0): selector phi = 0, yet in an AXp.
        self.assertEqual(shapley_fourier(F, 3, 0)[0], 0)
        self.assertTrue(in_some_axp(tt, 3, 0)[0])
        # x = (1,1,0): feature 2 AXp-irrelevant, phi_2 = -1/4.
        self.assertFalse(in_some_axp(tt, 3, 3)[2])
        self.assertEqual(shapley_fourier(F, 3, 3)[2], Fraction(-1, 4))

    def test_nor_and_family_formula(self):
        for n in range(2, 9):
            tt = nor_and_tt(n)
            x = (1 << (n - 1)) - 1
            F = fourier(tt, n)
            phi = shapley_fourier(F, n, x)
            self.assertEqual(phi[n - 1],
                             1 - Fraction(2, n) + Fraction(1, n * 2 ** (n - 1)))
            self.assertFalse(in_some_axp(tt, n, x)[n - 1])
            self.assertEqual(axps(tt, n, x), [set(range(n - 1))])

    def test_loo_vanishes_on_irrelevant_census_n3(self):
        # If flipping i alone changed the label, every sufficient set
        # would have to contain i, so i would lie in some AXp.
        for tt in range(256):
            F = fourier(tt, 3)
            for x in range(8):
                rel = in_some_axp(tt, 3, x)
                lo = loo(F, 3, x)
                for i in range(3):
                    if not rel[i]:
                        self.assertEqual(lo[i], 0)
                    self.assertEqual(lo[i],
                                     Fraction(fval(tt, x)
                                              - fval(tt, x ^ (1 << i)), 2))

    def test_polynomial_index_exact_census_n3(self):
        for tt in range(256):
            for x in range(8):
                rel = in_some_axp(tt, 3, x)
                for i in range(3):
                    self.assertEqual(polynomial_index(tt, 3, x, i) == 0,
                                     not rel[i])

    def test_axp_cxp_hitting_duality_n3(self):
        # Every AXp meets every CXp; feature in some AXp iff in some CXp
        # is false in general, but the hitting property must hold.
        for tt in range(256):
            for x in range(8):
                for A in axps(tt, 3, x):
                    for C in cxps(tt, 3, x):
                        self.assertTrue(A & C)

    def test_census_n3_counts(self):
        res = census(3)
        self.assertEqual(res["shap"][(False, True)], 1296)
        self.assertEqual(res["shap"][(False, False)], 384)
        self.assertEqual(res["shap"][(True, False)], 192)
        self.assertEqual(res["shap"][(True, True)], 4272)
        self.assertEqual(res["max_irrelevant_abs_phi"], Fraction(5, 12))
        # Banzhaf has the identical zero pattern at n = 3 ...
        self.assertEqual(res["banzhaf"], res["shap"])
        # ... leave-one-out never fires on irrelevant features.
        self.assertEqual(res["loo"][(False, True)], 0)
        self.assertEqual(res["loo"][(True, False)], 1392)


class TestLinearIndices(unittest.TestCase):
    def test_no_linear_index_exact_on_grid_n3(self):
        # Degree profiles of all (f, x, i) at n = 3.
        cases = []
        for tt in range(256):
            F = fourier(tt, 3)
            for x in range(8):
                rel = in_some_axp(tt, 3, x)
                for i in range(3):
                    cases.append((rel[i], degree_profile(F, 3, x, i)))
        grid = [Fraction(v, 2) for v in (-4, -2, -1, 0, 1, 2, 4)]
        exact = []
        loo_dir = []
        for w1 in grid:
            for w2 in grid:
                for w3 in grid:
                    if w1 == w2 == w3 == 0:
                        continue
                    w = (w1, w2, w3)
                    irr_nz = any(not r and linear_index(a, w) != 0
                                 for r, a in cases)
                    rel_z = any(r and linear_index(a, w) == 0
                                for r, a in cases)
                    if not irr_nz and not rel_z:
                        exact.append(w)
                    if not irr_nz:
                        loo_dir.append(w)
        self.assertEqual(exact, [])
        # Only the leave-one-out direction w1 = w2 = w3 avoids firing on
        # AXp-irrelevant features (within this grid).
        self.assertTrue(all(w[0] == w[1] == w[2] for w in loo_dir))
        self.assertEqual(len(loo_dir), 6)

    def test_irrelevant_profiles_span_sum_zero_plane(self):
        profs = set()
        for tt in range(256):
            F = fourier(tt, 3)
            for x in range(8):
                rel = in_some_axp(tt, 3, x)
                for i in range(3):
                    if not rel[i]:
                        a = degree_profile(F, 3, x, i)
                        self.assertEqual(sum(a), 0)
                        profs.add(tuple(a))
        self.assertEqual(len(profs), 15)


class TestBackgroundsAndSampling(unittest.TestCase):
    def test_background_p_half_matches_uniform(self):
        for tt in (0, 7, 24, 127, 200):
            for x in range(8):
                self.assertEqual(
                    shapley_background_p(tt, 3, x, Fraction(1, 2)),
                    shapley_direct(tt, 3, x))

    def test_background_p_third_max_irrelevant(self):
        max_irr = Fraction(0)
        rel_zero = 0
        for tt in range(256):
            for x in range(8):
                phi = shapley_background_p(tt, 3, x, Fraction(1, 3))
                rel = in_some_axp(tt, 3, x)
                for i in range(3):
                    if not rel[i]:
                        max_irr = max(max_irr, abs(phi[i]))
                    elif phi[i] == 0:
                        rel_zero += 1
        self.assertEqual(max_irr, Fraction(56, 81))
        self.assertEqual(rel_zero, 96)

    def test_permutation_estimator_moments(self):
        tt = nor_and_tt(4)
        x = 7
        F = fourier(tt, 4)
        phi = shapley_fourier(F, 4, x)
        for i in range(4):
            mean, var = permutation_estimator_moments(tt, 4, x, i)
            self.assertEqual(mean, phi[i])
            self.assertGreaterEqual(var, 0)
        # All four estimator variances coincide here, including the
        # AXp-irrelevant feature 3: sampling noise does not flag it.
        variances = [permutation_estimator_moments(tt, 4, x, i)[1]
                     for i in range(4)]
        self.assertEqual(variances, [Fraction(115, 1024)] * 4)


if __name__ == "__main__":
    unittest.main()
