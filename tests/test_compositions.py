import importlib
import inspect
import math
import pickle
import pkgutil
import unittest

import numpy as np

import pyentrp as pe
from pyentrp import compositions
from tests.test_api_contract import COMPOSITIONS, OPTIONS, SERIES

# The compositions that no named function has: variants from the literature and a plane of two quantities
ONLY_COMPOSED = {
    "complexity_entropy_causality_plane",
    "renyi_permutation_entropy",
    "renyi_wavelet_entropy",
    "tsallis_permutation_entropy",
    "tsallis_wavelet_entropy",
}
SHARED = sorted(COMPOSITIONS)


class TestNames(unittest.TestCase):
    def test_every_function_documents_its_parameters(self):
        for name in compositions.__all__:
            with self.subTest(name=name):
                function = getattr(compositions, name)
                lines = inspect.getdoc(function).split("Parameters\n----------\n")[1].split("\n\n")[0].splitlines()
                documented = [
                    parameter.strip()
                    for line in lines
                    if not line.startswith(" ")
                    for parameter in line.split(" : ")[0].split(",")
                ]
                self.assertEqual(documented, list(inspect.signature(function).parameters))

    def test_the_package_exports_every_function_of_its_files(self):
        defined = []
        for info in pkgutil.iter_modules(compositions.__path__, f"{compositions.__name__}."):
            module = importlib.import_module(info.name)
            for name, obj in vars(module).items():
                if inspect.isfunction(obj) and obj.__module__ == info.name and not name.startswith("_"):
                    self.assertIs(getattr(compositions, name), obj)
                    defined.append(name)
        self.assertEqual(sorted(compositions.__all__), sorted(defined))

    def test_every_composed_named_measure_has_an_entry(self):
        """A new named measure with a statistic of its own needs a composition."""
        self.assertEqual(sorted(compositions.__all__), sorted(set(SHARED) | ONLY_COMPOSED))

    def test_the_package_exposes_the_module(self):
        self.assertIs(pe.compositions, compositions)


class TestAgreementWithNamedMeasures(unittest.TestCase):
    def test_settings_and_defaults_are_those_of_the_named_measure(self):
        for name in SHARED:
            with self.subTest(measure=name):
                _series, *settings = inspect.signature(getattr(pe, name)).parameters.values()
                composed = inspect.signature(getattr(compositions, name)).parameters.values()
                self.assertEqual(
                    [(p.name, p.default, p.kind) for p in composed],
                    [(p.name, p.default, p.kind) for p in settings],
                )

    def test_results_are_those_of_the_named_measure(self):
        for name in SHARED:
            for options in ({}, OPTIONS[name]):
                with self.subTest(measure=name, options=options):
                    measure = getattr(compositions, name)(**options)
                    self.assertEqual(measure(SERIES), getattr(pe, name)(SERIES, **options))

    def test_named_options_are_those_of_the_named_measure(self):
        cases = {
            "slope_entropy": {"frequency": "patterns"},
            "dispersion_entropy": {"mapping": "linear", "fluctuation": True, "normalize": True},
            "distribution_entropy": {"bins": "sturges", "normalize": False},
            "spectral_entropy": {"normalize": True},
        }
        for name, options in cases.items():
            with self.subTest(measure=name):
                self.assertEqual(getattr(compositions, name)(**options)(SERIES), getattr(pe, name)(SERIES, **options))


class TestValues(unittest.TestCase):
    def test_renyi_and_tsallis_permutation_entropy_by_hand(self):
        """Order 2 gives 4 rises and 2 falls, so the probabilities are 2/3 and 1/3."""
        x = [4, 7, 9, 10, 6, 11, 3]
        self.assertAlmostEqual(compositions.renyi_permutation_entropy(order=2)(x), math.log2(9 / 5))
        self.assertAlmostEqual(compositions.tsallis_permutation_entropy(order=2)(x), 4 / 9)

    def test_renyi_and_tsallis_wavelet_entropy_by_hand(self):
        """The Haar details of the two levels have the energies 4 and 16, so the probabilities are 1/5 and 4/5."""
        x = [1, -1, 1, -1, 2, 2, -2, -2]
        renyi = compositions.renyi_wavelet_entropy(wavelet="db1", levels=2)
        tsallis = compositions.tsallis_wavelet_entropy(wavelet="db1", levels=2)
        self.assertAlmostEqual(renyi(x), -math.log2(17 / 25))
        self.assertAlmostEqual(tsallis(x), 8 / 25)

    def test_normalized_values_divide_by_those_of_the_uniform_distribution(self):
        """The normalizations of Liang et al. (2015): log(m!) for Rényi and 1 - (m!)**(1 - q) over q - 1 for Tsallis."""
        x = [4, 7, 9, 10, 6, 11, 3]
        renyi = compositions.renyi_permutation_entropy(order=2, normalize=True)
        tsallis = compositions.tsallis_permutation_entropy(order=2, normalize=True)
        self.assertAlmostEqual(renyi(x), math.log2(9 / 5))
        self.assertAlmostEqual(tsallis(x), (4 / 9) / (1 / 2))

    def test_causality_plane_holds_both_coordinates(self):
        plane = compositions.complexity_entropy_causality_plane(order=4, delay=2)
        self.assertEqual(
            plane(SERIES),
            {
                "H": pe.permutation_entropy(SERIES, order=4, delay=2, normalize=True),
                "C": pe.statistical_complexity(SERIES, order=4, delay=2),
            },
        )


class TestAsMeasures(unittest.TestCase):
    def test_one_composition_gives_equal_measures(self):
        """Compose the same settings twice, and get equal measures with equal hashes, also after pickling."""
        for name in compositions.__all__:
            with self.subTest(name=name):
                first, second = (getattr(compositions, name)() for _ in range(2))
                self.assertEqual(first, second)
                self.assertEqual(hash(first), hash(second))
                copy = pickle.loads(pickle.dumps(first))
                self.assertEqual(copy, first)
                self.assertEqual(hash(copy), hash(first))

    def test_other_settings_give_unequal_measures(self):
        c = compositions
        for first, second in (
            (c.permutation_entropy(), c.permutation_entropy(normalize=True)),
            (c.permutation_entropy(), c.permutation_entropy(order=4)),
            (c.permutation_entropy(), c.weighted_permutation_entropy(order=3)),
            (c.renyi_permutation_entropy(q=2), c.renyi_permutation_entropy(q=3)),
            (c.slope_entropy(), c.slope_entropy(frequency=pe.SlopeFrequency.PATTERNS)),
        ):
            self.assertNotEqual(first, second)

    def test_q_is_checked_when_the_measure_is_made(self):
        for name in ONLY_COMPOSED - {"complexity_entropy_causality_plane"}:
            with self.subTest(measure=name), self.assertRaises(ValueError):
                getattr(compositions, name)(q=1)

    def test_unknown_frequency_is_rejected_when_the_measure_is_made(self):
        with self.assertRaises(ValueError):
            compositions.slope_entropy(frequency="unknown")

    def test_every_measure_can_be_pickled(self):
        for name in compositions.__all__:
            with self.subTest(measure=name):
                measure = getattr(compositions, name)()
                self.assertEqual(pickle.loads(pickle.dumps(measure))(SERIES), measure(SERIES))

    def test_every_measure_runs_across_scales(self):
        for name in compositions.__all__:
            with self.subTest(measure=name):
                measure = getattr(compositions, name)()
                values = pe.multiscale(SERIES, measure=measure, scales=[1, 2])
                first = values if measure.names is None else {key: values[key][0] for key in measure.names}
                np.testing.assert_equal(first if measure.names else first[0], measure(SERIES))

    def test_the_tolerance_comes_from_the_original_series(self):
        measure = pe.Measure(pe.TemplateMatching(), pe.entropy_rate)
        np.testing.assert_array_equal(
            pe.multiscale(SERIES, measure=compositions.sample_entropy(), scales=[1, 2, 3]),
            pe.multiscale(SERIES, measure=measure, scales=[1, 2, 3]),
        )


if __name__ == "__main__":
    unittest.main()
