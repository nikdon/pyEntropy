"""The conventions that the public names of pyentrp share."""

import ast
import dataclasses
import importlib
import importlib.util
import inspect
import math
import pickle
import subprocess
import sys
import unittest
import warnings
from enum import StrEnum
from functools import partial
from graphlib import TopologicalSorter
from pathlib import Path
from typing import Generic, Protocol

import numpy as np

import pyentrp as pe
from pyentrp import compositions
from pyentrp.measures.slope import slope_pattern_entropy

SERIES = np.random.default_rng(0).standard_normal(300)
CONSTANT = np.full(100, 3.0)

# Keywords that a call of a named measure can take, with values that float32 holds exactly
OPTIONS = {
    "amplitude_aware_permutation_entropy": {"order": 3, "delay": 1, "amplitude": 0.5},
    "approximate_entropy": {"m": 2, "tolerance": 0.25},
    "bubble_entropy": {"m": 3, "delay": 1},
    "corrected_conditional_entropy": {"levels": 4, "max_length": 3},
    "cosine_similarity_entropy": {"m": 2, "tolerance": 0.0625, "delay": 1},
    "dispersion_entropy": {"classes": 4, "m": 2, "delay": 1},
    "distribution_entropy": {"m": 2, "delay": 1, "bins": 32},
    "fuzzy_entropy": {"m": 2, "tolerance": 0.25, "exponent": 2.0},
    "lempel_ziv_complexity": {},
    "permutation_entropy": {"order": 4, "delay": 2},
    "range_entropy": {"m": 2, "tolerance": 0.25},
    "reverse_dispersion_entropy": {"classes": 4, "m": 2, "delay": 1},
    "sample_entropy": {"m": 1, "tolerance": 0.25},
    "shannon_entropy": {},
    "slope_entropy": {"m": 3, "gamma": 1.0, "delta": 0.0625},
    "spectral_entropy": {"fs": 100.0, "method": "welch", "nperseg": 64, "band": (1.0, 20.0)},
    "statistical_complexity": {"order": 3, "delay": 1},
    "svd_entropy": {"m": 3, "delay": 1},
    "wavelet_entropy": {"levels": 3},
    "weighted_permutation_entropy": {"order": 3, "delay": 1},
}
# Every parameter that takes one of a few names
NAMED_OPTIONS = {
    "dispersion_entropy": ["mapping"],
    "distribution_entropy": ["bins"],
    "lempel_ziv_complexity": ["symbolize"],
    "range_entropy": ["method"],
    "reverse_dispersion_entropy": ["mapping"],
    "slope_entropy": ["frequency"],
    "spectral_entropy": ["method"],
    "wavelet_entropy": ["wavelet"],
}
# The parameters without a default
REQUIRED = {"bubble_entropy": {"m": 3}}
# A constant series is regular, except where the definition is not about regularity
NOT_ZERO_FOR_CONSTANT = {"reverse_dispersion_entropy"}

# Every statistic with settings other than the defaults
STATISTICS = (
    pe.OrdinalPatterns(order=4, delay=2),
    pe.OrdinalPatterns(order=3, delay=2, weights=pe.VarianceWeights()),
    pe.OrdinalPatterns(order=4, delay=2, weights=pe.AmplitudeWeights(amplitude=0.25)),
    pe.DispersionPatterns(classes=4, m=2, delay=2, mapping="linear", fluctuation=True),
    pe.SlopePatterns(m=4, gamma=0.5, delta=0.1),
    pe.PowerSpectrum(fs=100, method="welch", nperseg=64, band=(1, 20)),
    pe.SingularSpectrum(m=4, delay=2),
    pe.WaveletEnergy(wavelet="db2", levels=3),
    pe.DistanceHistogram(m=3, delay=2, bins="rice"),
    pe.TemplateMatching(m=1, tolerance=0.3),
    pe.FuzzyTemplateMatching(m=1, tolerance=pe.StandardDeviationTolerance(0.3, reference="derived"), exponent=3),
    pe.TemplatewiseMatching(m=1, tolerance=0.3),
)

GROUPS = {
    "composition": {"Measure", "compute_statistic", "Statistic", "FittedStatistic", "DerivedSeries"},
    "statistics of a distribution": {
        "OrdinalPatterns",
        "VarianceWeights",
        "AmplitudeWeights",
        "DispersionPatterns",
        "SlopePatterns",
        "PowerSpectrum",
        "SingularSpectrum",
        "WaveletEnergy",
        "DistanceHistogram",
    },
    "statistics of matches": {
        "TemplateMatching",
        "FuzzyTemplateMatching",
        "TemplatewiseMatching",
        "StandardDeviationTolerance",
    },
    "values of the statistics": {
        "Distribution",
        "PatternSequence",
        "TemplateMatches",
        "FuzzyTemplateMatches",
        "TemplatewiseMatches",
    },
    "functions of a distribution": {
        "shannon",
        "renyi",
        "tsallis",
        "jensen_shannon_complexity",
        "disequilibrium",
        "miller_madow",
        "chao_shen",
        "additive_smoothing",
        "james_stein",
    },
    "functions of matches": {"entropy_rate"},
    "pooling": {"mean_distribution", "pooled_counts"},
    "procedures": {
        "multiscale",
        "composite_multiscale",
        "refined_composite_multiscale",
        "hierarchical",
        "MultiscaleResult",
        "coarse_grain",
    },
    "choices of settings": {
        "BinRule",
        "CoarseGraining",
        "DispersionMapping",
        "RangeMethod",
        "SlopeFrequency",
        "SpectrumMethod",
        "Symbolization",
        "ToleranceReference",
        "Wavelet",
    },
    "kinds and statuses of values": {
        "DistributionKind",
        "DistributionStatus",
        "FuzzyStatus",
        "MultiscaleStatus",
        "SampleStatus",
        "SeriesKind",
    },
    "named measures": set(OPTIONS),
    "other": {"time_delay_embedding", "InsufficientDataError"},
}

# The composition behind a named measure, for the keywords of OPTIONS
COMPOSITIONS = {
    "amplitude_aware_permutation_entropy": (pe.OrdinalPatterns(weights=pe.AmplitudeWeights()), pe.shannon),
    "approximate_entropy": (pe.TemplatewiseMatching(tolerance=0.25), pe.entropy_rate),
    "dispersion_entropy": (pe.DispersionPatterns(classes=4, m=2), pe.shannon),
    "distribution_entropy": (pe.DistanceHistogram(bins=32), partial(pe.shannon, normalize=True)),
    "fuzzy_entropy": (pe.FuzzyTemplateMatching(tolerance=0.25), pe.entropy_rate),
    "permutation_entropy": (pe.OrdinalPatterns(order=4, delay=2), pe.shannon),
    "reverse_dispersion_entropy": (pe.DispersionPatterns(classes=4, m=2), pe.disequilibrium),
    "sample_entropy": (pe.TemplateMatching(m=1, tolerance=0.25), pe.entropy_rate),
    "slope_entropy": (pe.SlopePatterns(delta=0.0625), pe.shannon),
    "spectral_entropy": (pe.PowerSpectrum(fs=100, method="welch", nperseg=64, band=(1, 20)), pe.shannon),
    "statistical_complexity": (pe.OrdinalPatterns(), pe.jensen_shannon_complexity),
    "svd_entropy": (pe.SingularSpectrum(), pe.shannon),
    "wavelet_entropy": (pe.WaveletEnergy(levels=3), pe.shannon),
    "weighted_permutation_entropy": (pe.OrdinalPatterns(order=3, weights=pe.VarianceWeights()), pe.shannon),
}


def module_files():
    """Return the file of every module of pyentrp by its dotted name; a package has that of its `__init__.py`."""
    root = Path(pe.__file__).parent
    files = {}
    for path in sorted(root.rglob("*.py")):
        parts = path.relative_to(root).with_suffix("").parts
        files[".".join(("pyentrp", *(parts[:-1] if parts[-1] == "__init__" else parts)))] = path
    return files


def internal_imports(files):
    """Return the modules of pyentrp that each of its modules imports, read from the source."""
    imports = {}
    for module, path in files.items():
        package = module if path.name == "__init__.py" else module.rpartition(".")[0]
        names = []
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                names += [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                base = node.module or ""
                if node.level:
                    base = importlib.util.resolve_name("." * node.level + base, package)
                # `from package import x` imports the module x, or a name from the package
                submodules = [f"{base}.{alias.name}" for alias in node.names]
                names += [name if name in files else base for name in submodules]
        imports[module] = {name for name in names if name.split(".")[0] == "pyentrp"}
    return imports


def inside(module, *packages):
    """Return True if the module is one of the packages or modules of pyentrp, or lies in one of them."""
    return any(f"{module}.".startswith(f"pyentrp.{package}.") for package in packages)


def numpy_scalars(options):
    """Return the options with NumPy integers and floats in place of int and float."""
    if isinstance(options, tuple):
        return tuple(numpy_scalars(value) for value in options)
    if isinstance(options, dict):
        return {name: numpy_scalars(value) for name, value in options.items()}
    if isinstance(options, int):
        return np.int64(options)
    return np.float32(options) if isinstance(options, float) else options


class TestPublicNames(unittest.TestCase):
    def test_every_name_belongs_to_one_group(self):
        grouped = [name for group in GROUPS.values() for name in group]
        self.assertEqual(sorted(grouped), sorted(pe.__all__))

    def test_import_is_silent_and_leaves_version_2_alone(self):
        code = "import sys, pyentrp; sys.exit('pyentrp.entropy' in sys.modules)"
        result = subprocess.run(
            [sys.executable, "-W", "error", "-c", code], capture_output=True, text=True, check=False
        )
        self.assertEqual((result.returncode, result.stderr), (0, ""))

    def test_only_the_series_is_positional(self):
        """Pass everything but time_series by keyword, to named measures and procedures."""
        for name in GROUPS["named measures"] | GROUPS["procedures"] - {"MultiscaleResult"}:
            with self.subTest(name=name):
                first, *rest = inspect.signature(getattr(pe, name)).parameters.values()
                self.assertEqual(first.name, "time_series")
                self.assertEqual(first.kind, inspect.Parameter.POSITIONAL_OR_KEYWORD)
                self.assertTrue(all(p.kind is inspect.Parameter.KEYWORD_ONLY for p in rest))

    def test_no_class_inherits(self):
        """Compose, do not inherit: only exceptions and enums have a base class of substance."""
        for name in pe.__all__:
            obj = getattr(pe, name)
            if inspect.isclass(obj) and not issubclass(obj, (BaseException, StrEnum)):
                with self.subTest(name=name):
                    self.assertLessEqual(set(obj.__bases__), {object, Generic, Protocol})


class TestPackages(unittest.TestCase):
    """The rules of the source tree. The tests read the modules from the tree, so they cover a new file."""

    @classmethod
    def setUpClass(cls):
        cls.files = module_files()
        cls.imports = internal_imports(cls.files)
        cls.packages = {
            name: importlib.import_module(name)
            for name, path in cls.files.items()
            # compositions is a namespace of its own: its functions have the names of the named measures
            if path.name == "__init__.py" and name not in ("pyentrp", "pyentrp.compositions")
        }

    def assert_no_import(self, importers, forbidden):
        """Fail for each module that `importers` selects and that imports a module that `forbidden` selects."""
        for module, imported in self.imports.items():
            if importers(module):
                with self.subTest(module=module):
                    self.assertEqual(sorted(filter(forbidden, imported)), [])

    def test_no_import_cycle(self):
        TopologicalSorter(self.imports).prepare()  # raises CycleError

    def test_measures_do_not_import_each_other(self):
        def measure_file(module):
            return inside(module, "measures") and module != "pyentrp.measures"

        self.assertTrue(any(map(measure_file, self.files)))
        self.assert_no_import(measure_file, measure_file)

    def test_compositions_do_not_import_each_other(self):
        def family_file(module):
            return inside(module, "compositions") and module != "pyentrp.compositions"

        self.assertTrue(any(map(family_file, self.files)))
        self.assert_no_import(family_file, family_file)

    def test_the_parts_of_measures_do_not_depend_on_them(self):
        self.assert_no_import(
            lambda module: inside(module, "distributions", "template_matching", "measure"),
            lambda name: inside(name, "measures", "scales"),
        )

    def test_distributions_and_template_matching_are_independent(self):
        self.assert_no_import(
            lambda module: inside(module, "distributions"), lambda name: inside(name, "template_matching")
        )
        self.assert_no_import(
            lambda module: inside(module, "template_matching"), lambda name: inside(name, "distributions")
        )

    def test_nothing_depends_on_the_procedures_or_the_2_x_api(self):
        self.assert_no_import(
            lambda module: module != "pyentrp" and not inside(module, "scales"),
            lambda name: inside(name, "scales"),
        )
        self.assert_no_import(lambda module: module != "pyentrp", lambda name: inside(name, "entropy"))
        self.assert_no_import(
            lambda module: module != "pyentrp" and not inside(module, "compositions"),
            lambda name: inside(name, "compositions"),
        )

    def test_every_module_has_a_docstring(self):
        for module, path in self.files.items():
            with self.subTest(module=module):
                self.assertTrue(ast.get_docstring(ast.parse(path.read_text(encoding="utf-8"))))

    def test_every_public_name_is_in_the_package_that_defines_it(self):
        """List a name in the `__all__` of the package that defines it, and of no other one but pyentrp."""
        for name in pe.__all__:
            with self.subTest(name=name):
                obj = getattr(pe, name)
                home = ".".join(obj.__module__.split(".")[:2])  # a package, or a module at the top
                listed = [package for package, module in self.packages.items() if name in module.__all__]
                self.assertEqual(listed, [home] if home in self.packages else [])
                self.assertIs(getattr(importlib.import_module(home), name), obj)

    def test_packages_list_public_names_only(self):
        for name, package in self.packages.items():
            with self.subTest(package=name):
                self.assertLessEqual(set(package.__all__), set(pe.__all__))


class TestStatistics(unittest.TestCase):
    def test_settings_are_keyword_only(self):
        for statistic in STATISTICS:
            with self.subTest(statistic=statistic):
                parameters = inspect.signature(type(statistic)).parameters.values()
                self.assertTrue(all(p.kind is inspect.Parameter.KEYWORD_ONLY for p in parameters))

    def test_statistics_are_frozen_values_that_print_as_written(self):
        for statistic in STATISTICS:
            with self.subTest(statistic=statistic):
                setting = dataclasses.fields(statistic)[0].name
                with self.assertRaises(dataclasses.FrozenInstanceError):
                    setattr(statistic, setting, getattr(statistic, setting))
                written = eval(repr(statistic), vars(pe).copy())
                for copy in (written, pickle.loads(pickle.dumps(statistic))):
                    self.assertEqual(copy, statistic)
                    self.assertEqual(hash(copy), hash(statistic))
                self.assertNotEqual(type(statistic)(), statistic)


class TestCompositions(unittest.TestCase):
    def test_named_measure_equals_its_composition(self):
        for name, (statistic, function) in COMPOSITIONS.items():
            with self.subTest(measure=name):
                self.assertEqual(getattr(pe, name)(SERIES, **OPTIONS[name]), pe.Measure(statistic, function)(SERIES))


class TestEvaluatingFunctions(unittest.TestCase):
    def test_functions_of_a_distribution_return_a_float_and_take_options_by_keyword(self):
        distribution = pe.Distribution.from_counts([3, 1, 0])
        options = {
            pe.shannon: {"normalize": True},
            pe.renyi: {"q": 3, "normalize": True},
            pe.tsallis: {"q": 3, "normalize": True},
            pe.jensen_shannon_complexity: {},
            pe.disequilibrium: {"normalize": True},
        }
        for function, settings in options.items():
            with self.subTest(function=function.__name__):
                self.assertIs(type(function(distribution)), float)
                self.assertIs(type(function(distribution, **settings)), float)
                _, *rest = inspect.signature(function).parameters.values()
                self.assertTrue(all(p.kind is inspect.Parameter.KEYWORD_ONLY for p in rest))

    def test_entropy_rate_returns_a_float_and_has_no_options(self):
        matches = pe.compute_statistic(SERIES, pe.TemplateMatching())
        self.assertIs(type(pe.entropy_rate(matches)), float)
        self.assertEqual(len(inspect.signature(pe.entropy_rate).parameters), 1)


class TestResults(unittest.TestCase):
    def test_builtin_float(self):
        """Return a Python float, not a NumPy scalar."""
        for name, options in OPTIONS.items():
            with self.subTest(measure=name):
                self.assertIs(type(getattr(pe, name)(SERIES, **REQUIRED.get(name, {}))), float)
                self.assertIs(type(getattr(pe, name)(SERIES, **options)), float)

    def test_constant_series_gives_zero(self):
        """Give 0 for a series without any variation, with no warning."""
        for name in OPTIONS.keys() - NOT_ZERO_FOR_CONSTANT:
            with self.subTest(measure=name), warnings.catch_warnings():
                warnings.simplefilter("error")
                self.assertEqual(getattr(pe, name)(CONSTANT, **REQUIRED.get(name, {})), 0.0)

    def test_numpy_scalars_stand_for_int_and_float(self):
        """Give the same value for np.int64 and np.float32 as for int and float."""
        for name, options in OPTIONS.items():
            with self.subTest(measure=name):
                function = getattr(pe, name)
                self.assertEqual(function(SERIES, **numpy_scalars(options)), function(SERIES, **options))

    def test_float32_parameter_is_used_as_its_exact_value(self):
        """Convert a tolerance once: float32 arithmetic would round it again."""
        for name in ("sample_entropy", "approximate_entropy", "fuzzy_entropy", "range_entropy"):
            with self.subTest(measure=name):
                function, tolerance = getattr(pe, name), np.float32(0.2)
                self.assertEqual(function(SERIES, tolerance=tolerance), function(SERIES, tolerance=float(tolerance)))


class TestInvalidInput(unittest.TestCase):
    def test_empty_series(self):
        """Reject an empty series."""
        for name in OPTIONS:
            with self.subTest(measure=name):
                self.assertRaises(ValueError, getattr(pe, name), [], **REQUIRED.get(name, {}))

    def test_nan(self):
        """Reject NaN, except in shannon_entropy, where it is one more symbol."""
        series = SERIES.copy()
        series[100] = np.nan
        for name in OPTIONS.keys() - {"shannon_entropy"}:
            with self.subTest(measure=name):
                self.assertRaises(ValueError, getattr(pe, name), series, **REQUIRED.get(name, {}))
        self.assertIs(type(pe.shannon_entropy(series)), float)

    def test_complex_series(self):
        """Reject complex numbers instead of dropping their imaginary parts."""
        for name in OPTIONS.keys() - {"shannon_entropy"}:
            with self.subTest(measure=name):
                self.assertRaises(TypeError, getattr(pe, name), SERIES * 1j, **REQUIRED.get(name, {}))

    def test_masked_values(self):
        """Reject a mask, because a conversion would use the values under it."""
        series = np.ma.array(SERIES, mask=False)
        series[100] = np.ma.masked
        for name in OPTIONS:
            with self.subTest(measure=name):
                self.assertRaisesRegex(ValueError, "masked", getattr(pe, name), series, **REQUIRED.get(name, {}))
        measure = pe.compositions.permutation_entropy()
        rows = np.ma.stack([series, series])
        for batch in (rows, [series, series]):
            self.assertRaisesRegex(ValueError, "masked", measure, batch, axis=-1)
            self.assertRaisesRegex(ValueError, "masked", pe.multiscale, batch, scales=[2], measure=measure, axis=-1)
        self.assertRaisesRegex(ValueError, "masked", pe.coarse_grain, series, scale=2)
        self.assertRaisesRegex(ValueError, "masked", pe.time_delay_embedding, series, m=2, delay=1)

    def test_a_mask_without_masked_values(self):
        for name in OPTIONS:
            with self.subTest(measure=name):
                function, options = getattr(pe, name), REQUIRED.get(name, {})
                self.assertEqual(function(np.ma.array(SERIES, mask=False), **options), function(SERIES, **options))

    def test_text(self):
        """Reject text, except in shannon_entropy, where it is a symbol."""
        text = [str(value) for value in range(300)]
        for name in OPTIONS.keys() - {"shannon_entropy"}:
            for series in (text, np.array(text, dtype=object)):
                with self.subTest(measure=name, dtype=np.asarray(series).dtype):
                    self.assertRaisesRegex(
                        TypeError, "real numbers", getattr(pe, name), series, **REQUIRED.get(name, {})
                    )
        self.assertGreater(pe.shannon_entropy(text), 0)

    def test_missing_times(self):
        """Reject NaT, which a conversion would turn into a number, and accept times without a gap."""
        times = np.datetime64("2020-01-01") + np.arange(300).astype("timedelta64[D]")
        for series in (times, times - times[0]):
            self.assertEqual(pe.permutation_entropy(series), 0.0)
            gap = series.copy()
            gap[100] = "NaT"
            for name in OPTIONS.keys() - {"shannon_entropy"}:
                with self.subTest(measure=name, dtype=gap.dtype):
                    self.assertRaisesRegex(ValueError, "finite", getattr(pe, name), gap, **REQUIRED.get(name, {}))

    def test_timedelta_means_are_not_truncated(self):
        values = np.random.default_rng(0).integers(700, 1100, 500)
        times, floats = values.astype("timedelta64[ms]"), values.astype(float)
        np.testing.assert_array_equal(pe.coarse_grain(times, scale=2), pe.coarse_grain(floats, scale=2))
        options = {"measure": compositions.sample_entropy(), "scales": [1, 2, 3]}
        np.testing.assert_array_equal(pe.multiscale(times, **options), pe.multiscale(floats, **options))

    def test_derived_series_compare_and_hash_by_identity(self):
        first, second = pe.DerivedSeries(np.arange(3)), pe.DerivedSeries(np.arange(3))
        self.assertNotEqual(first, second)
        self.assertEqual(len({first, second}), 2)

    def test_boolean_settings_take_booleans(self):
        distribution = pe.Distribution.from_counts([1, 2])
        calls = [partial(f, distribution, normalize="False") for f in (pe.shannon, pe.renyi, pe.tsallis)]
        calls += [
            partial(pe.disequilibrium, distribution, normalize="False"),
            partial(pe.permutation_entropy, SERIES, normalize="False"),
            partial(pe.lempel_ziv_complexity, SERIES, normalize="False"),
            partial(pe.corrected_conditional_entropy, np.ones(10), normalize="False"),
            partial(pe.DispersionPatterns, fluctuation="False"),
            partial(pe.cosine_similarity_entropy, SERIES, zero_median="False"),
            partial(pe.multiscale, SERIES, func=np.std, scales=[1], diagnostics="False"),
        ]
        # a composition rejects the value when it is made, not when it is called
        makers = [getattr(compositions, name) for name in compositions.__all__]
        makers = [make for make in makers if "normalize" in inspect.signature(make).parameters]
        self.assertGreaterEqual(len(makers), 13)
        calls += [partial(make, normalize="False") for make in makers]
        for call in calls:
            with self.subTest(call=call), self.assertRaisesRegex(TypeError, "must be a boolean, got str"):
                call()
        self.assertEqual(
            pe.permutation_entropy(SERIES, normalize=np.True_), pe.permutation_entropy(SERIES, normalize=True)
        )

    def test_bool_is_not_an_integer(self):
        for call in (partial(pe.sample_entropy, m=True), partial(pe.multiscale, func=np.std, scales=[True, 2])):
            with self.subTest(call=call), self.assertRaisesRegex(TypeError, "must be an integer, got bool"):
                call(SERIES)

    def test_scales_is_a_sequence(self):
        with self.assertRaisesRegex(TypeError, "ordered sequence"):
            pe.multiscale(SERIES, func=np.std, scales=3)

    def test_shannon_entropy_takes_one_series(self):
        self.assertRaises(ValueError, pe.shannon_entropy, [[1, 2], [3, 4]])

    def test_unknown_named_option(self):
        """Reject a value that is not one of the options, because it might silently select another method."""
        for name, options in NAMED_OPTIONS.items():
            for option in options:
                with self.subTest(measure=name, option=option):
                    self.assertRaises(ValueError, getattr(pe, name), SERIES, **{option: "unknown"})
        measure = pe.Measure(pe.TemplateMatching(), pe.entropy_rate)
        for method in (pe.multiscale, pe.composite_multiscale, pe.refined_composite_multiscale):
            with self.subTest(method=method.__name__):
                self.assertRaises(ValueError, method, SERIES, measure=measure, scales=[1, 2], coarse_graining="unknown")

    def test_every_choice_is_a_member_or_its_string(self):
        """A string gives the result of its member, and a typo raises instead of selecting another choice."""
        patterns = pe.compute_statistic(SERIES, pe.SlopePatterns())
        calls = (
            (pe.BinRule, lambda v: pe.distribution_entropy(SERIES, bins=v)),
            (pe.CoarseGraining, lambda v: pe.coarse_grain(SERIES, scale=2, method=v).tolist()),
            (
                pe.CoarseGraining,
                lambda v: pe.multiscale(SERIES, func=pe.permutation_entropy, scales=[2], coarse_graining=v).tolist(),
            ),
            (pe.DispersionMapping, lambda v: pe.dispersion_entropy(SERIES, mapping=v)),
            (pe.RangeMethod, lambda v: pe.range_entropy(SERIES, method=v)),
            (pe.SlopeFrequency, lambda v: pe.slope_entropy(SERIES, frequency=v)),
            (pe.SlopeFrequency, lambda v: pe.compositions.slope_entropy(frequency=v)(SERIES)),
            (pe.SlopeFrequency, lambda v: slope_pattern_entropy(patterns, frequency=v)),
            (pe.SpectrumMethod, lambda v: pe.spectral_entropy(SERIES, method=v, nperseg=64)),
            (pe.Symbolization, lambda v: pe.lempel_ziv_complexity(SERIES, symbolize=v)),
            (pe.ToleranceReference, lambda v: pe.StandardDeviationTolerance(reference=v)),
            (pe.Wavelet, lambda v: pe.wavelet_entropy(SERIES, wavelet=v, levels=2)),
        )
        self.assertEqual({enum.__name__ for enum, _ in calls}, GROUPS["choices of settings"])
        for enum, call in calls:
            for member in enum:
                with self.subTest(member=member):
                    self.assertEqual(call(member), call(member.value))
            with self.subTest(choices=enum.__name__), self.assertRaises(ValueError):
                call("unknown")

    def test_statuses_of_a_result_compare_with_members(self):
        """The statuses of a multiscale result are strings, which must match the members of their enums."""
        series = [1.0, 10.0, 100.0, 1000.0, 10000.0]
        measure = pe.Measure(pe.TemplateMatching(tolerance=0.5), lambda matches: math.nan)
        status = pe.multiscale(series, measure=measure, scales=[1, 5], diagnostics=True).status
        self.assertEqual((status == pe.SampleStatus.NO_MATCHES_M).tolist(), [True, False])
        self.assertEqual((status == pe.MultiscaleStatus.TOO_SHORT).tolist(), [False, True])

    def test_error_names_the_parameter(self):
        """Say which parameter is not an integer."""
        with self.assertRaisesRegex(TypeError, "delay must be an integer, got float"):
            pe.permutation_entropy(SERIES, order=3, delay=1.5)
        with self.assertRaisesRegex(TypeError, "scale must be an integer, got str"):
            pe.multiscale(SERIES, measure=pe.Measure(pe.OrdinalPatterns(), pe.shannon), scales=["5"])


class TestWarnings(unittest.TestCase):
    def test_no_template_match_warns_once(self):
        """Warn once, however NumPy treats floating-point errors."""
        spread = [1.0, 10.0, 100.0, 1000.0, 10000.0]
        for function in (pe.sample_entropy, pe.range_entropy):
            for mode in ("ignore", "warn", "raise"):
                with self.subTest(function=function.__name__, errstate=mode):
                    with warnings.catch_warnings(record=True) as caught, np.errstate(all=mode):
                        warnings.simplefilter("always")
                        function(spread, m=1, tolerance=0.01)
                    self.assertEqual([w.category for w in caught], [RuntimeWarning])


if __name__ == "__main__":
    unittest.main()
