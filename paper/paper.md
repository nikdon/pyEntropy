---
title: 'pyEntropy: entropy measures and multiscale analysis for time series in Python'
tags:
  - Python
  - time series
  - entropy
  - complexity
  - multiscale analysis
  - signal processing
authors:
  - name: Nikolay Donets
    orcid: 0009-0008-2912-6615
    affiliation: 1
affiliations:
  - index: 1
    name: Independent Researcher
date: 25 December 2026
bibliography: paper.bib
---

# Summary

How regular is a signal? Most entropy measures answer this question with one number. It is low if short stretches of the signal repeat, and high if the next value is hard to predict. Researchers use such numbers to detect epileptic seizures from brain activity, to group pulsating stars by changes in brightness, or to judge how predictable household electricity use is. pyEntropy is an open-source Python package that computes established measures of entropy and complexity. It also analyzes signals at several time scales, because signals that look equally irregular from one sample to the next may differ over longer periods. That analysis accepts measures of the package, of the researcher or of other libraries. The documentation defines each measure and states the known differences from other libraries, which helps researchers to judge whether two values are comparable.

# Statement of need

An entropy value becomes evidence only in a comparison: patients with controls, or a new study with a published one. Both values must then follow the same definition, and the name of a measure does not guarantee that. In a test of R packages for sample entropy, one deviated on physiological data because by default it analyzes the differences between successive values [@chen2019]. The same 20 series of white noise give a mean fuzzy entropy [@chen2007] of 1.37 in EntropyHub, 1.63 in NeuroKit2 and 2.15 in pyEntropy. Segment length and tolerance are equal, but each library converts the distance between segments into similarity in its own way. Documented settings of pyEntropy reproduce the other two values.

Multiscale analysis adds a further choice. It averages the series over blocks of increasing length and computes the entropy at each of these scales [@costa2002]. Sample entropy treats two segments as similar if they differ by less than a tolerance, usually a fraction of the standard deviation. Averaging lowers the standard deviation of some signals much more than that of others. It therefore matters whether the tolerance is set once, from the original series, or again at each scale. @kosciessa2020 found the fixed tolerance in more than 90% of applications in neuroscience and recommend one for each scale. Software is divided too: by default, NeuroKit2 keeps the original tolerance, whereas EntropyHub recomputes it. A multiscale result is therefore interpretable only if the study states the rule.

pyEntropy (package name `pyentrp`) [@pyentropy_zenodo] is for researchers who compare signals by their entropy and need to state exactly what they computed. It applies established measures, such as approximate [@pincus1991], sample [@richman2000], permutation [@bandt2002] and dispersion entropy [@rostaghi2016], at one or several time scales under documented rules.

# State of the field

For several needs, another package is the better choice. EntropyHub covers MATLAB, Python and Julia and includes entropies of images and of several series jointly [@flood2021]. NeuroKit2 embeds complexity measures in a workflow for physiological signals [@makowski2021]. ordpy specializes in ordinal methods [@pessa2021] and infomeasure in information theory, such as mutual information and transfer entropy [@buth2025]. AntroPy also covers fractal dimensions [@antropy], and nolds covers Lyapunov and Hurst exponents [@nolds].

The gap is a multiscale analysis that is independent of the measure. EntropyHub and NeuroKit2 provide multiscale analysis for a fixed list of their own measures, and the other Python packages named here do not provide it. The closest design is that of ComplexityMeasures.jl, which applies multiscale analysis to any measure in its library, but in Julia [@datseris2025]. pyEntropy offers this separation in Python and accepts ordinary functions as measures. Researchers thus compare established measures and their own on the same averaged series.

pyEntropy is older than EntropyHub, NeuroKit2, ordpy and nolds, so the project did not start as an alternative to them. The multiscale analysis was developed here because pyEntropy has been in use for a long time. Its design also composes with other libraries: measures from AntroPy, NeuroKit2 and EntropyHub run in its multiscale procedures. The analysis therefore does not have to be contributed to each of them.

# Software design

Comparison requires that every value has a known definition. pyEntropy therefore separates measures from multiscale procedures. A scalar measure turns one series into one number. A procedure derives new series, such as block averages, and applies a measure to each. The alternative, one implementation for each combination, grows with every addition and allows copies of a measure to differ. With the separation, a correction to a measure reaches every analysis.

Three of the four procedures accept a function of a series, with nothing to register. For example, a researcher can pass a function from another library that returns one number. The function sees only the derived series and resolves any data-dependent defaults on that series.

Other calculations depend on the original recording. For these, a measure is composed of a statistic, which is a function of a series, and a functional of its value. The statistic of sample entropy keeps the tolerance of the original series by default, as the original multiscale method does [@costa2002]. The researcher can instead request a tolerance relative to each derived series. The resulting profile can include the tolerance and the counts of similar segments at each scale.

This composition separates the computation of a statistic from the functionals applied to its value. For example, one distribution of ordinal patterns can supply both permutation entropy and statistical complexity. Refined composite analysis combines the values of a statistic across the coarse-grained series of one scale before it applies the functional. Pooling the counts of similar segments can leave fewer sample entropy estimates undefined [@wu2014]. For permutation entropy, the distributions of these series instead receive equal weight. Researchers can supply their own statistics, functionals and pooling functions through the same interface.

The design favors an explicit undefined result over a plausible number. Measures that depend on the order of the samples reject missing values, so the researcher decides how to treat gaps. A multiscale analysis marks scales with too few samples as undefined and computes the others. If sample entropy finds too few similar segments, the result is infinite or undefined, with a warning.

By default, fuzzy and slope entropy depart from their original papers. Fuzzy entropy then does not depend on the unit of the signal, and slope entropy uses pattern frequencies that sum to one. A documented setting restores the original definition in both cases.

The package limits its runtime dependencies to NumPy [@harris2020]. Installation needs no compiler, and fewer external changes affect the results. In our tests, the choice did not cost speed. In single-thread tests on one computer, pyEntropy was the fastest of the libraries compared for permutation entropy. It was also fastest for sample and fuzzy entropy of 10,000 samples, although fuzzy definitions differ. For sample entropy of 1,000 samples, AntroPy was about as fast. A script in the repository repeats the timings against AntroPy, NeuroKit2, EntropyHub and ordpy. In return, the package maintains routines that larger libraries provide. For measures that compare all pairs of segments, the running time grows roughly with the square of the series length.

Automated tests apply the same conventions to every public measure and fail until a new one is included. For most measures, they also compare the result with a direct implementation of the definition, which reveals an optimization that changes values. Comparison with other libraries runs on demand, which keeps them out of the dependencies. Where the definitions match, the compared results agree within $10^{-12}$.

# Research impact statement

In publications found by full-text search, other authors use pyEntropy in two roles. In the first, entropy is the input for a further step: detecting epileptic seizures [@wu2020], estimating energy expenditure [@amarasinghe2023], predicting glucose non-invasively [@karunarathna2025] or grouping pulsating stars [@audenaert2022]. In the second, entropy describes the signal itself: the irregularity of brain activity [@gupta2025] and pupil size [@cosme2023], or the predictability of household appliances [@zharova2022].

Other software and methods build on the code. AntroPy adapted several of its functions [@antropy], and RespMech, a program for respiratory mechanics, includes its sample entropy [@respmech]. The authors of NeuroKit2 credit the contributors of pyEntropy for code that helped to implement their complexity measures [@makowski2022]. @patharkar2024 used the code, together with a multivariate extension based on it, to classify time series by multiscale permutation entropy. Publications about entropy software also cover the package: a review of Python libraries [@manis2021] and a benchmark of twelve packages [@buth2026].

# AI usage disclosure

Generative AI tools were used as follows:

- ChatGPT, Google Bard and GitHub Copilot, in 2023: code generation, optimization and docstrings [@donets2023llm1; @donets2023llm2].
- GitHub Copilot coding agent, OpenAI Codex, JetBrains Junie and CodeRabbit: code, release metadata and docstrings.
- Claude Code (Claude Opus 5.5 and 5.6, Claude Sonnet 5.5 and 5.6): code, refactoring, tests, documentation and code review.
- Claude Opus 5.6, Claude Sonnet 5.5 and 5.6, and Claude Haiku 5.5: drafting, editing and fact checking of this paper.

The code is checked by unit tests, comparisons with other libraries, and documentation examples that run as tests.

The author reviewed, edited and validated all AI-assisted output and made the core design decisions.

# Acknowledgements

We thank Jakob Kisbye Dreyer, Raphael Vallat, Christopher Schölzel, Sam Dotson and Jeroen Van Der Donckt, who corrected and extended the measures, and everyone who reported issues. This work was self-funded.

# References
