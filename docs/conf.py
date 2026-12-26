"""Configuration of the documentation site, built with Sphinx."""

from cycler import cycler

project = "pyentrp"
author = "Nikolay Donets"
copyright = author
html_title = "pyentrp"
html_theme = "furo"

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.doctest",
    "sphinx.ext.napoleon",
    "matplotlib.sphinxext.plot_directive",
    "sphinxcontrib.mermaid",
]
templates_path = ["_templates"]
exclude_patterns = ["_build"]
myst_enable_extensions = ["dollarmath"]
myst_heading_anchors = 3
# A ```mermaid block is a diagram on the site and on GitHub.
myst_fence_as_directive = ["mermaid"]
# A diagram takes the height that it needs, not the 500 pixels of the default.
mermaid_height = "auto"

# `name` in a docstring links to the function of that name, if there is one.
default_role = "py:obj"
# The docstrings describe the types, in fewer words than the annotations.
autodoc_typehints = "none"
# Most docstrings list their references without citing them in the text.
suppress_warnings = ["ref.footnote"]
# The unit tests already run the examples in the docstrings.
doctest_test_doctest_blocks = ""
# For the :skipif: options of examples that need an optional library.
doctest_global_setup = "from importlib.util import find_spec"

plot_basedir = "plots"
plot_formats = ["svg"]
plot_html_show_formats = False
plot_html_show_source_link = False
plot_rcparams = {
    "axes.edgecolor": "#bbbbbb",
    "axes.labelcolor": "#666666",
    # told apart by readers with any type of color vision
    "axes.prop_cycle": cycler(color=["#257de0", "#f47230", "#00b894"]),
    "axes.spines.right": False,
    "axes.spines.top": False,
    "axes.titlecolor": "#191919",
    "axes.titlelocation": "left",
    "axes.titlesize": "medium",
    "figure.constrained_layout.use": True,
    "figure.figsize": (7.2, 2.8),
    "font.size": 10,
    "legend.frameon": False,
    "lines.linewidth": 2,
    "text.color": "#191919",
    "xtick.color": "#666666",
    "ytick.color": "#666666",
}
plot_apply_rcparams = True
