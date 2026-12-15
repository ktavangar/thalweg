"""Sphinx configuration for the thalweg documentation."""

import sys
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _pkg_version
from pathlib import Path

# Document the source tree next to this folder (it takes precedence over an
# installed copy, so local builds always show the code being edited).
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

project = "thalweg"
author = "Kiyan Tavangar, Adrian Price-Whelan"
copyright = "2024-2026, Kiyan Tavangar, Adrian Price-Whelan"  # noqa: A001
try:
    release = _pkg_version("thalweg")
except PackageNotFoundError:
    release = "dev"
version = release

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.intersphinx",
    "sphinx.ext.mathjax",
    "sphinx.ext.viewcode",
    "sphinx_copybutton",
    "myst_nb",
]

templates_path = ["_templates"]
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store", "jupyter_execute"]
source_suffix = {".rst": "restructuredtext", ".md": "myst-nb", ".ipynb": "myst-nb"}

# Single backticks link to Python objects when they can be resolved.
default_role = "py:obj"

# -- autodoc / autosummary / napoleon -----------------------------------------
autosummary_generate = True
autosummary_imported_members = False
autodoc_default_options = {"members": True, "show-inheritance": True}
autodoc_member_order = "bysource"
autodoc_typehints = "none"  # types are given in the numpy-style docstrings
napoleon_google_docstring = False
napoleon_numpy_docstring = True
napoleon_use_rtype = False
napoleon_use_ivar = True

# -- intersphinx --------------------------------------------------------------
intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "jax": ("https://docs.jax.dev/en/latest/", None),
    "numpyro": ("https://num.pyro.ai/en/stable/", None),
    "astropy": ("https://docs.astropy.org/en/stable/", None),
}

# -- MyST / notebooks ---------------------------------------------------------
nb_execution_mode = "off"  # render the outputs stored in the notebooks
myst_enable_extensions = ["dollarmath", "amsmath", "colon_fence", "deflist"]
myst_heading_anchors = 3

# -- HTML ---------------------------------------------------------------------
html_theme = "pydata_sphinx_theme"
html_title = "thalweg"
html_static_path = ["_static"]
html_theme_options = {
    "github_url": "https://github.com/ktavangar/thalweg",
    "navigation_with_keys": False,
    "show_toc_level": 2,
    # Banner at the top of every page. Remove it once the docs are complete.
    "announcement": (
        "These docs are under construction: pages may be incomplete or "
        "change without notice."
    ),
}
html_context = {
    "github_user": "ktavangar",
    "github_repo": "thalweg",
    "github_version": "main",
    "doc_path": "docs",
}
suppress_warnings = ["misc.highlighting_failure"]  # stored tracebacks in notebooks


# -- Resolve short names ------------------------------------------------------
# The API pages document each object where it is defined (e.g.
# thalweg.model.ModelComponent), but text and docstrings use the public names
# (thalweg.ModelComponent, thalweg.distributions.NormalSpline, or just
# NormalSpline). Map those, and numpyro's public names (numpyro.distributions.X
# or dist.X), to the documented targets.
def _build_aliases():
    import inspect

    import thalweg
    import thalweg.distributions

    aliases = {}
    for mod in (thalweg, thalweg.distributions):
        for name in getattr(mod, "__all__", dir(mod)):
            obj = getattr(mod, name, None)
            if not (inspect.isclass(obj) or inspect.isfunction(obj)):
                continue
            if not getattr(obj, "__module__", "").startswith("thalweg"):
                continue
            full = f"{obj.__module__}.{obj.__qualname__}"
            aliases[f"{mod.__name__}.{name}"] = full
            aliases.setdefault(name, full)
    return aliases


def _resolve_alias(app, env, node, contnode):
    if node.get("refdomain") != "py":
        return None
    target = node["reftarget"]
    py = env.get_domain("py")
    candidates = []
    head, _, tail = target.partition(".")
    for alias, full in _ALIASES.items():
        if target == alias:
            candidates.append(full)
        elif target.startswith(alias + "."):
            candidates.append(full + target[len(alias):])
    if head in {"dist", "numpyro"} and tail:
        name = target.rsplit(".", 1)[-1]
        inv = getattr(env, "intersphinx_inventory", {})
        for objects in inv.values():
            for key in objects:
                if key.startswith("numpyro.distributions.") and key.endswith("." + name):
                    candidates.append(key)
    for new in candidates:
        node["reftarget"] = new
        res = py.resolve_xref(
            env, node["refdoc"], app.builder, node["reftype"], new, node, contnode
        )
        if res is None and app.config.intersphinx_mapping:
            from sphinx.ext.intersphinx import missing_reference

            res = missing_reference(app, env, node, contnode)
        if res is not None:
            return res
    node["reftarget"] = target
    return None


_ALIASES = _build_aliases()


def setup(app):
    app.connect("missing-reference", _resolve_alias, priority=900)
