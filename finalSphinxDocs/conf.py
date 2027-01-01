# Configuration of the Sphinx documentation of PAMI.
#
# Build locally with
#
#     pip install -e ".[docs]"
#     python tools/docs/generate_api.py
#     sphinx-build -b html finalSphinxDocs finalSphinxDocs/_build/html
#
# The API pages under api/ are generated from PAMI/_families.py; see contributing/documentation.rst.

import os
import sys
from importlib.metadata import PackageNotFoundError, version as _version

sys.path.insert(0, os.path.abspath('..'))
sys.path.insert(0, os.path.abspath('_ext'))

# -- Project information -----------------------------------------------------

project = 'PAMI'
author = 'Rage Uday Kiran'
copyright = '2021-2026, Rage Uday Kiran'
try:
    release = _version('pami')
except PackageNotFoundError:
    release = 'unknown'
version = release

# -- General configuration ---------------------------------------------------

extensions = [
    'sphinx.ext.autodoc',
    'sphinx.ext.autosummary',
    'sphinx.ext.napoleon',
    'sphinx.ext.mathjax',
    'sphinx.ext.viewcode',
    'sphinx.ext.intersphinx',
    'sphinx.ext.doctest',
    'sphinx.ext.duration',
    'sphinx_design',
    'sphinx_copybutton',
    'pami_sections',
    'pami_pictures',
]

templates_path = ['_templates']
exclude_patterns = ['_build', 'Thumbs.db', '.DS_Store']

# Docstrings follow the NumPy convention (see contributing/docstrings.rst).
napoleon_google_docstring = False
napoleon_numpy_docstring = True
napoleon_use_rtype = False
napoleon_use_param = True
napoleon_use_ivar = True
napoleon_preprocess_types = True
# 'How it works' is the PAMI section that explains the steps of an algorithm, and 'Validity constraints' the one that
# lists the valid values of its parameters, generated from PAMI/constraints.py (see contributing/docstrings)
napoleon_custom_sections = ['Validity constraints', 'How it works']

autosummary_generate = True
sys.path.insert(0, os.path.abspath('../tools/docs'))
import videos as _videos                                                         # the player of every algorithm's video
autosummary_context = {'videos': {name: _videos.player(item) for name, item in _videos.byAlgorithm().items()}}
autosummary_imported_members = False
autodoc_typehints = 'none'
autodoc_member_order = 'groupwise'
autodoc_inherit_docstrings = True
autodoc_default_options = {
    'members': True,
    'inherited-members': True,
}
# Optional dependencies of the GPU, Spark and visualisation programs, which a documentation build need not install.
autodoc_mock_imports = ['cupy', 'pycuda', 'cudf', 'numba', 'folium', 'geopy', 'bitarray', 'fastavro', 'fastio',
                        'joblib', 'tqdm', 'IPython', 'pyspark', 'mpi4py']

intersphinx_mapping = {
    'python': ('https://docs.python.org/3', None),
    'pandas': ('https://pandas.pydata.org/docs', None),
    'numpy': ('https://numpy.org/doc/stable', None),
}

doctest_default_flags = 0x4 | 0x8  # doctest.NORMALIZE_WHITESPACE | doctest.ELLIPSIS
copybutton_prompt_text = r'>>> |\.\.\. |\$ '
copybutton_prompt_is_regexp = True

# -- HTML output ---------------------------------------------------------------

html_theme = 'pydata_sphinx_theme'
html_title = f'PAMI {release}'
html_static_path = ['_static']
html_css_files = ['pami.css']
# Visit counts of the documentation site (GoatCounter: no cookies, no personal data).
html_js_files = [
    'pami-try.js',                                       # the exercise in learn/ideas
    ('https://gc.zgo.at/count.js', {'async': 'async', 'data-goatcounter': 'https://pami.goatcounter.com/count'}),
]
html_logo = 'images/pamiLogo.png'
html_favicon = 'images/pamiLogo.png'
html_theme_options = {
    'github_url': 'https://github.com/UdayLab/PAMI',
    'icon_links': [
        {'name': 'PyPI', 'url': 'https://pypi.org/project/pami/', 'icon': 'fa-brands fa-python'},
        {'name': 'YouTube', 'url': 'https://www.youtube.com/playlist?list=PLMUdv3JEymlw', 'icon': 'fa-brands fa-youtube'},
        {'name': 'Instagram', 'url': 'https://www.instagram.com/patternmining/', 'icon': 'fa-brands fa-instagram'},
    ],
    'navbar_align': 'left',
    'header_links_before_dropdown': 5,
    'show_toc_level': 2,
    'navigation_with_keys': False,
    'use_edit_page_button': True,
    'footer_start': ['copyright'],
    'footer_end': ['sphinx-version'],
    # the right panel; the PAMI items (_ext/pami_sections.py) appear only on the page of an algorithm, where
    # pami-toc lists the sections of its docstring instead of the headings of the page
    'secondary_sidebar_items': ['pami-toc', 'pami-tryit', 'pami-cite', 'pami-measure', 'pami-issue', 'edit-this-page'],
}
html_context = {
    'github_user': 'UdayLab',
    'github_repo': 'PAMI',
    'github_version': 'main',
    'doc_path': 'finalSphinxDocs',
}
html_show_sourcelink = False
