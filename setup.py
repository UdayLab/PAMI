import re
from pathlib import Path

import setuptools

with open(Path(__file__).resolve().parent / 'README.md', 'r', encoding='utf-8') as fh:
    # PyPI shows the README without the repository, so that its relative links need the full address
    long_description = re.sub(r'\]\((?!https?://|#|mailto:)(?:\./)?([^)\s]+)\)', lambda link: '](https://%s/%s)' % (
        'raw.githubusercontent.com/UdayLab/PAMI/main' if link.group(1).endswith(('.jpg', '.png', '.gif'))
        else 'github.com/UdayLab/PAMI/blob/main', link.group(1)), fh.read())

_extras = {
    # GPU miners (*/cuda/, GPUEFIM, cuREFIM); needs an NVIDIA GPU and the CUDA toolkit. Install the cupy wheel that
    # matches your CUDA version (e.g. cupy-cuda12x) if the generic 'cupy' does not build.
    'gpu': ['cupy', 'pycuda'],
    # gdscuGPPMiner additionally reads data with RAPIDS cuDF, published per CUDA version (here CUDA 12).
    'rapids': ['cudf-cu12'],
    'spark': ['pyspark'],                    # */pyspark/ miners and ADFPGrowth (also needs Java)
    'formats': ['pyarrow', 'openpyxl', 'fastavro'],  # parquet, feather, Excel and Avro input/output files
    'fast': ['numba'],                       # compiled, multi-threaded geo-referenced miners (GFP*DFSPlus, PGeoBitGrowth)
    # PAMI.agent.DatabaseSource: PostgreSQL, MySQL and MariaDB, SQLite (needs only sqlalchemy) and MongoDB
    'database': ['sqlalchemy>=2', 'psycopg[binary]', 'pymysql', 'pymongo'],
    'maps': ['folium', 'geopy'],             # map plots and geodesic neighbourhoods in PAMI.extras
    'notebook': ['ipython'],                 # display helpers in PAMI.extras.graph
    'docs': ['sphinx', 'pydata-sphinx-theme', 'sphinx-design', 'sphinx-copybutton'],
    'test': ['pytest', 'pyspark', 'openpyxl', 'bitarray', 'pypdf', 'sqlalchemy>=2'],   # the Spark tests also need Java
    'dev': ['twine', 'setuptools', 'build', 'pyyaml'],   # pyyaml: tools/ci reads the environments
    # PAMI.agent and PAMI.assistant with Claude as the language model (AnthropicProvider); the local open-weight
    # model needs no Python package, since llama-server is downloaded as a binary on first use.
    'agent': ['anthropic'],
    'documents': ['pypdf'],                  # lets PAMI.chat and PAMI.gui read PDF files; other formats need nothing
}
# 'all' installs every optional package that does not need a GPU; GPU users add [gpu] (and [rapids]) explicitly,
# since cupy, pycuda and cuDF cannot be installed without CUDA.
_extras['all'] = sorted({pkg for name, pkgs in _extras.items() if name not in ('gpu', 'rapids') for pkg in pkgs})

setuptools.setup(
    name='pami',
    version='2026.12.26.1',
    author='Rage Uday Kiran',
    author_email='uday.rage@gmail.com',
    description='This software is being developed at the University of Aizu, Aizu-Wakamatsu, Fukushima, Japan',
    long_description=long_description,
    long_description_content_type='text/markdown',
    packages=setuptools.find_packages(),
    package_data={'PAMI.gui': ['static/*'],
                  'PAMI.assistant': ['guides.json'],
                  'PAMI.extras.tuning': ['knowledge.json'],
                  'PAMI.agent.benchmark': ['README.md'],
                  'PAMI.benchmark': ['README.md', 'registry.json', 'expected/*/*', 'expected/*/*/*', 'data/*', 'data/*/*',
                                     'data/*/*/*', 'results/*']},
    url='https://github.com/udayLab/PAMI',
    license='AGPL-3.0-or-later',
    install_requires=[            # needed by the miners themselves (no GPU, Spark or docs packages here)
        'psutil',                 # memory and CPU-time statistics, memoryLimitMB, energy estimate
        'pandas',                 # input DataFrames and getPatternsAsDataFrame
        'numpy',
        'validators',             # URL inputs
        'deprecated',             # deprecated aliases such as startMine
        'joblib',                 # efimParallel and other CPU-parallel miners
        'bitarray',               # GTCP (graph transactional coverage patterns)
        'networkx',               # PAMI.extras.graph and the graph utilities
        'matplotlib',             # plots in PAMI.extras
        'plotly',                 # interactive plots in PAMI.extras
        'tqdm',                   # progress bars in PAMI.extras
        'discord.py',             # PAMI.extras.messaging.discord
    ],
    extras_require=_extras,
    classifiers=[
        'Development Status :: 5 - Production/Stable',
        'Programming Language :: Python :: 3',
        'Programming Language :: Python :: 3 :: Only',
        'Programming Language :: Python :: 3.10',
        'Programming Language :: Python :: 3.11',
        'Programming Language :: Python :: 3.12',
        'Programming Language :: Python :: 3.13',
        'Programming Language :: Python :: 3.14',
        'Programming Language :: Python :: 3.15',
        'License :: OSI Approved :: GNU Affero General Public License v3 or later (AGPLv3+)',
        'Operating System :: OS Independent',
    ],
    python_requires='>=3.10',   # int.bit_count and X | None annotations
)
