import setuptools

with open('README.md', 'r') as fh:
    long_description = fh.read()

setuptools.setup(
    name='pami',
    version='2026.12.25.3',
    author='Rage Uday Kiran',
    author_email='uday.rage@gmail.com',
    description='This software is being developed at the University of Aizu, Aizu-Wakamatsu, Fukushima, Japan',
    long_description=long_description,
    long_description_content_type='text/markdown',
    packages=setuptools.find_packages(),
    package_data={'PAMI.benchmark': ['README.md', 'registry.json', 'expected/*/*', 'expected/*/*/*', 'data/*', 'data/*/*',
                                     'data/*/*/*', 'results/*']},
    url='https://github.com/udayLab/PAMI',
    license='GPLv3',
    install_requires=[            # Core packages only (No Sphinx here!)
        'psutil',
        'pandas',
        'plotly',
        'matplotlib',
        'validators',
        'urllib3',
        'Pillow',
        'numpy',
        'discord.py',
        'networkx',
        'deprecated',
        'tqdm',
        'joblib',
        'bitarray',
        'fastparquet',
    ],
    extras_require={
        'gpu':  ['cupy', 'pycuda'],
        'spark': ['pyspark'],
        'dev': ['twine', 'setuptools', 'build'],
        'docs': ['sphinx', 'pydata-sphinx-theme', 'sphinx-design', 'sphinx-copybutton'],
        'formats': ['pyarrow', 'openpyxl', 'fastavro'],  # parquet, feather, Excel and Avro input/output files
        'fast': ['numba'],             # compiled, multi-threaded geo-referenced miners (GFP*DFSPlus, PGeoBitGrowth)
        'maps': ['folium', 'geopy'],   # map plots and geodesic neighbourhoods in PAMI.extras
        'notebook': ['ipython'],       # display helpers in PAMI.extras.graph
        'all': ['cupy', 'pycuda', 'pyspark', 'twine', 'setuptools', 'build', 'sphinx', 'pydata-sphinx-theme', 'sphinx-design', 'sphinx-copybutton', 'pyarrow', 'openpyxl', 'fastavro', 'numba', 'folium', 'geopy', 'ipython']
    },
    classifiers=[
        'Development Status :: 5 - Production/Stable',
        'Programming Language :: Python :: 3',
        'License :: OSI Approved :: GNU General Public License v3 (GPLv3)',
        'Operating System :: OS Independent',
    ],
    python_requires='>=3.5',
)
