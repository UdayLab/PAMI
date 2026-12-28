Releases
========

PAMI is released automatically. When a pull request is merged into the main branch, the workflow
``.github/workflows/release.yml``

#. looks whether the package (``PAMI/``, ``setup.py``, ``README.md`` or ``LICENSE``) differs from the last release, and
   ends if it does not, as after a change of the website;
#. waits until the workflows *CI* and *Correctness benchmark* have passed for this commit;
#. chooses the version, which is the date in Japan and a running number, such as ``2026.12.28.1``, and builds the package;
#. publishes it on `TestPyPI <https://test.pypi.org/project/pami/>`_, installs it from there and tests it;
#. publishes the same files on `PyPI <https://pypi.org/project/pami/>`_ and creates a release on GitHub.

If a step fails, the following ones do not run, and ``pip install pami`` keeps giving the last good version. A version
that is on PyPI can never be replaced; an error in it is corrected by the next release, and the maintainers can hide
("yank") it on PyPI.

The version in ``setup.py`` need not be changed for a release: the workflow writes the new version into the package that
it builds, and not into the repository. A copy installed from the repository therefore shows the version in the file.

Repeating a release
-------------------

When a test of the main branch has failed by accident, repeat it (*Actions*, the failed run, *Re-run failed jobs*), wait
for its end, and then start *Release* with *Run workflow*. When a later step has failed, *Re-run failed jobs* of the
run of *Release* continues with the same version.

Setting it up
-------------

This is done once by an owner of the project on PyPI. No password or token is stored on GitHub: PyPI trusts the workflow
itself (`trusted publishing <https://docs.pypi.org/trusted-publishers/>`_).

#. On https://pypi.org, open *Your projects*, *Manage* of ``pami``, and *Publishing*, and add a publisher for GitHub with
   the owner ``UdayLab``, the repository ``PAMI``, the workflow ``release.yml`` and the environment ``pypi``.
#. Do the same on https://test.pypi.org, which has separate accounts, with the environment ``testpypi``.
#. In the settings of the repository on GitHub, *Environments*, allow only the branch ``main`` for ``pypi`` and
   ``testpypi``.
