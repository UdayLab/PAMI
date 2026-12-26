# Security policy

## Supported versions

PAMI is released with date-based version numbers (for example 2026.11.30). Security fixes are made in the latest
release on [PyPI](https://pypi.org/project/pami/) and on the `main` branch; older releases are not patched, so please
upgrade with `pip install --upgrade pami` before reporting a problem.

| Version | Supported |
|---|---|
| latest release on PyPI, and `main` | yes |
| any earlier release | no |

The supported releases run on Python 3.10 or later.

## Reporting a vulnerability

Please do **not** report a security vulnerability in a public issue, pull request or discussion.

Report it privately through GitHub: open the [Security tab of the repository](https://github.com/UdayLab/PAMI/security)
and choose **Report a vulnerability** (GitHub's private vulnerability reporting; see
[GitHub's guide](https://docs.github.com/en/code-security/security-advisories/guidance-on-reporting-and-writing-information-about-vulnerabilities/privately-reporting-a-security-vulnerability)).
Only the maintainers can see the report.

A useful report contains

- the PAMI version (`pip show pami`), the Python version and the operating system;
- the affected module or algorithm;
- the steps or a minimal input that reproduce the problem, and what an attacker can achieve with it.

The maintainers aim to acknowledge a report within 7 days and to keep you informed while it is investigated. When a
fix is released, a GitHub security advisory describes the problem and credits the reporter, unless you prefer not to
be named.

## Security considerations when using PAMI

PAMI is a library that runs mining algorithms on data that its user supplies. The following behaviours are by design;
treat the corresponding inputs as you would treat code.

- **Pickle input files of the Spark algorithms.** The distributed algorithms (`PAMI/*/pyspark/`, ADFPGrowth) accept
  an input in the `rdd` format, which may be a Python pickle file. Loading a pickle file can execute arbitrary code, so
  only use pickle files that you created yourself or obtained from a trusted source.
- **Input given as a URL.** Most algorithms accept a URL in place of a file and download it. Only pass URLs that you
  trust; PAMI reads the downloaded content as data, but it does not limit its size.
- **Resource use.** Pattern mining can need exponential time and memory on adversarial or simply large inputs. When
  you mine data from an untrusted source, set the `timeout` and `memoryLimitMB` parameters of the algorithm.
- **Output paths.** `save()` and the `outputDir` options write to the paths they are given and overwrite existing
  files.

A way to make PAMI execute code, read or write files, or access the network beyond these documented behaviours, from
input that should be treated as data, is a vulnerability: please report it as described above.
