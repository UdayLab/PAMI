# Install PAMI on macOS and Linux

124 words. The left column is spoken; the right column is typed at the same time.

| Spoken | On the screen |
|---|---|
| Hello, and welcome to PAMI. Install PAMI on macOS and Linux. |  |
| You need Python, version three point ten or later. I open a terminal, and check my version. | `python3 --version` |
| If yours is missing or too old, get it from python dot org on a Mac, or from the package manager on Linux. |  |
| I make an environment. It keeps the packages of PAMI apart from others. Then I activate it. | `python3 -m venv pami-env`<br>`source pami-env/bin/activate` |
| On Ubuntu and Debian, the first command may fail. Then install this package, and try again. | `sudo apt install python3-venv` |
| Now I install PAMI, and ask for its version. | `python -m pip install -q pami`<br>`python -m pip show pami` |
| I see a version, so everything is ready. This command starts PAMI in the browser. When I come back another day, I only activate the environment again. | `python -m PAMI.gui` |
| Thank you for watching. |  |
