# Install PAMI on Windows

130 words. The left column is spoken; the right column is typed at the same time.

| Spoken | On the screen |
|---|---|
| Hello, and welcome to PAMI. Install PAMI on Windows. |  |
| You need Python, version three point ten or later. I open python dot org, download Python, and start the installer. | `# Install Python`<br>`- Python 3.10 or later`<br>`- python.org/downloads` |
| Here, one step is important. Tick the box Add python dot e x e to path. Then click Install now. | `- Tick "Add python.exe to PATH"`<br>`- Click "Install Now"` |
| Now I press the Windows key, type c m d, and open the Command Prompt. I check that Python works. | `py --version` |
| I make an environment. It keeps the packages of PAMI apart from others. This takes a moment. Then I activate it. | `py -m venv pami-env`<br>`pami-env\Scripts\activate` |
| Now I install PAMI, and ask for its version. | `python -m pip install -q pami`<br>`python -m pip show pami` |
| I see a version, so everything is ready. This command starts PAMI in the browser. When I come back another day, I only activate the environment again. | `python -m PAMI.gui` |
| Thank you for watching. |  |
