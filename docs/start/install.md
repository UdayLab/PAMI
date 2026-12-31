# Install PAMI

<!-- video: installWindows installMacLinux -->
??? example "Watch the video: Install PAMI on Windows (0:49)"

    <video controls preload="none" crossorigin="anonymous" width="100%" poster="../videos/002_installWindows.jpg" aria-label="Video: Install PAMI on Windows"><source src="../videos/002_installWindows.mp4" type="video/mp4"><track kind="captions" srclang="en" label="English" src="../videos/002_installWindows.vtt" default></video>

??? example "Watch the video: Install PAMI on macOS and Linux (0:48)"

    <video controls preload="none" crossorigin="anonymous" width="100%" poster="../videos/003_installMacLinux.jpg" aria-label="Video: Install PAMI on macOS and Linux"><source src="../videos/003_installMacLinux.mp4" type="video/mp4"><track kind="captions" srclang="en" label="English" src="../videos/003_installMacLinux.vtt" default></video>

<!-- /video -->

![Four steps: install Python, open a terminal, install PAMI, start PAMI](../img/tutorial/setupSteps.jpg)

You do this once, on Windows, macOS or Linux.

!!! tip "No installation wanted?"

    [Open the notebook in Google Colab](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/docs/agent/agent.ipynb). It runs in your browser, on a computer of Google; you need a Google account. Do not upload confidential data there.

## Step 1: install Python

PAMI needs Python 3.10 or later.

=== "Windows"

    Download Python from [python.org/downloads](https://www.python.org/downloads/) and open the file. If the installer offers the box **Add python.exe to PATH**, tick it.

=== "macOS"

    Download Python from [python.org/downloads](https://www.python.org/downloads/), open the file and follow the installer.

=== "Linux"

    Python is usually there. On Ubuntu or Debian, type `sudo apt install python3 python3-venv` in a terminal.

## Step 2: open a terminal

A terminal is a window in which you type commands. After each command, press Enter.

=== "Windows"

    Press the Windows key, type `cmd`, and open **Command Prompt**.

=== "macOS"

    Press Command and Space, type `Terminal`, and press Enter.

=== "Linux"

    Press Ctrl, Alt and T.

## Step 3: install PAMI

Copy these lines one by one. The first two make a private folder for PAMI, so that nothing else on your computer changes.

=== "Windows"

    ```bat
    py -m venv pami-env
    pami-env\Scripts\activate
    python -m pip install pami
    ```

=== "macOS"

    ```bash
    python3 -m venv pami-env
    source pami-env/bin/activate
    python -m pip install pami
    ```

=== "Linux"

    ```bash
    python3 -m venv pami-env
    source pami-env/bin/activate
    python -m pip install pami
    ```

![Animation: the three commands are typed in a terminal, and PAMI answers that it is ready](../img/tutorial/setup.gif)

*A real installation on Linux; the waiting time and the long list of packages are shortened.*

??? question "Did you install PAMI before?"

    The agent and the chat come with version 2026.12.26.1 or later. `python -m pip install --upgrade pami` gets the newest version from [PyPI](https://pypi.org/project/pami/).

## Step 4: start

```bash
python -m PAMI.gui
```

To stop PAMI, return to the terminal and press Ctrl and C.

**Next time**, open a terminal, type only the line with `activate`, and start PAMI.

## Later

<!-- video: options -->
??? example "Watch the video: Options, updates and Google Colab (0:50)"

    <video controls preload="none" crossorigin="anonymous" width="100%" poster="../videos/004_options.jpg" aria-label="Video: Options, updates and Google Colab"><source src="../videos/004_options.mp4" type="video/mp4"><track kind="captions" srclang="en" label="English" src="../videos/004_options.vtt" default></video>

<!-- /video -->

| You want to | Type |
|---|---|
| see your version | `python -m pip show pami` |
| get the newest version | `python -m pip install --upgrade pami` |
| remove PAMI | delete the folder `pami-env` |

??? info "Optional extras"

    Most users need none. After you have installed PAMI, add what an extra contains:

    | Extra | Type | Gives you |
    |---|---|---|
    | `formats` | `python -m pip install pyarrow openpyxl fastavro` | Excel, parquet, feather and Avro files |
    | `agent` | `python -m pip install anthropic` | Claude as the language model |
    | `fast` | `python -m pip install numba` | compiled algorithms for places |
    | `maps` | `python -m pip install folium geopy` | maps |

    Clusters (Spark) and graphics cards (CUDA) are described in the [README](https://github.com/UdayLab/PAMI/blob/main/README.md#installation).

**Next:** [your first patterns](index.md#3-find-your-first-patterns), or [get a language model](../agent/setup.md).
