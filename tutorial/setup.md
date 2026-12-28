# Setup

[Tutorial](README.md) · **Setup** · [Beginner](beginner.md) · [Intermediate](intermediate.md) · [Master](master.md) · [Expert](expert.md) · [Help](help.md)

![Four steps: install Python, open a terminal, install PAMI, start PAMI](images/setupSteps.jpg)

You do this once. You need a computer with Windows, macOS or Linux and an Internet connection.

> **No installation wanted?** Open the [intermediate notebook in Google Colab](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/tutorial/notebooks/intermediate.ipynb). It runs in your browser, on a computer of Google; you need a Google account. Do not upload confidential data there.

## Step 1: install Python

Python is the language in which PAMI is written. You need version 3.10 or later.

| Your computer | What to do |
|---|---|
| **Windows** | Download Python from [python.org/downloads](https://www.python.org/downloads/) and open the file. If the installer offers the box **Add python.exe to PATH**, tick it. |
| **macOS** | Download Python from [python.org/downloads](https://www.python.org/downloads/), open the file and follow the installer. |
| **Linux** | Python is usually installed. On Ubuntu or Debian, type `sudo apt install python3 python3-venv` in a terminal. |

## Step 2: open a terminal

A terminal is a window in which you type commands. After each command, press Enter.

| Your computer | How to open it |
|---|---|
| **Windows** | Press the Windows key, type `cmd`, and open **Command Prompt** |
| **macOS** | Press Command + Space, type `Terminal`, and press Enter |
| **Linux** | Press Ctrl + Alt + T |

Check that Python works. It should answer with a version, such as `Python 3.12.4`:

| Windows | macOS and Linux |
|---|---|
| `py --version` | `python3 --version` |

## Step 3: install PAMI

Copy these lines one by one. The first two make a private folder for PAMI, so that nothing else on your computer changes.

**Windows (Command Prompt)**

```bat
py -m venv pami-env
pami-env\Scripts\activate
python -m pip install https://github.com/UdayLab/PAMI/archive/refs/heads/main.zip
```

**macOS and Linux**

```bash
python3 -m venv pami-env
source pami-env/bin/activate
python -m pip install https://github.com/UdayLab/PAMI/archive/refs/heads/main.zip
```

![Animation: the three commands are typed in a terminal, and PAMI answers that it is ready](images/setup.gif)

*A real installation on Linux; the waiting time and the long list of packages are shortened.*

The last command downloads several packages and can take some minutes. After the second command, `(pami-env)` stands at the beginning of the line: this shows that the private folder is in use.

> **Why this long address?** It installs the newest PAMI, with the chat and the agent that the beginner and master tutorials use. From version 2026.12.26.1 on, `python -m pip install pami` will do the same; until that version is on [PyPI](https://pypi.org/project/pami/), it installs an older PAMI without them.

## Step 4: check and start

```bash
python -c "from PAMI.frequentPattern.basic.FPGrowth import FPGrowth; print('PAMI is ready')"
```

If you read `PAMI is ready`, everything works. Start PAMI in your browser:

```bash
python -m PAMI.gui
```

To stop it, return to the terminal and press Ctrl + C.

## Optional: a language model

You can run every algorithm without a language model. To ask questions in your own words, PAMI needs one. This command shows your computer and the models on it, and helps you to choose, download or connect one:

```bash
python -m PAMI.assistant.setup
```

It downloads nothing before you say yes. Free models run on your own computer. Claude, GPT and Gemini cannot be downloaded: you use them through their provider, with your own account, and pay for the use.

## Next time

Open a terminal and type only the second line of step 3 (`pami-env\Scripts\activate` on Windows, `source pami-env/bin/activate` on macOS and Linux). Then start PAMI as above.

## Update or remove PAMI

| You want to | Type |
|---|---|
| see your version | `python -m pip show pami` |
| get the newest version | `python -m pip install --upgrade --force-reinstall --no-deps https://github.com/UdayLab/PAMI/archive/refs/heads/main.zip` |
| remove PAMI | delete the folder `pami-env` |

## Optional extras

Most users need none of them. Put the name into the square brackets, for example `python -m pip install "pami[formats]"`.

| Extra | Gives you |
|---|---|
| `formats` | Excel, parquet and feather files |
| `agent` | Claude as the language model |
| `fast` | compiled algorithms for places |
| `maps` | maps |
| `spark`, `gpu` | clusters and NVIDIA graphics cards, see the [expert tutorial](expert.md) |

Something went wrong? See [Help](help.md).

**Next:** choose your group in the [tutorial](README.md#find-your-group), or go straight to the [beginner tutorial](beginner.md).
