# Help

[Tutorial](README.md) · [Setup](setup.md) · [Beginner](beginner.md) · [Intermediate](intermediate.md) · [Master](master.md) · [Expert](expert.md) · **Help**

## Problems and remedies

| You see | Reason | Remedy |
|---|---|---|
| `python` or `py` is not recognised, or *command not found* | Python is not installed, or the terminal does not find it | repeat [step 1 of the setup](setup.md#step-1-install-python), then open a new terminal; on macOS and Linux, type `python3` |
| `No module named PAMI` | the private folder is not active | activate it, see [Next time](setup.md#next-time) |
| `No module named PAMI.gui`, `PAMI.chat` or `PAMI.agent` | an older PAMI | install the newest version, see [Setup](setup.md#step-3-install-pami) |
| *running scripts is disabled on this system* (Windows PowerShell) | PowerShell blocks the activation | use **Command Prompt** (`cmd`) instead |
| `externally-managed-environment` | you install outside the private folder | do the first two lines of [step 3](setup.md#step-3-install-pami) first |
| `FileNotFoundError` | the file is not in the folder of the terminal | give the full path of the file, or change the folder with `cd` |
| no patterns, or whole lines as one item | wrong separator, or a threshold that is too high | set `sep=","` for commas and `sep="\t"` for tabs; lower `minSup` |
| far too many patterns, or no end | a threshold that is too low | press Ctrl + C, and raise `minSup` |
| `InvalidThresholdError` | a threshold outside its range | read the message: it names the valid values |
| a package such as `openpyxl` is missing | Excel files need an extra | `python -m pip install openpyxl` |
| the browser does not open | no default browser is set | copy the address that the terminal prints into the browser |

Still stuck? Open an [issue](https://github.com/UdayLab/PAMI/issues). Tell us your system, your version (`python -m pip show pami`), what you typed and the full message. Do not post private data.

## Small dictionary

| Word | Meaning |
|---|---|
| **item** | one thing that can occur: a product, an event, a place |
| **transaction** | the items that occur together once: a receipt, a day, a visit |
| **pattern** | a set of items |
| **support** | the number of transactions that contain the pattern |
| **minSup** | the smallest support that you accept; a whole number is a count, a decimal number a share |
| **frequent pattern** | a pattern that reaches `minSup` |
| **maximal, closed pattern** | a frequent pattern without a larger frequent one; without a larger one of the same support |
| **association rule, confidence** | "if A, then B"; the share of the transactions with A that also have B |
| **periodicity, maxPer** | the longest time without the pattern; the longest that you accept |
| **utility, minUtil** | the value of a pattern, such as its income; the smallest that you accept |
| **significant** | hard to explain by chance |
| **separator** | the character between two items, such as a comma or a tab |
| **terminal** | the window in which you type commands |
| **language model** | a program that understands and writes text, such as Claude |
