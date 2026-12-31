# Options, updates and Google Colab

127 words. The left column is spoken; the right column is typed at the same time.

| Spoken | On the screen |
|---|---|
| Hello, and welcome to PAMI. Options, updates and Google Colab. |  |
| The normal installation is enough for most people. Options in square brackets add more. For example, formats reads Excel and Parquet files, maps draws maps, and fast adds compiled algorithms. | `pip install -q "pami[formats]"`<br>`pip install -q "pami[maps]"`<br>`pip install -q "pami[fast]"` |
| For NVIDIA graphics cards, there is the option G P U. It also needs the CUDA toolkit. For Apache Spark, there is the option spark. It also needs Java. | `pip install "pami[gpu]"      # NVIDIA card and CUDA`<br>`pip install "pami[spark]"    # Java 17 or later` |
| To update PAMI, I add the word upgrade. | `pip install -q --upgrade pami` |
| You can also try every algorithm without an installation. Open its notebook in Google Colab. You only need a Google account. | `# Without an installation`<br>`- github.com/UdayLab/PAMI/blob/main/notebooks/README.md`<br>`- Click "Open in Colab"` |
| And if something fails? Read the last line of the message first. Then look at the help page, or ask in the discussions on GitHub. | `# If something fails`<br>`- Read the last line of the message`<br>`- Help: udaylab.github.io/PAMI`<br>`- Ask: github.com/UdayLab/PAMI/discussions` |
| Thank you for watching. |  |
