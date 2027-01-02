# Install PAMI and get a model

<!-- video: languageModel -->
??? example "Watch the video: Get a language model (0:52)"

    <video controls preload="none" crossorigin="anonymous" width="100%" poster="../videos/009_languageModel.jpg" aria-label="Video: Get a language model"><source src="../videos/009_languageModel.mp4" type="video/mp4"><track kind="captions" srclang="en" label="English" src="../videos/009_languageModel.vtt" default></video>

<!-- /video -->

## 1. Install PAMI

Follow [Install PAMI](../start/install.md), if you have not done so. All commands on this page are typed in the same terminal, after the line with `activate`.

## 2. Choose where your model comes from

![Four sources: no model, a model that is already here, a download, or a service on the Internet](images/models.jpg)

| Your situation | Our advice |
|---|---|
| I only want to try PAMI | Begin [without a model](../start/index.md#3-find-your-first-patterns) |
| My data are confidential | A **free model on your computer** |
| My computer has 8 GB of memory | **Qwen3.5-4B**, or a service |
| My computer has 16 GB of memory | **Qwen3.5-9B** |
| My computer has 32 GB of memory or a strong graphics card | **Qwen4-35B-A3B** |
| My computer is slow, and I want quick answers | A **service**, which costs money |

Ask PAMI what fits your computer. The command only looks, and changes nothing:

```bash
python -m PAMI.assistant.find
```

It prints something like this:

```text
This computer
  Operating system: Ubuntu 22.04.5 LTS (Linux-x86_64)
  Memory: 31.3 GiB, of which 7.1 GiB are available
  GPU: none found

Language models on this computer
  none found
```

## 3. Get the model

=== "Free: PAMI downloads one"

    ```bash
    python -m PAMI.assistant.setup
    ```

    The command shows a numbered list. Choose **Download a free open-weight model**, and then a model.

    | Model | Download | Free memory needed |
    |---|---|---|
    | Qwen3.5-4B | 1.8 to 4.2 GiB | from 3.8 GiB |
    | Qwen3.5-9B | 4.7 to 8.9 GiB | from 7.4 GiB |
    | Qwen4-35B-A3B | 21.8 to 55.9 GiB | from 27.8 GiB |
    | gpt-oss-20b | 11.3 GiB | from 15.6 GiB |
    | Gemma-4-26B-A4B | 13.3 GiB | from 18.1 GiB |
    | Ministral-3-14B | 7.7 to 13.4 GiB | from 11.1 GiB |
    | Granite-4.2-8B | 5.0 to 8.7 GiB | from 7.7 GiB |

    Before the download you see its size, licence and folder, and nothing starts before your *yes*. If the connection breaks, start the command again: it continues where it stopped.

    !!! note "Patience"

        Without a graphics card, an answer can take minutes. Small models are quicker, but misunderstand more often.

=== "Free: Ollama or LM Studio"

    1. Install [Ollama](https://ollama.com/download) or [LM Studio](https://lmstudio.ai/download).
    2. Load a model with it. Choose one that supports **tools**; the pages of the models say so. With Ollama, for example, type `ollama pull` and the name of the model.
    3. Leave the program running.

    PAMI finds the model by itself:

    ```bash
    python -m PAMI.assistant.find
    ```

=== "Paid: Claude"

    1. Create an account at the [Claude Console](https://platform.claude.com/). It is separate from the subscription of the Claude app.
    2. In the terminal, type `python -m pip install anthropic`.
    3. Sign in with `ant auth login` of the [Claude command line](https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart), or create an API key and enter it when PAMI asks.
    4. In PAMI, click **Language models**, and **Add** beside *Claude*.

=== "Paid: OpenAI, Gemini and others"

    1. Create an account and an API key at the service, for example [OpenAI](https://platform.openai.com/api-keys) or [Google](https://aistudio.google.com/apikey). Mistral, DeepSeek, Groq and OpenRouter work in the same way.
    2. In PAMI, click **Language models**, and **Add** beside *OpenAI-compatible service*.
    3. Choose the service, and enter the key.

!!! danger "Treat an API key like your bank card"

    Anyone who has it can spend your money. Never write it into a program, a chat, or a file that you share. Set a spending limit at the service.

## 4. Choose the model in PAMI

Start `python -m PAMI.gui` and click **Language models**. This window shows what PAMI has found, what it can download, and the services that you can add:

![The window Language models: this computer, free models to download with their sizes, and the services](images/modelDialog.jpg)

**Add** beside *Local model* asks where the model shall run, on the CPU or the GPU, and lists the models on this computer and the free ones to download. For a GGUF file in another folder, choose *Another GGUF file* and type its path.

Then choose the model in the list beside the button **Send**. If it runs on another computer, PAMI asks for your permission before it sends anything.

## 5. Test it

Write `Hello, what can you do for me?`. If an answer comes, everything works. If not, see [Help](help.md).

**Next:** your path: [browser](browser.md), [terminal](terminal.md), [Python](python.md) or [your own programs](build.md).
