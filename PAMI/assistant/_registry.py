"""The open-weight models and the llama.cpp builds that PAMI.assistant can download.

Every file is pinned by revision and SHA-256, so that a download is verified before it is used. A quantization is a
tuple of (path in the repository, size in bytes, SHA-256) of its GGUF files; llama.cpp loads a split model from its
first file.
"""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Model:
    """An open-weight model in GGUF format on Hugging Face."""

    name: str
    repository: str
    revision: str
    license: str
    source: str
    quantizations: dict = field(default_factory=dict)
    description: str = ""


# Qwen's newest open-weight model (published on 2026-12-03), the default until the benchmark of PAMI.assistant ranks
# the candidate models. The GGUF conversion is unsloth's; the original weights are Qwen/Qwen4-35B-A3B (Apache 2.0).
# The quantizations are listed from the smallest to the largest.
QWEN4_35B_A3B = Model(
    name="Qwen4-35B-A3B",
    repository="unsloth/Qwen4-35B-A3B-GGUF",
    revision="3260a77d6f04ad2a5b227b1915b6a1d148140fad",
    license="Apache-2.0",
    source="https://huggingface.co/Qwen/Qwen4-35B-A3B",
    description="Mixture of experts with 35B parameters, about 3B of them active per token.",
    quantizations={
        "UD-IQ2_XXS": (
            ("UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf",
             11876524128, "a3279790ac5ed52479275f9d7877f473f98261620541184d51a46d4414e2cc3b"),
            ("UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf",
             11520258240, "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4"),
        ),
        "UD-IQ2_M": (
            ("UD-IQ2_M/Qwen4-35B-A3B-UD-IQ2_M-00001-of-00002.gguf",
             15092736096, "8d1e8959bfc6d8311ddb67caf71b3334fccff0d74550abccf89b92babd1327cd"),
            ("UD-IQ2_M/Qwen4-35B-A3B-UD-IQ2_M-00002-of-00002.gguf",
             11520258240, "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4"),
        ),
        "UD-Q2_K_XL": (
            ("UD-Q2_K_XL/Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf",
             16161538144, "f24fad17c2c44302e95b501338790ab60b71da283e91460c4222a420cf01d406"),
            ("UD-Q2_K_XL/Qwen4-35B-A3B-UD-Q2_K_XL-00002-of-00002.gguf",
             11520258240, "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4"),
        ),
        "UD-IQ3_XXS": (
            ("UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf",
             17214963808, "baf836c679dd4613b4a91948a70e9aa7ca7ce4f5195083f9e46b60b6c0cd9f30"),
            ("UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00002-of-00002.gguf",
             11520258240, "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4"),
        ),
        "UD-Q3_K_XL": (
            ("UD-Q3_K_XL/Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf",
             19360743520, "8f74f0d5a9dda914c5dc2046249002d529cdbb84155559514921779d68b61810"),
            ("UD-Q3_K_XL/Qwen4-35B-A3B-UD-Q3_K_XL-00002-of-00002.gguf",
             11520258240, "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4"),
        ),
        "UD-IQ4_XS": (
            ("UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf",
             20516282464, "9ac1d6d207656af457571f7acd06896f0af1a71c40cd14ea1c99d2c1d2bd1832"),
            ("UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf",
             11520258240, "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4"),
        ),
        "UD-Q4_K_M": (
            ("UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf",
             23664328800, "d37d19099ff3c2eebc58c0bea9e0919fb4a1a4697d61e6081660762489b5f433"),
            ("UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf",
             11520258240, "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4"),
        ),
        "Q8_0": (
            ("Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf",
             38232743776, "6c05843b3969dfe5cddd363859390cbd3c945442feee71928c03a15ac539ba04"),
            ("Q8_0/Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf",
             21760487616, "537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e"),
        ),
    },
)

# Two smaller models of the same family for machines with less memory (published on 2026-02-27; Apache 2.0). Their
# model cards document tool calls. The quality of their answers about PAMI has not been measured yet; the command
# python -m PAMI.assistant.benchmark measures it.
QWEN35_9B = Model(
    name="Qwen3.5-9B",
    repository="unsloth/Qwen3.5-9B-GGUF",
    revision="3885219b6810b007914f3a7950a8d1b469d598a5",
    license="Apache-2.0",
    source="https://huggingface.co/Qwen/Qwen3.5-9B",
    description="Dense model with 9B parameters.",
    quantizations={
        "UD-Q3_K_XL": (("Qwen3.5-9B-UD-Q3_K_XL.gguf", 5053834464,
                        "aae0879e1be99ce93f0d56217f8185a399e25ad68a8ebbc095f362706283062f"),),
        "Q4_K_M": (("Qwen3.5-9B-Q4_K_M.gguf", 5680522464,
                    "03b74727a860a56338e042c4420bb3f04b2fec5734175f4cb9fa853daf52b7e8"),),
        "Q5_K_M": (("Qwen3.5-9B-Q5_K_M.gguf", 6577841376,
                    "dc2a39aef291f91a9116ad214058da0d86eb648743a124bd8c333787c4b9c91c"),),
        "Q6_K": (("Qwen3.5-9B-Q6_K.gguf", 7458301152,
                  "91898433cf5ce0a8f45516a4cc3e9343b6e01d052d01f684309098c66a326c59"),),
        "Q8_0": (("Qwen3.5-9B-Q8_0.gguf", 9527502048,
                  "809626574d0cb43d4becfa56169980da2bb448f2299270f7be443cb89d0a6ae4"),),
    },
)

QWEN35_4B = Model(
    name="Qwen3.5-4B",
    repository="unsloth/Qwen3.5-4B-GGUF",
    revision="e87f176479d0855a907a41277aca2f8ee7a09523",
    license="Apache-2.0",
    source="https://huggingface.co/Qwen/Qwen3.5-4B",
    description="Dense model with 4B parameters.",
    quantizations={
        "UD-IQ3_XXS": (("Qwen3.5-4B-UD-IQ3_XXS.gguf", 1949047968,
                        "00aab66a2359a9afc52f0ab757e61f9be1656e6fcaba8468bd95579a8b2cbc40"),),
        "UD-Q3_K_XL": (("Qwen3.5-4B-UD-Q3_K_XL.gguf", 2436420768,
                        "1874727e4bb6ac23fd0cd134ac6562d2759fe44f37fa68c55197b36526da4e37"),),
        "Q4_K_M": (("Qwen3.5-4B-Q4_K_M.gguf", 2740937888,
                    "00fe7986ff5f6b463e62455821146049db6f9313603938a70800d1fb69ef11a4"),),
        "Q5_K_M": (("Qwen3.5-4B-Q5_K_M.gguf", 3143656608,
                    "8814232b85594dcd46c50e5b8b29324a7efe9e746edbe8a3d1df3d3fce7aad39"),),
        "Q8_0": (("Qwen3.5-4B-Q8_0.gguf", 4482403488,
                  "10cc391b403021dd11c614679d2fd92f611c3681d29e29651b717316965d61e1"),),
    },
)

# Models of other makers, which PAMI lists after those of Qwen; all have run with the tools of PAMI.chat.
GPT_OSS_20B = Model(
    name="gpt-oss-20b",
    repository="ggml-org/gpt-oss-20b-GGUF",
    revision="41e8a94d15d62070b36cf4553a0250717ecf46b8",
    license="Apache-2.0",
    source="https://huggingface.co/openai/gpt-oss-20b",
    description="Mixture of experts of OpenAI with 21B parameters, 3.6B of them active per token.",
    quantizations={
        "MXFP4": (("gpt-oss-20b-MXFP4.gguf", 12109566624,
                   "27cd6c432c7672cb812a92f611cf3ba7bbc35928262bb1e1253ff4ee6ae35901"),),
    },
)

GEMMA4_26B = Model(
    name="Gemma-4-26B-A4B",
    repository="unsloth/gemma-4-26B-A4B-it-qat-GGUF",
    revision="7b92b5b28818151e8669af2e45e88d6086f490dd",
    license="Apache-2.0",
    source="https://huggingface.co/google/gemma-4-26B-A4B-it-qat-q4_0-unquantized",
    description="Mixture of experts of Google with 26B parameters, about 4B of them active per token.",
    quantizations={
        "UD-Q4_K_XL": (("gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf", 14249047104,
                        "a7c5bc715f5ff8e99a3e8901ce7d2b42b402c669bf24f7c5250747633d0f5891"),),
    },
)

MINISTRAL3_14B = Model(
    name="Ministral-3-14B",
    repository="unsloth/Ministral-3-14B-Instruct-2512-GGUF",
    revision="9b948841b705cc11285ff274b84ba6c885908b19",
    license="Apache-2.0",
    source="https://huggingface.co/mistralai/Ministral-3-14B-Instruct-2512",
    description="Dense model of Mistral AI with 14B parameters.",
    quantizations={
        "Q4_K_M": (("Ministral-3-14B-Instruct-2512-Q4_K_M.gguf", 8239067840,
                    "76ce697c065f2e40f1e8e958118b02cab38e2c10a6015f7d7908036a292dc8c8"),),
        "Q8_0": (("Ministral-3-14B-Instruct-2512-Q8_0.gguf", 14359311040,
                  "29b33688b32cd953d330554b1ef36e84ed1d37043d6ac805c842c43bfbd0f0da"),),
    },
)

GRANITE42_8B = Model(
    name="Granite-4.2-8B",
    repository="ibm-granite/granite-4.2-8b-GGUF",
    revision="40810e10af3567962da08f06a982d795f4238bd5",
    license="Apache-2.0",
    source="https://huggingface.co/ibm-granite/granite-4.2-8b",
    description="Dense model of IBM with 8B parameters.",
    quantizations={
        "Q4_K_M": (("granite-4.2-8b-Q4_K_M.gguf", 5347917952,
                    "16a9369d0805f80b7377d25d87f937a90c05dc04ad79173a52001e42c9aab311"),),
        "Q8_0": (("granite-4.2-8b-Q8_0.gguf", 9345613952,
                  "fb66ad5750680c77c76b9dc095961375f14fc88ba15fd5fc084ef6e6701bad77"),),
    },
)

# those of Qwen from the largest to the smallest, which PAMI takes if the user names none, and then the others
MODELS = {model.name: model for model in (QWEN4_35B_A3B, QWEN35_9B, QWEN35_4B, GPT_OSS_20B, GEMMA4_26B, MINISTRAL3_14B,
                                          GRANITE42_8B)}
DEFAULT_MODEL = QWEN4_35B_A3B.name


@dataclass(frozen=True)
class Build:
    """A prebuilt archive of llama.cpp, which provides the llama-server program."""

    name: str
    url: str
    sha256: str
    size: int
    extra: tuple = ()    # further archives (url, sha256, size) unpacked into the same folder, such as the CUDA runtime


_RELEASE = "b13718"            # llama.cpp release of 2026-12-26 (Qwen4 is supported since 2026-12-03)
_BASE = f"https://github.com/ggml-org/llama.cpp/releases/download/{_RELEASE}/"


def _build(platform, suffix, sha256, size, *extra):
    name = f"llama-{_RELEASE}-bin-{platform}"
    return Build(name, _BASE + name + suffix, sha256, size, tuple((_BASE + file, *rest) for file, *rest in extra))


# The SHA-256 and the size of every archive are those that GitHub states for the release.
BUILDS = {
    "linux-x64-cpu": _build(
        "ubuntu-x64", ".tar.gz", "0aeb71e7a2227da4e52ce64b9af50a5eb7d232730f846cd3d586392cbd50e0ff", 24831735),
    "linux-x64-cuda": _build(
        "ubuntu-cuda-12.8-x64", ".tar.gz",
        "6b957dfd604038f21d3173ef71cf99f723b7f87168b056dab8a62518e65ee7f7", 244412626,
        (f"cudart-llama-{_RELEASE}-bin-ubuntu-cuda-12.8-x64.tar.gz",
         "b6ed884abfb3e0633dfce4ee9fe3c7ec37faa0664b7b5277a007f95b971b7c95", 594379728)),
    "linux-arm64-cpu": _build(
        "ubuntu-arm64", ".tar.gz", "1c5379eb3ff660da4472248c08b17ea96bba4b433c4350ce69fe2aa017d7891b", 20265659),
    "macos-arm64-cpu": _build(
        "macos-arm64", ".tar.gz", "51e7cdb802fd2cf885bee0ef85ae0af97c4d39527b25d0cc19825ac86fbfd852", 17924462),
    "windows-x64-cpu": _build(
        "win-cpu-x64", ".zip", "ca89c205048e38ec40f2408b8b9d1b5092db20c12e1ad4c71596c2c6f96a5c78", 27791604),
    "windows-x64-cuda": _build(
        "win-cuda-12.4-x64", ".zip", "bef620e2868ccc8826c800d74545df261291cd049a501afc9ce07708d61ca49e", 392403381,
        ("cudart-llama-bin-win-cuda-12.4-x64.zip",
         "8c79a9b226de4b3cacfd1f83d24f962d0773be79f1e7b75c6af4ded7e32ae1d6", 391443627)),
    "windows-arm64-cpu": _build(
        "win-cpu-arm64", ".zip", "6497a5d62c2417701ce5d7ec1080df771ca4f9cb6acee4f2d6c2785d67832ed9", 15610626),
}
LLAMA_CPP_RELEASE = _RELEASE
