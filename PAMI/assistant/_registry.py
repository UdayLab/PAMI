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

MODELS = {QWEN4_35B_A3B.name: QWEN4_35B_A3B}
DEFAULT_MODEL = QWEN4_35B_A3B.name


@dataclass(frozen=True)
class Build:
    """A prebuilt archive of llama.cpp, which provides the llama-server program."""

    name: str
    url: str
    sha256: str
    extra: tuple = ()          # further archives (url, sha256) unpacked into the same folder, such as the CUDA runtime


_RELEASE = "b13718"            # llama.cpp release of 2026-12-26 (Qwen4 is supported since 2026-12-03)
_BASE = f"https://github.com/ggml-org/llama.cpp/releases/download/{_RELEASE}/"

BUILDS = {
    "linux-x64-cpu": Build(
        name=f"llama-{_RELEASE}-bin-ubuntu-x64",
        url=_BASE + f"llama-{_RELEASE}-bin-ubuntu-x64.tar.gz",
        sha256="0aeb71e7a2227da4e52ce64b9af50a5eb7d232730f846cd3d586392cbd50e0ff"),
    "linux-x64-cuda": Build(
        name=f"llama-{_RELEASE}-bin-ubuntu-cuda-12.8-x64",
        url=_BASE + f"llama-{_RELEASE}-bin-ubuntu-cuda-12.8-x64.tar.gz",
        sha256="6b957dfd604038f21d3173ef71cf99f723b7f87168b056dab8a62518e65ee7f7",
        extra=((_BASE + f"cudart-llama-{_RELEASE}-bin-ubuntu-cuda-12.8-x64.tar.gz",
                "b6ed884abfb3e0633dfce4ee9fe3c7ec37faa0664b7b5277a007f95b971b7c95"),)),
}
LLAMA_CPP_RELEASE = _RELEASE
