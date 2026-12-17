from io import BytesIO
from urllib.error import URLError

import pytest

from PAMI import datasets


def test_available_variants():
    assert "Chess" in datasets.available()
    assert "Chess" not in datasets.available("fuzzy")
    with pytest.raises(ValueError, match="transactional"):
        datasets.load("Chess", "fuzzy")


def test_cache_is_separate_for_each_kind(tmp_path, monkeypatch):
    monkeypatch.setattr(datasets.Path, "home", lambda: tmp_path)

    def download(url, timeout):
        response = BytesIO(url.full_url.encode())
        response.headers = {}
        return response

    monkeypatch.setattr(datasets, "urlopen", download)
    path = datasets.load("Retail")
    fuzzy = datasets.load("Retail", "fuzzy")
    assert datasets.Path(path).read_bytes() != datasets.Path(fuzzy).read_bytes()

    def offline(url, timeout):
        raise URLError("offline")

    monkeypatch.setattr(datasets, "urlopen", offline)
    assert datasets.load("Retail") == path
    assert datasets.load("Retail", "fuzzy") == fuzzy


def test_short_download_is_discarded(tmp_path, monkeypatch):
    monkeypatch.setattr(datasets.Path, "home", lambda: tmp_path)
    response = BytesIO(b"partial")
    response.headers = {"Content-Length": "100"}
    monkeypatch.setattr(datasets, "urlopen", lambda url, timeout: response)
    with pytest.raises(OSError, match="Incomplete"):
        datasets.load("Retail")
    assert not any(path.is_file() for path in tmp_path.rglob("*"))


def test_fuzzy_catalog_trailing_separator(tmp_path):
    from PAMI.coveragePattern.basic.FuzzyCMine import FuzzyCMine

    path = tmp_path / "fuzzy.csv"
    path.write_text("25.L\t25.M:0.4\t0.6\t \n")
    miner = FuzzyCMine(str(path), 0.5, 0.5, 1)
    miner.mine()
    assert miner.getPatterns() == {("25.M",): 0.6}


def test_external_transactions_use_default_separator(tmp_path, monkeypatch):
    monkeypatch.setattr(datasets.Path, "home", lambda: tmp_path)

    def download(url, timeout):
        assert url.full_url == "https://fimi.uantwerpen.be/data/mushroom.dat"
        data = b"12  4 8 \r\n9  9  2"
        response = BytesIO(data)
        response.headers = {"Content-Length": str(len(data))}
        return response

    monkeypatch.setattr(datasets, "urlopen", download)
    path = datasets.load("Mushroom")
    assert datasets.Path(path).read_bytes() == b"12\t4\t8\n9\t9\t2\n"
