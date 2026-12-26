from io import BytesIO
from urllib.error import URLError

import pytest

from PAMI import datasets


def test_available_variants():
    assert "Chess" in datasets.available()
    assert "Chess" not in datasets.available("fuzzyTransactional")
    with pytest.raises(ValueError, match="transactional"):
        datasets.load("Chess", "fuzzyTransactional")


def test_cache_is_separate_for_each_kind(tmp_path, monkeypatch):
    monkeypatch.setattr(datasets.Path, "home", lambda: tmp_path)

    def download(url, timeout):
        response = BytesIO(url.full_url.encode())
        response.headers = {}
        return response

    monkeypatch.setattr(datasets, "urlopen", download)
    path = datasets.load("Retail")
    fuzzy = datasets.load("Retail", "temporal")
    assert datasets.Path(path).read_bytes() != datasets.Path(fuzzy).read_bytes()

    def offline(url, timeout):
        raise URLError("offline")

    monkeypatch.setattr(datasets, "urlopen", offline)
    assert datasets.load("Retail") == path
    assert datasets.load("Retail", "temporal") == fuzzy


def test_kind_names_of_earlier_releases():
    # the server folders fuzzyDatabases and spatioTemporalDatabases were replaced; the old kind names still work
    for old, new in (("fuzzy", "fuzzyTransactional"), ("spatiotemporal", "georeferencedTemporal")):
        with pytest.warns(DeprecationWarning, match=new):
            assert datasets.available(old) == datasets.available(new)


def _zipResponse(members):
    import zipfile
    buffer = BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for member, text in members.items():
            archive.writestr(member, text)
    response = BytesIO(buffer.getvalue())
    response.headers = {"Content-Length": str(len(buffer.getvalue()))}
    return response


def test_georeferenced_archive_is_unpacked_once(tmp_path, monkeypatch):
    monkeypatch.setattr(datasets.Path, "home", lambda: tmp_path)
    urls = []

    def download(url, timeout):
        urls.append(url.full_url)
        return _zipResponse({"Temporal_soramame.csv": "1\ta\tb\n", "neighbours_40.txt": "a\tb\n"})

    monkeypatch.setattr(datasets, "urlopen", download)
    folder = datasets.load("soramame", "georeferencedTemporal")
    assert urls == [datasets._BASE_URL + "georeferencedTemporalDatabase/georeferencedTemporalsoramame.zip"]
    assert sorted(path.name for path in datasets.Path(folder).iterdir()) == ["Temporal_soramame.csv",
                                                                              "neighbours_40.txt"]
    assert not any(path.suffix == ".zip" for path in datasets.Path(folder).parent.iterdir())
    assert datasets.load("soramame", "georeferencedTemporal") == folder
    assert len(urls) == 1


def test_archive_paths_cannot_leave_the_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(datasets.Path, "home", lambda: tmp_path)
    monkeypatch.setattr(datasets, "urlopen", lambda url, timeout: _zipResponse({"../../escaped.txt": "x"}))
    with pytest.raises(OSError, match="Unsafe path"):
        datasets.load("soramame", "georeferencedTransactional")
    assert not any(path.name == "escaped.txt" for path in tmp_path.parent.rglob("escaped.txt"))
    assert not (tmp_path / ".cache" / "pami" / "datasets" / "georeferencedTransactional" / "soramame").exists()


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
