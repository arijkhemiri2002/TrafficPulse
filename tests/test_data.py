"""Tests du téléchargement et du chargement des données."""

import gzip
import io
import zipfile
from datetime import datetime
from urllib.error import URLError

import pytest

from src.data import download
from src.data.download import DatasetError
from src.data.loader import RAW_SCHEMA, load_raw, validate
from src.utils.config import load_config

HEADER = ",".join(RAW_SCHEMA.fieldNames())
ROW_1 = "None,288.28,0.0,0.0,40,Clouds,scattered clouds,2012-10-02 09:00:00,5545"
ROW_2 = "Labor Day,290.1,1.5,0.0,90,Rain,light rain,2013-03-10 02:00:00,1200"


def write_csv(path, *rows, header=HEADER):
    # Fins de ligne CRLF, comme dans le fichier officiel.
    path.write_bytes(("\r\n".join((header, *rows)) + "\r\n").encode())
    return path


def make_archive(filename, content):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as bundle:
        bundle.writestr(f"{filename}.gz", gzip.compress(content))
    return buffer.getvalue()


@pytest.fixture
def fake_dataset(tmp_path, monkeypatch):
    """Remplace la source distante et le dossier cible par des données locales."""
    content = b"contenu officiel"
    settings = {"url": "https://exemple.invalid/a.zip", "filename": "data.csv",
                "sha256": download.sha256_of(content)}
    calls = []

    def fake_urlopen(url, timeout):
        calls.append(url)
        return io.BytesIO(make_archive("data.csv", content))

    monkeypatch.setattr(download, "load_config", lambda: {"dataset": settings})
    monkeypatch.setattr(download, "get_path", lambda key: tmp_path / "raw")
    monkeypatch.setattr(download, "urlopen", fake_urlopen)
    return settings, content, calls


def test_download_writes_verified_file_once(fake_dataset):
    _, content, calls = fake_dataset
    path = download.download_dataset()
    assert path.read_bytes() == content
    download.download_dataset()
    assert len(calls) == 1


def test_download_replaces_corrupted_file(fake_dataset):
    _, content, _ = fake_dataset
    path = download.download_dataset()
    path.write_bytes(b"corrompu")
    assert download.download_dataset().read_bytes() == content


def test_download_rejects_wrong_checksum(fake_dataset):
    settings, _, _ = fake_dataset
    settings["sha256"] = "0" * 64
    with pytest.raises(DatasetError, match="SHA-256"):
        download.download_dataset()
    assert not download.dataset_path().exists()


def test_download_reports_network_failure(fake_dataset, monkeypatch):
    def offline(url, timeout):
        raise URLError("hors ligne")

    monkeypatch.setattr(download, "urlopen", offline)
    with pytest.raises(DatasetError, match="manuellement"):
        download.download_dataset()


def test_extract_rejects_invalid_archive():
    with pytest.raises(DatasetError):
        download.extract_csv(b"pas un zip", "data.csv")


def test_load_raw_keeps_values_types_and_local_hours(spark, tmp_path):
    df = load_raw(spark, write_csv(tmp_path / "ok.csv", ROW_1, ROW_2))
    assert [f.dataType for f in df.schema] == [f.dataType for f in RAW_SCHEMA]
    rows = df.orderBy("date_time").collect()
    assert rows[0]["holiday"] == "None"
    assert rows[0]["traffic_volume"] == 5545
    assert rows[0]["date_time"] == datetime(2012, 10, 2, 9)
    # Heure inexistante lors du passage à l'heure d'été : elle doit rester intacte.
    assert rows[1]["date_time"] == datetime(2013, 3, 10, 2)


def test_load_raw_missing_file(spark, tmp_path):
    with pytest.raises(DatasetError, match="introuvable"):
        load_raw(spark, tmp_path / "absent.csv")


def test_load_raw_fails_on_malformed_row(spark, tmp_path):
    path = write_csv(tmp_path / "bad.csv", ROW_1.replace("5545", "beaucoup"))
    with pytest.raises(Exception, match="(?i)malformed"):
        load_raw(spark, path).collect()


def test_load_raw_fails_on_unexpected_header(spark, tmp_path):
    path = write_csv(tmp_path / "header.csv", ROW_1, header=HEADER.replace("temp", "autre"))
    with pytest.raises(Exception, match="(?i)header"):
        load_raw(spark, path).collect()


def test_validate_rejects_wrong_count_and_missing_target(spark, tmp_path):
    df = load_raw(spark, write_csv(tmp_path / "a.csv", ROW_1))
    with pytest.raises(DatasetError, match="1 lignes"):
        validate(df, expected_rows=2)
    df = load_raw(spark, write_csv(tmp_path / "b.csv", ROW_1.replace("5545", "")))
    with pytest.raises(DatasetError, match="sans date"):
        validate(df, expected_rows=1)


def test_official_dataset_is_conform(spark):
    if not download.dataset_path().is_file():
        pytest.skip("dataset absent : python main.py download")
    settings = load_config()["dataset"]
    assert download.is_valid(download.dataset_path(), settings["sha256"])
    summary = validate(load_raw(spark), settings["expected_rows"])
    assert (summary.first_date, summary.last_date) == (
        "2012-10-02 09:00:00",
        "2018-09-30 23:00:00",
    )
