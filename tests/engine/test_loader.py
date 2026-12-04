"""CSV ingestion: encodings, delimiters, malformed input, limits, missing values.

The loader is the trust boundary: nothing downstream may see a half-parsed
file, and the uploaded dataset must never be modified.
"""

import io

import pytest

from neuralpilot.engine.loader import load_csv
from neuralpilot.errors import DatasetLoadError


def write(tmp_path, text: str, name: str = "data.csv", encoding: str = "utf-8"):
    path = tmp_path / name
    path.write_text(text, encoding=encoding)
    return path


def test_a_valid_csv_is_loaded_with_provenance(tmp_path):
    path = write(tmp_path, "a,b,label\n1,2.5,yes\n2,3.5,no\n3,4.5,yes\n")
    dataset = load_csv(path)

    assert (dataset.n_rows, dataset.n_cols) == (3, 3)
    assert list(dataset.frame.columns) == ["a", "b", "label"]
    assert dataset.frame["label"].tolist() == ["yes", "no", "yes"]
    assert dataset.name == "data.csv"
    assert dataset.encoding == "utf-8"
    assert dataset.delimiter == ","
    assert len(dataset.fingerprint) == 64
    assert dataset.assumptions  # missing-value convention is always recorded


def test_a_utf8_bom_is_stripped_from_the_first_column(tmp_path):
    path = tmp_path / "bom.csv"
    path.write_bytes("\ufeffa,b\n1,2\n".encode())
    dataset = load_csv(path)
    assert list(dataset.frame.columns) == ["a", "b"]
    assert dataset.encoding == "utf-8"


def test_a_cp1252_file_is_decoded_with_a_warning(tmp_path):
    path = tmp_path / "accents.csv"
    path.write_bytes("name,city\nAndré,Zürich\nJosé,Genève\n".encode("cp1252"))
    dataset = load_csv(path)

    assert dataset.encoding == "cp1252"
    assert dataset.frame["name"].tolist() == ["André", "José"]
    assert any("fallback encoding" in warning for warning in dataset.warnings)


def test_semicolon_delimiter_and_decimal_commas_are_understood(tmp_path):
    path = write(tmp_path, "name;value;label\nx;3,5;1\ny;4,25;0\nz;5,75;1\n")
    dataset = load_csv(path)

    assert dataset.delimiter == ";"
    assert dataset.frame["value"].tolist() == [3.5, 4.25, 5.75]
    assert any("non-comma delimiter" in warning for warning in dataset.warnings)
    assert any("decimal commas" in warning for warning in dataset.warnings)


def test_thousands_separators_are_removed(tmp_path):
    path = write(tmp_path, 'amount,label\n"1,200",1\n"3,450",0\n"12,000",1\n')
    dataset = load_csv(path)
    assert dataset.frame["amount"].tolist() == [1200, 3450, 12000]


def test_missing_tokens_become_nan(tmp_path):
    path = write(tmp_path, "a,b\n1,NA\n2,\n3,?\n4,n.a.\n5,ok\n")
    dataset = load_csv(path)
    assert int(dataset.frame["b"].isna().sum()) == 4
    assert dataset.frame["b"].iloc[4] == "ok"


def test_leading_zero_codes_are_not_coerced(tmp_path):
    path = write(tmp_path, "code,value\n007,1\n012,2\n")
    dataset = load_csv(path)
    assert dataset.frame["code"].astype(str).tolist() == ["007", "012"]
    assert dataset.frame["value"].tolist() == [1, 2]


def test_spaced_numbers_are_coerced_and_recorded_as_an_assumption(tmp_path):
    path = write(tmp_path, 'amount,label\n"1 200",1\n"2 300",0\n')
    dataset = load_csv(path)
    assert dataset.frame["amount"].tolist() == [1200, 2300]
    assert any("converted to numeric" in assumption for assumption in dataset.assumptions)


def test_more_rows_than_the_limit_is_an_error_not_a_truncation(tmp_path):
    path = write(tmp_path, "a,b\n1,2\n2,3\n3,4\n")
    with pytest.raises(DatasetLoadError) as caught:
        load_csv(path, max_rows=2)
    assert caught.value.details == {"max_rows": 2}


def test_more_columns_than_the_limit_is_an_error(tmp_path):
    path = write(tmp_path, "a,b,c\n1,2,3\n")
    with pytest.raises(DatasetLoadError) as caught:
        load_csv(path, max_cols=2)
    assert caught.value.details == {"columns": 3, "max_cols": 2}


def test_the_limits_are_inclusive(tmp_path):
    path = write(tmp_path, "a,b\n1,2\n2,3\n")
    dataset = load_csv(path, max_rows=2, max_cols=2)
    assert (dataset.n_rows, dataset.n_cols) == (2, 2)


def test_duplicate_headers_are_rejected(tmp_path):
    path = write(tmp_path, "a,a\n1,2\n")
    with pytest.raises(DatasetLoadError) as caught:
        load_csv(path)
    assert caught.value.details == {"columns": ["a"]}


def test_empty_headers_are_rejected(tmp_path):
    path = write(tmp_path, "a,,c\n1,2,3\n")
    with pytest.raises(DatasetLoadError) as caught:
        load_csv(path)
    assert caught.value.details == {"columns": [1]}


def test_a_header_without_rows_is_rejected(tmp_path):
    path = write(tmp_path, "a,b\n")
    with pytest.raises(DatasetLoadError):
        load_csv(path)


def test_an_empty_file_is_rejected(tmp_path):
    path = tmp_path / "empty.csv"
    path.write_bytes(b"")
    with pytest.raises(DatasetLoadError, match="empty"):
        load_csv(path)


def test_a_row_with_the_wrong_field_count_is_reported_with_its_line(tmp_path):
    path = write(tmp_path, "a,b\n1,2\n3\n")
    with pytest.raises(DatasetLoadError) as caught:
        load_csv(path)
    assert caught.value.details == {"line": 3, "fields": 1, "expected": 2}
    assert "malformed" in str(caught.value)


def test_a_row_with_too_many_fields_is_rejected(tmp_path):
    path = write(tmp_path, "a,b\n1,2\n3,4,5\n")
    with pytest.raises(DatasetLoadError) as caught:
        load_csv(path)
    assert caught.value.details == {"line": 3, "fields": 3, "expected": 2}


def test_a_missing_file_is_an_error(tmp_path):
    with pytest.raises(DatasetLoadError, match="could not read"):
        load_csv(tmp_path / "absent.csv")


def test_bytes_and_streams_are_accepted():
    payload = b"a,b\n1,2\n3,4\n"
    from_bytes = load_csv(payload)
    from_stream = load_csv(io.BytesIO(payload), name="stream.csv")
    assert from_bytes.frame.equals(from_stream.frame)
    assert from_stream.name == "stream.csv"


def test_loading_twice_returns_a_fresh_frame(tmp_path):
    path = write(tmp_path, "a,b\n1,2\n3,4\n")
    first = load_csv(path)
    first.frame.loc[0, "a"] = 999
    second = load_csv(path)
    assert second.frame.loc[0, "a"] == 1
    assert first.fingerprint == second.fingerprint
