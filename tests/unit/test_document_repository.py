import json

import pytest

from app.graph.state import RunContext
from app.repositories.document_repository import DocumentRepository


def test_utf8_roundtrip_and_delete(tmp_path):
    directory = tmp_path / "documents"
    documents = DocumentRepository(directory)
    context = RunContext(user_id="../Андрей")
    text = "  Отчёт\r\nс новой строки 📝  "
    documents.save(context, text)

    path = directory / f"{context.run_id}.json"
    assert list(directory.iterdir()) == [path]
    raw = path.read_text(encoding="utf-8")
    assert "Отчёт" in raw
    assert json.loads(raw) == {"user_name": context.user_id, "text": text}
    assert documents.read(context) == text

    documents.delete(context.run_id)
    documents.delete(context.run_id)
    with pytest.raises(FileNotFoundError):
        documents.read(context)


@pytest.mark.parametrize("operation", ["json.dump", "os.replace"])
def test_failed_write_keeps_previous_document_and_removes_temp_file(tmp_path, monkeypatch, operation):
    documents = DocumentRepository(tmp_path)
    context = RunContext()
    documents.save(context, "original")

    def fail(*args, **kwargs):
        raise OSError("disk full")

    with monkeypatch.context() as patch:
        patch.setattr(f"app.repositories.document_repository.{operation}", fail)
        with pytest.raises(OSError):
            documents.save(context, "replacement")
    assert documents.read(context) == "original"
    assert list(tmp_path.iterdir()) == [tmp_path / f"{context.run_id}.json"]


@pytest.mark.parametrize("raw", [
    b"\xff", b"{", b"[]", b'{"user_name":"other","text":"text"}', b'{"user_name":"owner"}',
    b'{"user_name":"owner","text":55}', b'{"user_name":"owner","text":" "}',
])
def test_invalid_document(tmp_path, raw):
    context = RunContext(user_id="owner")
    (tmp_path / f"{context.run_id}.json").write_bytes(raw)
    with pytest.raises(ValueError):
        DocumentRepository(tmp_path).read(context)


def test_reject_non_uuid_path(tmp_path):
    with pytest.raises(TypeError):
        DocumentRepository(tmp_path).delete("../other")
