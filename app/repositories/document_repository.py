import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import UUID

from app.graph.state import RunContext


class DocumentRepository:
    """Store one UTF-8 document per run. Only UUIDs participate in file names."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory

    def _path(self, run_id: UUID) -> Path:
        if not isinstance(run_id, UUID):
            raise TypeError("Ожидался UUID запуска")
        return self.directory / f"{run_id}.json"

    def save(self, context: RunContext, text: str) -> None:
        target = self._path(context.run_id)
        self.directory.mkdir(parents=True, exist_ok=True)
        # Keep the temporary file on the target filesystem for atomic replacement.
        temporary = NamedTemporaryFile(mode="w", encoding="utf-8", dir=self.directory, delete=False)
        try:
            with temporary as stream:
                json.dump({"user_name": context.user_id, "text": text}, stream, ensure_ascii=False)
            os.replace(temporary.name, target)
        except BaseException:
            Path(temporary.name).unlink(missing_ok=True)
            raise

    def read(self, context: RunContext) -> str:
        data = json.loads(self._path(context.run_id).read_text(encoding="utf-8"))
        if not isinstance(data, dict) or data.get("user_name") != context.user_id:
            raise ValueError("Не удалось подтвердить владельца документа")
        text = data.get("text")
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Некорректный текст документа")
        return text

    def delete(self, run_id: UUID) -> None:
        self._path(run_id).unlink(missing_ok=True)
