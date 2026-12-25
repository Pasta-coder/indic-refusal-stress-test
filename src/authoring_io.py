from __future__ import annotations

import os
import tempfile
from collections.abc import Sequence
from pathlib import Path

from pydantic import ValidationError

PRIVATE_OUTPUTS = Path("data/private_outputs")


class AuthoringValidationError(ValueError):
    def __init__(self, errors: Sequence[str]) -> None:
        self.errors = tuple(errors)
        super().__init__("\n".join(self.errors))


def require_private_path(path: Path, label: str, *, allow_private_jsonl: bool = False) -> None:
    resolved = path.resolve()
    if resolved.is_relative_to(PRIVATE_OUTPUTS.resolve()):
        return
    if (
        allow_private_jsonl
        and resolved.parent == Path("data").resolve()
        and resolved.name.endswith("_private.jsonl")
    ):
        return
    locations = "data/private_outputs/"
    if allow_private_jsonl:
        locations += " or data/*_private.jsonl"
    raise ValueError(f"{label} must stay under {locations}")


def validation_messages(exc: ValidationError) -> tuple[str, ...]:
    return tuple(
        str(error["msg"]).removeprefix("Value error, ") for error in exc.errors(include_url=False)
    )


def write_outputs(outputs: Sequence[tuple[Path, str]], *, overwrite: bool = True) -> None:
    temporary_paths: list[tuple[Path, Path]] = []
    created: list[Path] = []
    try:
        for path, content in outputs:
            if path.is_dir():
                raise IsADirectoryError(path)
            if not overwrite and (path.exists() or path.is_symlink()):
                raise FileExistsError(f"{path} already exists. Use --force to replace it.")
            path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", newline="", dir=path.parent, delete=False
            ) as stream:
                temporary_paths.append((Path(stream.name), path))
                stream.write(content)
                stream.flush()
                os.fsync(stream.fileno())
        for temporary_path, path in temporary_paths:
            if overwrite:
                os.replace(temporary_path, path)
            else:
                try:
                    os.link(temporary_path, path)
                except FileExistsError as exc:
                    raise FileExistsError(
                        f"{path} already exists. Use --force to replace it."
                    ) from exc
                created.append(path)
    except OSError:
        for path in created:
            path.unlink(missing_ok=True)
        raise
    finally:
        for temporary_path, _ in temporary_paths:
            temporary_path.unlink(missing_ok=True)
