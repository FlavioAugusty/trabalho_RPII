"""
Escrita idempotente de particoes JSONL(.gz) para data/raw/. Uma particao e
"baixada" se e somente se seu marcador `<arquivo>.done` existir -- se a
ingestao falhar no meio (ex.: crash na pagina 40 de 100), o `.done` nao e
escrito e a reexecucao refaz so aquela particao, nunca a base inteira.
"""
from __future__ import annotations

import gzip
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any


def partition_done(dest_path: Path) -> bool:
    return dest_path.with_suffix(dest_path.suffix + ".done").exists()


def write_jsonl_partition(records: Iterable[dict[str, Any]], dest_path: Path, force: bool = False) -> int:
    """Grava `records` como JSONL.gz em `dest_path`. Retorna a contagem de linhas gravadas.

    Se a particao ja estiver marcada como concluida (`.done` presente) e
    `force=False`, nao baixa de novo e retorna -1.
    """
    done_marker = dest_path.with_suffix(dest_path.suffix + ".done")
    if done_marker.exists() and not force:
        return -1

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with gzip.open(dest_path, "wt", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1

    done_marker.write_text(str(count), encoding="utf-8")
    return count


def read_jsonl_partition(path: Path) -> list[dict[str, Any]]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f]
