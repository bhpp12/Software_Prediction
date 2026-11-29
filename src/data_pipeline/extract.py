"""ETAPA 1 — Extração: percorre o histórico Git com PyDriller (uma única vez)."""
from datetime import datetime

import pandas as pd
from pydriller import Repository

from src.config import CODE_EXT, RAW_HISTORY


def is_code(path):
    return path is not None and path.lower().endswith(CODE_EXT)


def extract_history(repo, since=None, to=None, out=RAW_HISTORY):
    """Gera uma linha por (commit, arquivo de código modificado)."""
    rows = []
    repo_iter = Repository(repo, since=since, to=to, only_no_merge=True, order="reverse")
    for i, c in enumerate(repo_iter.traverse_commits(), 1):
        mods = c.modified_files
        for f in mods:
            if not is_code(f.new_path or f.old_path):
                continue
            rows.append({
                "commit": c.hash,
                "date": c.committer_date.isoformat(),
                "author": c.author.email,
                "change_type": f.change_type.name,      # ADD / MODIFY / DELETE / RENAME
                "old_path": f.old_path,
                "new_path": f.new_path,
                "added": f.added_lines,
                "deleted": f.deleted_lines,
                "complexity": f.complexity,             # complexidade ciclomática (Lizard)
                "nloc": f.nloc,
                "commit_size": len(mods),               # nº de arquivos no commit (detecta commits em massa)
            })
        if i % 200 == 0:
            print(f"  ... {i} commits processados")
    df = pd.DataFrame(rows)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"[extract] {len(df)} registros (commit x arquivo) salvos em {out}")
    return df


def parse_date(s):
    return datetime.strptime(s, "%Y-%m-%d") if s else None
