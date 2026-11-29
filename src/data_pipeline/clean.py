"""ETAPA 2 — Limpeza e tratamento do histórico bruto."""
import json

import pandas as pd

from src.config import (CLEAN_HISTORY, CLEANING_REPORT, EXCLUDE_PATTERN,
                        MAX_COMMIT_FILES, RAW_HISTORY)


def assign_file_ids(df):
    """Dá um id estável a cada arquivo, seguindo renomeações (df em ordem topológica do Git).

    Retorna (ids, caminho_atual). Modificações em caminhos já renomeados/removidos (comuns em
    commits de branches de manutenção) são atribuídas ao arquivo original, sem criar "fantasmas".
    """
    canon, retired, cur, ids, paths, nxt = {}, {}, {}, [], [], 0
    for ct, old, new in zip(df.change_type, df.old_path, df.new_path):
        if ct == "ADD":
            fid, nxt = nxt, nxt + 1
            canon[new] = fid
            cur[fid] = new
        elif ct == "DELETE":
            fid = canon.pop(old, None)
            if fid is None:
                fid = retired.get(old)
            if fid is None:
                fid, nxt = nxt, nxt + 1
                cur[fid] = old
            retired[old] = fid
        elif ct == "RENAME":
            fid = canon.pop(old, None)
            if fid is None:
                fid = retired.get(old)
            if fid is None:
                fid, nxt = nxt, nxt + 1
            retired[old] = fid
            canon[new] = fid
            cur[fid] = new
        else:  # MODIFY e demais
            fid = canon.get(new)
            if fid is None:
                fid = retired.get(new)
            if fid is None:
                fid, nxt = nxt, nxt + 1
                canon[new] = fid
                cur[fid] = new
        ids.append(fid)
        paths.append(cur[fid])
    return ids, paths


def clean_history(raw=RAW_HISTORY, out=CLEAN_HISTORY, report_path=CLEANING_REPORT):
    df = pd.read_csv(raw)
    for col in ["old_path", "new_path"]:
        df[col] = df[col].str.replace("\\", "/", regex=False)
    report = {"registros_brutos": int(len(df)), "commits_brutos": int(df.commit.nunique())}

    df["date"] = pd.to_datetime(df["date"], utc=True).dt.tz_localize(None)
    df["path"] = df["new_path"].fillna(df["old_path"])

    df = df.drop_duplicates(["commit", "old_path", "new_path"])
    report["apos_remover_duplicatas"] = int(len(df))

    # Commits em massa (refactor/reformatação/migração de layout) não medem "esforço de mudança":
    # suas MODIFICAÇÕES são descartadas. ADD/DELETE/RENAME são mantidos (flag bulk) apenas para
    # rastrear o ciclo de vida dos arquivos; não contam como alteração em features nem rótulo.
    df["bulk"] = df["commit_size"] > MAX_COMMIT_FILES
    df = df[~df["bulk"] | df["change_type"].isin(["ADD", "DELETE", "RENAME"])]
    report[f"apos_filtrar_commits_em_massa_>{MAX_COMMIT_FILES}_arquivos"] = int(len(df))
    report["eventos_estruturais_em_commits_em_massa"] = int(df["bulk"].sum())

    df = df[~df["path"].str.contains(EXCLUDE_PATTERN, regex=True)]
    report["apos_remover_testes_docs_vendor_build"] = int(len(df))

    for col in ["added", "deleted", "complexity", "nloc"]:
        report[f"nulos_{col}"] = int(df[col].isna().sum())
        df[col] = df[col].fillna(0).clip(lower=0)      # complexidade ausente (ex.: arquivo vazio) vira 0

    # Ids de arquivo (rastreio de renomeações) precisam seguir a ORDEM TOPOLÓGICA do Git, não a data:
    # commits de branches de manutenção podem ter data posterior a um rename que os antecede no grafo.
    if df["date"].iloc[0] > df["date"].iloc[-1]:      # PyDriller devolveu do mais novo ao mais antigo
        df = df.iloc[::-1]
    df = df.reset_index(drop=True)
    df["file_id"], df["path"] = assign_file_ids(df)
    df = df.sort_values("date", kind="stable").reset_index(drop=True)   # a partir daqui, ordem temporal

    report["registros_limpos"] = int(len(df))
    report["arquivos_distintos"] = int(df.file_id.nunique())
    report["periodo"] = [str(df.date.min().date()), str(df.date.max().date())]

    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[clean]", json.dumps(report, ensure_ascii=False))
    return df
