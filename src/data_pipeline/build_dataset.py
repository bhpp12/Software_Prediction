"""ETAPA 3 — Carga: monta o dataset (arquivo x data de corte) com features e rótulo.

Para cada data de corte T:
  features = métricas do arquivo em [T - FEATURE_MONTHS, T)
  rótulo   = 1 se o arquivo foi alterado em [T, T + LABEL_MONTHS), senão 0
Só entram arquivos que existem em T (ainda não removidos).
Cortes consecutivos distam LABEL_MONTHS entre si => a janela de rótulo de um corte
nunca invade o corte seguinte (sem vazamento na validação temporal).
"""
import pandas as pd
from dateutil.relativedelta import relativedelta

from src.config import (CLEAN_HISTORY, DATASET, FEATURE_MONTHS, FEATURES,
                        LABEL_MONTHS, MAX_SPLITS, TARGET)


def snapshot(ev, T, fm, lm):
    T = pd.Timestamp(T)
    before = ev[ev.date < T]                      # todos os eventos (ciclo de vida)
    nb = before[~before.bulk]                     # eventos "reais" de mudança (features)

    last = before.drop_duplicates("file_id", keep="last")
    alive = last[last.change_type != "DELETE"][["file_id", "path"]].rename(columns={"path": "file"})
    alive = alive.set_index("file_id")

    first = before.groupby("file_id").date.min().rename("first_seen")
    lastc = (nb.drop_duplicates("file_id", keep="last")
             .set_index("file_id")[["date", "complexity", "nloc"]]
             .rename(columns={"date": "last_change", "complexity": "cc_last", "nloc": "nloc_last"}))
    fw = nb[nb.date >= T - relativedelta(months=fm)]
    agg = fw.groupby("file_id").agg(
        n_changes=("commit", "size"), lines_added=("added", "sum"),
        lines_removed=("deleted", "sum"), cc_accum=("complexity", "sum"),
        n_authors=("author", "nunique"))
    rec = (nb[nb.date >= T - relativedelta(months=3)]
           .groupby("file_id").size().rename("n_changes_3m"))

    df = alive.join(first).join(lastc).join(agg).join(rec)
    for c in ["n_changes", "lines_added", "lines_removed", "cc_accum", "n_authors",
              "n_changes_3m", "cc_last", "nloc_last"]:
        df[c] = df[c].fillna(0)
    df["last_change"] = df["last_change"].fillna(df["first_seen"])
    df["churn"] = df.lines_added + df.lines_removed
    df["age_days"] = (T - df.first_seen).dt.days
    df["days_since_last_change"] = (T - df.last_change).dt.days

    window = ev[(ev.date >= T) & (ev.date < T + relativedelta(months=lm))
                & (ev.change_type != "DELETE") & (~ev.bulk)]
    df[TARGET] = df.index.isin(set(window.file_id)).astype(int)
    df.insert(0, "split_date", T.date().isoformat())
    return df.reset_index()[["split_date", "file_id", "file"] + FEATURES + [TARGET]]


def split_dates(ev, fm, lm, max_splits):
    """Datas de corte de trás para frente, espaçadas de lm meses, com janelas completas."""
    t = ev.date.max().normalize() - relativedelta(months=lm)
    out = []
    while t - relativedelta(months=fm) >= ev.date.min() and len(out) < max_splits:
        out.append(t)
        t = t - relativedelta(months=lm)
    return sorted(out)


def build_dataset(clean=CLEAN_HISTORY, out=DATASET, fm=FEATURE_MONTHS, lm=LABEL_MONTHS,
                  max_splits=MAX_SPLITS):
    ev = pd.read_csv(clean, parse_dates=["date"])
    dates = split_dates(ev, fm, lm, max_splits)
    if len(dates) < 4:
        raise SystemExit(f"Histórico curto: só {len(dates)} datas de corte possíveis (mínimo 4). "
                         "Use um repositório com mais histórico ou reduza as janelas.")
    parts = [snapshot(ev, t, fm, lm) for t in dates]
    ds = pd.concat(parts, ignore_index=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    ds.to_csv(out, index=False)
    print(f"[dataset] {len(ds)} linhas, {len(dates)} cortes "
          f"({dates[0].date()} .. {dates[-1].date()}), % alterados = {ds[TARGET].mean():.1%}")
    return ds
