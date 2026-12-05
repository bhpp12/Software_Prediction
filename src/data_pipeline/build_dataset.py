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

# Importa constantes de configuração (caminhos de arquivos, tamanhos das janelas e nomes das colunas)
from src.config import (CLEAN_HISTORY, DATASET, FEATURE_MONTHS, FEATURES,
                        LABEL_MONTHS, MAX_SPLITS, TARGET)


def snapshot(ev, T, fm, lm):
    """Gera um recorte (snapshot) com as features e o alvo de todos os arquivos ativos na data T."""
    # Garante que a data de corte T seja um objeto Timestamp do pandas
    T = pd.Timestamp(T)
    
    # Filtra todos os eventos ocorridos estritamente antes de T (usado para rastrear existência/ciclo de vida)
    before = ev[ev.date < T]                      # todos os eventos (ciclo de vida)
    
    # Filtra apenas alterações reais anteriores a T, ignorando commits em massa (ex: formatação global)
    nb = before[~before.bulk]                     # eventos "reais" de mudança (features)

    # Pega o registro mais recente de cada arquivo antes de T (assumindo que 'ev' está ordenado por data)
    last = before.drop_duplicates("file_id", keep="last")
    
    # Mantém apenas arquivos cujo último evento não foi remoção (DELETE), pegando o caminho atual e indexando por file_id
    alive = last[last.change_type != "DELETE"][["file_id", "path"]].rename(columns={"path": "file"})
    alive = alive.set_index("file_id")

    # Data da primeira aparição do arquivo no histórico (para calcular a idade do arquivo)
    first = before.groupby("file_id").date.min().rename("first_seen")
    
    # Extrai a data e as métricas estáticas (complexidade ciclomática e linhas de código) da última alteração real
    lastc = (nb.drop_duplicates("file_id", keep="last")
             .set_index("file_id")[["date", "complexity", "nloc"]]
             .rename(columns={"date": "last_change", "complexity": "cc_last", "nloc": "nloc_last"}))
    
    # Define a janela de extração de features: últimos 'fm' meses antes de T
    fw = nb[nb.date >= T - relativedelta(months=fm)]
    
    # Agrega métricas históricas do arquivo dentro da janela de features
    agg = fw.groupby("file_id").agg(
        n_changes=("commit", "size"),        # Quantidade de commits que alteraram o arquivo
        lines_added=("added", "sum"),        # Total de linhas adicionadas
        lines_removed=("deleted", "sum"),    # Total de linhas removidas
        cc_accum=("complexity", "sum"),      # Complexidade ciclomática acumulada nas alterações
        n_authors=("author", "nunique"))     # Quantidade de autores distintos que mexeram no arquivo
    
    # Calcula a frequência recente de alterações nos últimos 3 meses antes de T
    rec = (nb[nb.date >= T - relativedelta(months=3)]
           .groupby("file_id").size().rename("n_changes_3m"))

    # Junta todas as séries e tabelas calculadas usando o índice 'file_id' dos arquivos vivos
    df = alive.join(first).join(lastc).join(agg).join(rec)
    
    # Preenche com zero as métricas numéricas de arquivos que não sofreram alterações na janela
    for c in ["n_changes", "lines_added", "lines_removed", "cc_accum", "n_authors",
              "n_changes_3m", "cc_last", "nloc_last"]:
        df[c] = df[c].fillna(0)
        
    # Se o arquivo nunca teve alteração real (ex: só commit bulk), assume a data de criação como última alteração
    df["last_change"] = df["last_change"].fillna(df["first_seen"])
    
    # Cria features derivadas: churn total, idade do arquivo em dias e dias desde a última modificação
    df["churn"] = df.lines_added + df.lines_removed
    df["age_days"] = (T - df.first_seen).dt.days
    df["days_since_last_change"] = (T - df.last_change).dt.days

    # Define a janela futura de predição [T, T + lm) apenas com modificações reais (não-DELETE e não-bulk)
    window = ev[(ev.date >= T) & (ev.date < T + relativedelta(months=lm))
                & (ev.change_type != "DELETE") & (~ev.bulk)]
    
    # Cria a variável alvo (TARGET): 1 se o arquivo apareceu na janela futura, 0 caso contrário
    df[TARGET] = df.index.isin(set(window.file_id)).astype(int)
    
    # Insere a data do corte como primeira coluna em formato ISO (YYYY-MM-DD)
    df.insert(0, "split_date", T.date().isoformat())
    
    # Reseta o índice para tornar 'file_id' coluna e retorna apenas as colunas configuradas na ordem esperada
    return df.reset_index()[["split_date", "file_id", "file"] + FEATURES + [TARGET]]


def split_dates(ev, fm, lm, max_splits):
    """Datas de corte de trás para frente, espaçadas de lm meses, com janelas completas."""
    # Começa no ponto mais recente possível que ainda permita uma janela futura completa de 'lm' meses
    t = ev.date.max().normalize() - relativedelta(months=lm)
    out = []
    
    # Caminha para trás no tempo enquanto houver histórico suficiente para a janela de features ('fm')
    # e enquanto não atingir o limite máximo de cortes ('max_splits')
    while t - relativedelta(months=fm) >= ev.date.min() and len(out) < max_splits:
        out.append(t)
        # Recua 'lm' meses para evitar sobreposição entre as janelas de rótulo (data leakage)
        t = t - relativedelta(months=lm)
        
    # Retorna as datas ordenadas cronologicamente (da mais antiga para a mais recente)
    return sorted(out)


def build_dataset(clean=CLEAN_HISTORY, out=DATASET, fm=FEATURE_MONTHS, lm=LABEL_MONTHS,
                  max_splits=MAX_SPLITS):
    """Pipeline principal que lê o histórico limpo, gera os snapshots e salva o dataset consolidado."""
    # Carrega o CSV do histórico limpo convertendo a coluna 'date' para datetime
    ev = pd.read_csv(clean, parse_dates=["date"])
    
    # Calcula a lista de datas de corte válidas
    dates = split_dates(ev, fm, lm, max_splits)
    
    # Aborta a execução caso o repositório não tenha histórico suficiente para pelo menos 4 cortes temporais
    if len(dates) < 4:
        raise SystemExit(f"Histórico curto: só {len(dates)} datas de corte possíveis (mínimo 4). "
                         "Use um repositório com mais histórico ou reduza as janelas.")
                         
    # Gera um DataFrame de snapshot para cada data de corte
    parts = [snapshot(ev, t, fm, lm) for t in dates]
    
    # Empilha todos os snapshots em um único DataFrame final
    ds = pd.concat(parts, ignore_index=True)
    
    # Garante que o diretório de destino exista antes de salvar o arquivo
    out.parent.mkdir(parents=True, exist_ok=True)
    
    # Exporta o dataset final para CSV sem o índice numérico do pandas
    ds.to_csv(out, index=False)
    
    # Exibe um resumo estatístico com total de linhas, número de cortes, intervalo e desbalanceamento do alvo
    print(f"[dataset] {len(ds)} linhas, {len(dates)} cortes "
          f"({dates[0].date()} .. {dates[-1].date()}), % alterados = {ds[TARGET].mean():.1%}")
    return ds