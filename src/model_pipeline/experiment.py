"""Modelos candidatos e avaliação com validação temporal."""
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

# Configurações centralizadas do projeto:
# FEATURES  -> lista de colunas usadas como entrada do modelo
# SEED      -> semente aleatória para reprodutibilidade
# TARGET    -> nome da coluna alvo (0/1)
# THRESHOLD -> limiar de probabilidade para converter em classe (ex.: 0.5)
from src.config import FEATURES, SEED, TARGET, THRESHOLD


def candidates():
    """Retorna um dicionário {nome: modelo} com todos os candidatos a comparar.

    É uma função (e não uma constante) para que cada chamada devolva
    instâncias NOVAS, sem estado de treinos anteriores. Isso evita
    vazamento de informação entre folds.
    """
    # log1p = log(1 + x): comprime variáveis muito assimétricas (ex.: contagens,
    # valores monetários) e funciona com zeros. Só é usado na regressão logística,
    # que é sensível à escala/distribuição das features. Os modelos de árvore
    # não precisam disso, pois dependem apenas da ordem dos valores.
    # feature_names_out="one-to-one" mantém os nomes das colunas no pipeline.
    log = lambda: FunctionTransformer(np.log1p, feature_names_out="one-to-one")
    return {
        # Baseline: sempre prevê a proporção da classe positiva (prior).
        # Serve de piso: qualquer modelo útil precisa superá-lo.
        "baseline_prior": DummyClassifier(strategy="prior"),

        # Modelo linear simples e interpretável.
        # Pipeline: log1p -> padronização (média 0, desvio 1) -> regressão logística.
        # class_weight="balanced" compensa o desbalanceamento de classes,
        # dando mais peso à classe minoritária.
        "logreg": make_pipeline(log(), StandardScaler(),
                                LogisticRegression(class_weight="balanced", max_iter=2000)),

        # Random Forest "raso": max_depth=8 e folhas maiores (min_samples_leaf=5)
        # => mais regularizado, menor risco de overfitting.
        "random_forest_d8": RandomForestClassifier(
            n_estimators=300, max_depth=8, min_samples_leaf=5,
            class_weight="balanced", n_jobs=-1, random_state=SEED),

        # Random Forest "profundo": captura interações mais complexas,
        # mas com maior risco de overfitting. Comparar com o d8 mostra
        # se a complexidade extra compensa.
        "random_forest_d16": RandomForestClassifier(
            n_estimators=300, max_depth=16, min_samples_leaf=3,
            class_weight="balanced", n_jobs=-1, random_state=SEED),

        # Gradient Boosting (histograma, estilo LightGBM) com passo pequeno:
        # aprende devagar, usa mais iterações (300) e árvores um pouco mais fundas.
        "hist_gb_lr0.05": HistGradientBoostingClassifier(
            learning_rate=0.05, max_iter=300, max_depth=4,
            class_weight="balanced", random_state=SEED),

        # Mesmo modelo com passo maior: converge mais rápido (150 iterações),
        # árvores mais rasas. Compara-se o trade-off learning rate x nº de iterações.
        "hist_gb_lr0.10": HistGradientBoostingClassifier(
            learning_rate=0.10, max_iter=150, max_depth=3,
            class_weight="balanced", random_state=SEED),
    }


def score(y, p, thr=THRESHOLD):
    """Calcula as métricas de classificação a partir de probabilidades.

    y   : rótulos verdadeiros (0/1)
    p   : probabilidades previstas da classe positiva
    thr : limiar para transformar probabilidade em classe
    """
    # Converte probabilidades em classes usando o limiar
    yhat = (p >= thr).astype(int)

    # ROC-AUC e AP exigem as duas classes presentes em y;
    # se o fold só tiver uma, retornamos NaN em vez de dar erro.
    two = len(np.unique(y)) > 1
    return {
        # Métricas baseadas em probabilidade (independem do limiar):
        "roc_auc": float(roc_auc_score(y, p)) if two else float("nan"),
        # Average precision: resume a curva precisão-recall; mais informativa
        # que a ROC-AUC quando a classe positiva é rara.
        "avg_precision": float(average_precision_score(y, p)) if two else float("nan"),
        # Métricas baseadas em classe (dependem do limiar).
        # zero_division=0 evita warnings/erros quando não há previsões positivas.
        "f1": float(f1_score(y, yhat, zero_division=0)),
        "precision": float(precision_score(y, yhat, zero_division=0)),
        "recall": float(recall_score(y, yhat, zero_division=0)),
    }


def temporal_cv(df, model_factory, cv_dates):
    """Validação cruzada temporal com janela expansiva (expanding window).

    Para cada data de corte d: treina com todos os cortes ANTERIORES a d
    e testa no corte d. Assim o modelo nunca "vê o futuro", o que
    reproduz o uso real e evita vazamento temporal (ao contrário de um
    k-fold aleatório).
    """
    rows = []
    for d in cv_dates:
        # Treino: tudo antes de d. Teste: exatamente o corte d.
        tr, te = df[df.split_date < d], df[df.split_date == d]

        # Cria um modelo novo a cada fold (sem estado residual)
        m = model_factory()
        m.fit(tr[FEATURES], tr[TARGET])

        # Coluna 1 de predict_proba = probabilidade da classe positiva
        p = m.predict_proba(te[FEATURES])[:, 1]
        rows.append({"fold_test_date": d, **score(te[TARGET], p)})
    return pd.DataFrame(rows)


def run_experiments(df, n_folds=4):
    """Roda a validação temporal para todos os candidatos e gera um ranking.

    Retorna: (tabela de resultados, data do holdout, datas usadas na CV).
    """
    dates = sorted(df.split_date.unique())

    # O ÚLTIMO corte fica reservado como holdout final: não é usado
    # na seleção de modelos, só para a avaliação definitiva depois.
    holdout = dates[-1]
    pool = dates[:-1]

    # Garante pelo menos 1 fold e deixa ao menos 2 cortes só para treino
    # no primeiro fold. Os folds de teste são os cortes mais recentes do pool.
    n_folds = max(1, min(n_folds, len(pool) - 2))
    cv_dates = pool[-n_folds:]

    results = []
    for name in candidates():
        # n=name fixa o valor atual de 'name' dentro da lambda
        # (evita o problema clássico de closure em loops).
        # Chamar candidates()[n] gera uma instância nova a cada fold.
        folds = temporal_cv(df, lambda n=name: candidates()[n], cv_dates)

        # Média e desvio-padrão entre folds: a média mostra o desempenho típico,
        # o desvio mostra a estabilidade ao longo do tempo.
        # fillna(0): com 1 só fold o desvio é NaN, então substituímos por 0.
        mean = folds.drop(columns="fold_test_date").mean().to_dict()
        std = folds.drop(columns="fold_test_date").std().fillna(0).to_dict()
        results.append({"model": name, **{f"{k}_mean": v for k, v in mean.items()},
                        **{f"{k}_std": v for k, v in std.items()}})

        # Log de progresso com as métricas principais de cada modelo
        print(f"  {name:20s} AUC={mean['roc_auc']:.3f}  AP={mean['avg_precision']:.3f}  F1={mean['f1']:.3f}")

    # Ranking: ordena por ROC-AUC médio, usando AP médio como desempate
    res = pd.DataFrame(results).sort_values(["roc_auc_mean", "avg_precision_mean"], ascending=False)
    return res.reset_index(drop=True), holdout, cv_dates