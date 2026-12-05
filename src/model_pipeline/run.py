
"""Pipeline de modelos: experimentos -> campeão -> avaliação final -> binário (.joblib)."""

import json
from datetime import datetime

import joblib
import pandas as pd
from sklearn.inspection import permutation_importance

# Importa as configurações do projeto:
# - DATASET: caminho do conjunto de dados.
# - FEATURES: colunas utilizadas como entradas do modelo.
# - TARGET: variável que o modelo deve prever.
# - THRESHOLD: limiar de classificação.
# - MODEL_FILE: caminho onde o modelo treinado será salvo.
# - MODEL_CARD: caminho da ficha técnica do modelo.
# - EXPERIMENTS_FILE: arquivo com os resultados dos experimentos.
# - MODELS_DIR: diretório de armazenamento dos modelos.
# - SEED: semente para reprodutibilidade.
from src.config import (DATASET, EXPERIMENTS_FILE, FEATURE_MONTHS, FEATURES, LABEL_MONTHS,
                        MODEL_CARD, MODEL_FILE, MODELS_DIR, SEED, TARGET, THRESHOLD)

# Importa funções responsáveis pelos experimentos:
# candidates(): retorna os modelos candidatos.
# run_experiments(): executa os experimentos com validação temporal.
# score(): calcula as métricas de avaliação do modelo.
from src.model_pipeline.experiment import candidates, run_experiments, score


def main():
    # Carrega o dataset a partir do arquivo CSV.
    df = pd.read_csv(DATASET)

    # Exibe informações gerais sobre os dados:
    # - Quantidade de linhas.
    # - Quantidade de datas de corte distintas.
    # - Proporção de exemplos positivos (arquivos alterados).
    print(f"Dataset: {len(df)} linhas | {df.split_date.nunique()} cortes | % alterados {df[TARGET].mean():.1%}")

    # ---------------------------------------------------------
    # ETAPA 1: EXECUÇÃO DOS EXPERIMENTOS E SELEÇÃO DO CAMPEÃO
    # ---------------------------------------------------------

    print("\n[1/3] Experimentos (validação temporal, janela expansiva):")

    # Executa os experimentos com os modelos candidatos.
    # A validação temporal utiliza cortes cronológicos,
    # simulando o treinamento com dados passados e a validação
    # com dados posteriores.
    #
    # res: tabela com os resultados dos modelos.
    # holdout: data do corte reservado para avaliação final.
    # cv_dates: datas utilizadas na validação cruzada temporal.
    res, holdout, cv_dates = run_experiments(df)

    # Garante que o diretório de armazenamento dos modelos exista.
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # Salva os resultados dos experimentos em um arquivo CSV.
    res.to_csv(EXPERIMENTS_FILE, index=False)

    # Seleciona o primeiro modelo da tabela de resultados.
    # A ordenação é baseada no desempenho dos experimentos,
    # utilizando a maior AUC média na validação.
    champion = res.iloc[0]["model"]

    print(f"\nCampeão (maior AUC médio na validação): {champion}")

    # ---------------------------------------------------------
    # ETAPA 2: AVALIAÇÃO FINAL NO CONJUNTO HOLDOUT
    # ---------------------------------------------------------

    print(f"\n[2/3] Avaliação final no corte mais recente ({holdout}), nunca visto na seleção:")

    # Separa os dados de treinamento e teste.
    #
    # train: registros anteriores à data de holdout.
    # test: registros pertencentes exclusivamente ao corte holdout.
    #
    # O holdout não participa da seleção do modelo, permitindo
    # avaliar seu desempenho em dados temporais não utilizados
    # durante os experimentos.
    train, test = df[df.split_date < holdout], df[df.split_date == holdout]

    # Dicionário para armazenar as métricas dos modelos avaliados.
    final = {}

    # Compara dois modelos:
    # - baseline_prior: modelo de referência (baseline).
    # - champion: modelo selecionado como campeão nos experimentos.
    for name in ["baseline_prior", champion]:

        # Obtém uma instância do modelo correspondente.
        m = candidates()[name]

        # Treina o modelo utilizando somente os dados anteriores ao holdout.
        m.fit(train[FEATURES], train[TARGET])

        # Calcula as métricas utilizando as probabilidades previstas
        # para a classe positiva.
        #
        # predict_proba() retorna as probabilidades de cada classe.
        # [:, 1] seleciona a probabilidade da classe positiva.
        final[name] = score(test[TARGET], m.predict_proba(test[FEATURES])[:, 1])

        # Exibe as métricas com três casas decimais.
        print(f"  {name:20s}", {k: round(v, 3) for k, v in final[name].items()})

    # Treina novamente o campeão utilizando os dados anteriores
    # ao holdout, para calcular a importância das variáveis.
    champ = candidates()[champion].fit(train[FEATURES], train[TARGET])

    # Inicializa o dicionário que armazenará a importância das features.
    importance = {}

    # A importância por permutação só será calculada quando
    # o conjunto de teste possuir as duas classes (0 e 1).
    if test[TARGET].nunique() > 1:

        # Calcula a importância das variáveis por permutação.
        #
        # A técnica embaralha os valores de cada variável e observa
        # quanto o desempenho do modelo diminui.
        #
        # scoring="roc_auc": utiliza a AUC como métrica.
        # n_repeats=10: repete o embaralhamento 10 vezes.
        # random_state=SEED: garante reprodutibilidade.
        pi = permutation_importance(champ, test[FEATURES], test[TARGET], scoring="roc_auc",
                                    n_repeats=10, random_state=SEED)

        # Associa cada feature à sua importância média.
        # Os resultados são ordenados da maior para a menor importância.
        importance = dict(sorted(zip(FEATURES, map(float, pi.importances_mean)), key=lambda x: -x[1]))

        print("\nImportância por permutação (queda de AUC):")

        # Exibe a importância de cada variável.
        # Valores positivos indicam queda de desempenho após a permutação.
        for k, v in importance.items():
            print(f"  {k:24s}{v:+.4f}")

    # ---------------------------------------------------------
    # ETAPA 3: TREINAMENTO FINAL E SALVAMENTO DO MODELO
    # ---------------------------------------------------------

    print("\n[3/3] Treino final do campeão com todos os cortes e geração do binário:")

    # Cria uma nova instância do modelo campeão e realiza
    # o treinamento utilizando TODO o dataset disponível.
    #
    # Diferentemente da avaliação anterior, aqui os dados do
    # holdout também são utilizados, pois a avaliação final já foi
    # realizada e o objetivo agora é gerar o modelo de produção.
    model = candidates()[champion].fit(df[FEATURES], df[TARGET])

    # Serializa e salva o modelo treinado no formato .joblib.
    # Isso permite carregá-lo posteriormente sem precisar
    # executar novamente todo o processo de treinamento.
    joblib.dump(model, MODEL_FILE)

    # Cria a ficha técnica (Model Card) com informações
    # sobre o modelo, treinamento e resultados obtidos.
    card = {

        # Nome do modelo selecionado como campeão.
        "champion": champion,

        # Data e horário em que o treinamento final foi realizado.
        "trained_at": datetime.now().isoformat(timespec="seconds"),

        # Lista de variáveis utilizadas pelo modelo.
        "features": FEATURES,

        # Limiar utilizado para transformar probabilidades em classes.
        "threshold": THRESHOLD,

        # Quantidade de meses utilizados para construir as features.
        "feature_months": FEATURE_MONTHS,

        # Horizonte temporal utilizado para definir o rótulo.
        "label_months": LABEL_MONTHS,

        # Quantidade total de amostras utilizadas no treinamento.
        "n_samples": int(len(df)),

        # Proporção de exemplos positivos no dataset.
        "positive_rate": float(df[TARGET].mean()),

        # Resultados dos experimentos com quatro casas decimais.
        "cv_results": res.round(4).to_dict(orient="records"),

        # Data do corte reservado para a avaliação final.
        "holdout_date": holdout,

        # Métricas obtidas na avaliação final dos modelos.
        "holdout_metrics": final,

        # Importância das variáveis calculada por permutação.
        "permutation_importance": importance,
    }

    # Salva a ficha técnica no formato JSON.
    # indent=2: organiza o arquivo com identação.
    # ensure_ascii=False: preserva caracteres especiais.
    MODEL_CARD.write_text(json.dumps(card, indent=2, ensure_ascii=False), encoding="utf-8")

    # Exibe os caminhos dos arquivos gerados.
    print(f"  Modelo: {MODEL_FILE}\n  Ficha : {MODEL_CARD}\n  Tabela: {EXPERIMENTS_FILE}")


# Garante que main() seja executada somente quando
# este arquivo for executado diretamente.
# Se for importado por outro módulo, a função não será executada automaticamente.
if __name__ == "__main__":
    main()
