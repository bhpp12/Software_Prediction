# PMS — Predição de Mudança de Software

Trabalho final da disciplina **Engenharia de Sistemas Inteligentes (CK0444)** — Universidade Federal do Ceará, semestre 2026-2.

**Integrantes:** Bruno Henrique Pacheco Prudêncio - 587906, Matheus Alves Cavalcante - 579229, Júlio Cesár de Lira Marinho

---

## 1. Sobre o projeto

### O problema

Em um projeto de software, nem todos os arquivos recebem a mesma atenção: alguns são alterados toda semana e outros ficam anos sem mudar. Saber **quais arquivos têm mais chance de ser alterados em breve** ajuda a equipe a priorizar revisões de código, reforçar testes nas partes mais instáveis e planejar o esforço da próxima release.

Este projeto resolve esse problema com aprendizado de máquina. A tarefa é de **classificação binária**:

> Dado um arquivo de código e o histórico de mudanças dele nos últimos 6 meses, prever se ele **será alterado nos próximos 3 meses** (aproximação para "próxima release").

### A ideia central

Os repositórios Git guardam todo o histórico de alterações. Dele extraímos métricas de cada arquivo (quantas vezes foi alterado, quantas linhas entraram e saíram, quantos autores mexeram, qual a complexidade do código etc.). Depois "olhamos para o futuro" no próprio histórico: se o arquivo foi alterado no período seguinte, o exemplo recebe rótulo 1; se não, rótulo 0. Com isso, o modelo aprende a relação entre o comportamento passado do arquivo e a chance de ele mudar de novo.

### O repositório analisado

Foi usado o **Django** (https://github.com/django/django), um projeto grande, ativo e com histórico longo, considerando apenas arquivos Python (`.py`). A extração cobriu de **02/01/2020 a 27/11/2026**.

- Commit de referência do clone: _(preencher com `git -C repos/django rev-parse HEAD`)_
- Data do clone: _(preencher)_

---

## 2. Visão geral da solução

O trabalho segue a estrutura de três módulos pedida na disciplina:

```
Repositório Git ──PyDriller──> data/raw/history.csv
                                      │  limpeza e tratamento
                                      v
                          data/processed/history_clean.csv
                                      │  janelas de tempo (features + rótulo)
                                      v
                          data/processed/dataset.csv
                                      │  experimentos com validação temporal
                                      v
              models/pms_model.joblib + model_card.json + experiments.csv
                                      │
                                      v
                       api/main.py (FastAPI)  <──  demo.py
```

| Módulo | O que faz | Onde está |
|---|---|---|
| **1. Pipeline de Dados** | Extrai o histórico Git, limpa, trata e monta o dataset | `src/data_pipeline/` |
| **2. Pipeline de Modelos** | Compara modelos candidatos, treina o campeão e gera o binário | `src/model_pipeline/` |
| **3. Serviço** | API REST que carrega o binário e responde previsões | `api/main.py` |

---

## 3. Estrutura de pastas

```
pms/
├── src/
│   ├── config.py                  # parâmetros do recorte e do modelo
│   ├── data_pipeline/
│   │   ├── extract.py             # extração com PyDriller
│   │   ├── clean.py               # limpeza e tratamento
│   │   ├── build_dataset.py       # janelas de tempo, features e rótulo
│   │   └── run.py                 # executa as três etapas
│   ├── eda.py                     # análise exploratória (gráficos e resumo)
│   └── model_pipeline/
│       ├── experiment.py          # candidatos e validação temporal
│       └── run.py                 # experimentos, campeão e binário
├── api/main.py                    # serviço FastAPI
├── demo.py                        # demonstração do serviço
├── tests/test_api.py              # testes automatizados da API
├── docs/racional_dados.md         # racional do recorte dos dados
├── data/ · models/ · reports/     # saídas geradas pelos pipelines
├── repos/                         # repositórios clonados (não versionado)
└── requirements.txt
```

---

## 4. Como executar

```bash
python -m venv .venv
.venv\Scripts\activate             # Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt

mkdir repos
git clone https://github.com/django/django repos/django   # histórico completo, sem --depth
```

Em `src/config.py`, deixe `CODE_EXT = (".py",)` para analisar só Python.

```bash
# 1) Pipeline de dados: extração -> limpeza -> dataset
python -m src.data_pipeline.run --repo repos/django --since 2020-01-01

# Análise exploratória (gráficos em reports/eda/)
python -m src.eda

# 2) Pipeline de modelos: experimentos -> campeão -> binário
python -m src.model_pipeline.run

# 3) Serviço
uvicorn api.main:app --port 8000
```

A extração é a etapa mais lenta (vários minutos, pois calcula a complexidade de cada arquivo em cada commit). Para refazer só a limpeza e o dataset reaproveitando a extração, use `--skip-extract`. O número de datas de corte pode ser mudado com `--max-splits`.

Depois de retreinar o modelo, **reinicie o `uvicorn`** (Ctrl + C e subir de novo), pois a API carrega o binário apenas na inicialização.

---

## 5. Módulo 1 — Pipeline de Dados

### 5.1 Extração

O `extract.py` percorre o histórico Git uma única vez com o **PyDriller** e grava uma linha para cada par (commit, arquivo de código modificado), com: hash do commit, data, autor, tipo de mudança (adição, modificação, remoção ou renomeação), caminhos antigo e novo, linhas adicionadas e removidas, complexidade ciclomática, linhas de código (NLOC) e o número de arquivos do commit. Commits de merge são ignorados para não contar a mesma mudança duas vezes.

### 5.2 Limpeza e tratamento

| Etapa | Registros |
|---|---|
| Brutos (5.082 commits com arquivos `.py`) | 17.717 |
| Após remover duplicatas | 17.717 |
| Após filtrar commits em massa (mais de 50 arquivos) | 13.873 |
| Após remover testes, documentação, exemplos, vendor, migrations e build | **6.191** |

Principais decisões:

- **Somente código de produção.** Pastas de teste, documentação, exemplos e arquivos gerados seguem dinâmicas próprias e foram excluídas.
- **Commits em massa** (reformatações e refatorações que tocam dezenas de arquivos) não indicam que um arquivo "tende a mudar". Suas modificações são descartadas; apenas as adições, remoções e renomeações são mantidas, para rastrear o ciclo de vida dos arquivos.
- **Renomeações.** Cada arquivo recebe um identificador estável que acompanha renomeações, para não fragmentar o histórico. Alterações feitas em branches de manutenção em caminhos antigos são atribuídas ao arquivo original.
- **Normalização de caminhos** para o separador `/`, o que evita que o filtro de pastas falhe no Windows.
- **Valores nulos** de complexidade e NLOC (57 casos, arquivos vazios ou não analisáveis) foram preenchidos com 0, e valores negativos são limitados a 0.

Resultado: **661 arquivos distintos** no histórico limpo, com período de 02/01/2020 a 27/11/2026.

### 5.3 Janelas de tempo e rótulo

Para cada **data de corte T**:

- **Features:** métricas do arquivo na janela `[T − 6 meses, T)`.
- **Rótulo:** `changed_next = 1` se o arquivo foi alterado em `[T, T + 3 meses)`, senão 0.
- Só entram arquivos que existem em T. Arquivos sem nenhuma alteração na janela de features permanecem no dataset com métricas zeradas, pois são justamente os exemplos "estáveis" que o modelo precisa distinguir.

São geradas **12 datas de corte**, a cada 3 meses, de **27/11/2023 a 27/08/2026**. Como o espaçamento (3 meses) é igual ao tamanho da janela de rótulo, o futuro de um corte nunca invade o corte seguinte, o que evita vazamento de informação na validação. O histórico anterior a 2023 não é desperdiçado: ele alimenta `age_days` e `days_since_last_change`.

### 5.4 Features

| Feature | Significado |
|---|---|
| `n_changes` | nº de commits que alteraram o arquivo na janela de 6 meses |
| `lines_added`, `lines_removed`, `churn` | linhas adicionadas, removidas e a soma das duas |
| `cc_accum` | complexidade ciclomática acumulada nas alterações da janela |
| `n_authors` | nº de autores distintos na janela |
| `n_changes_3m` | commits nos últimos 3 meses (atividade recente) |
| `cc_last` | complexidade na última alteração |
| `nloc_last` | linhas de código na última alteração (tamanho do arquivo) |
| `age_days` | idade do arquivo, em dias, desde a primeira aparição |
| `days_since_last_change` | dias desde a última alteração |

### 5.5 Dataset final

- **6.996 linhas**, 642 arquivos distintos, 12 cortes (545 arquivos no primeiro e 636 no último).
- **19,1%** dos exemplos têm rótulo 1 (arquivo alterado nos 3 meses seguintes); por corte, a taxa varia de 12,7% a 24,5%.

### 5.6 O que a análise exploratória mostrou

Arquivos que foram alterados no período seguinte (rótulo 1) são, em média, **maiores** (381 contra 112 linhas de código), **mais complexos**, **mais mexidos** e **tocados por mais autores** (1,36 contra 0,36), e estavam **menos tempo parados** (263 contra 735 dias desde a última alteração). A feature mais correlacionada com o rótulo é `nloc_last` (Spearman 0,399), seguida de `cc_last` (0,372) e `cc_accum` (0,359). A correlação com `days_since_last_change` é negativa (−0,350): quanto mais tempo parado, menos provável a mudança. Os gráficos ficam em `reports/eda/`.

---

## 6. Módulo 2 — Pipeline de Modelos

### 6.1 Validação temporal

Como o problema envolve tempo, não se usa divisão aleatória. A validação é de **janela expansiva**: o modelo é treinado nos cortes mais antigos e testado em um corte posterior. Isso reproduz o uso real, em que se prevê o futuro com base no passado. O corte mais recente (27/08/2026) é separado como **holdout** e não participa da escolha do modelo.

### 6.2 Candidatos

Foram comparados seis modelos: um baseline que sempre prevê a taxa média (`baseline_prior`), a regressão logística (com transformação `log1p` e padronização, por causa das caudas pesadas das métricas de software), duas Random Forests com profundidades diferentes e dois Gradient Boosting com taxas de aprendizado diferentes. Os modelos usam pesos de classe balanceados, pois só 19% dos exemplos são positivos.

### 6.3 Métricas

- **AUC (ROC):** probabilidade de o modelo atribuir risco maior a um arquivo que muda do que a um que não muda. 0,5 equivale a sortear.
- **Precisão média (AP):** resume o equilíbrio entre precisão e recall em todos os limiares; é mais informativa que a acurácia em classes desbalanceadas. Seu valor de referência (baseline) é a taxa de positivos.
- **Precisão, recall e F1** com limiar 0,5: dos arquivos marcados "vai mudar", quantos realmente mudaram; dos que mudaram, quantos o modelo encontrou; e a média harmônica das duas.

### 6.4 Resultados da validação (média dos folds temporais)

| Modelo | AUC | Precisão média | F1 |
|---|---|---|---|
| baseline_prior | 0,500 | 0,196 | 0,000 |
| **logreg (campeão)** | **0,808** | **0,531** | **0,511** |
| random_forest_d8 | 0,805 | 0,514 | 0,506 |
| random_forest_d16 | 0,798 | 0,493 | 0,509 |
| hist_gb_lr0.05 | 0,786 | 0,481 | 0,494 |
| hist_gb_lr0.10 | 0,794 | 0,499 | 0,495 |

A regressão logística teve o maior AUC médio e foi escolhida como campeã. A diferença para a Random Forest rasa é pequena, então a escolha também se apoia na simplicidade e na interpretabilidade do modelo linear, o que sugere que boa parte do sinal é aproximadamente linear.

### 6.5 Avaliação final no holdout (27/08/2026)

| Modelo | AUC | Precisão média | F1 | Precisão | Recall |
|---|---|---|---|---|---|
| baseline_prior | 0,500 | 0,189 | 0,000 | 0,000 | 0,000 |
| **logreg** | **0,805** | **0,527** | **0,496** | **0,372** | **0,742** |

Em linguagem simples: o modelo encontra cerca de **74% dos arquivos que de fato mudam**, e entre os que ele marca como "vai mudar", **37%** realmente mudam, cerca de o dobro da taxa-base (18,9%). A precisão média é 2,8 vezes a do baseline. O desempenho é bom para priorizar revisões, mas não substitui o julgamento da equipe: parte das mudanças depende de demandas externas ao código.

### 6.6 Importância das features

Medida por permutação no holdout (queda no AUC quando a feature é embaralhada):

| Feature | Queda no AUC |
|---|---|
| `nloc_last` | +0,1218 |
| `days_since_last_change` | +0,0390 |
| `n_authors` | +0,0372 |
| `churn` | +0,0320 |
| `n_changes` | +0,0075 |
| `cc_last` | +0,0036 |
| `lines_removed`, `n_changes_3m`, `age_days`, `cc_accum`, `lines_added` | próximas de zero ou negativas |

O tamanho do arquivo é, de longe, o fator mais importante, seguido do tempo desde a última alteração, do número de autores e do volume de linhas alteradas. Importâncias negativas, como a de `cc_accum`, não indicam que a feature é ruim: ela é muito correlacionada com `nloc_last`, `cc_last` e `n_changes`, e embaralhá-la não piora o modelo porque a informação continua disponível nas demais (colinearidade).

### 6.7 Artefatos gerados

- `models/pms_model.joblib`: o binário do modelo campeão, treinado com todos os cortes.
- `models/model_card.json`: ficha do modelo (features, limiar, métricas, importâncias, data de treino).
- `models/experiments.csv`: tabela completa da comparação dos candidatos.

---

## 7. Módulo 3 — Serviço (API)

Uma API REST em **FastAPI** que carrega o binário na inicialização e expõe o modelo por HTTP.

| Método | Rota | Descrição |
|---|---|---|
| GET | `/health` | status do serviço e se o modelo foi carregado |
| GET | `/model` | modelo campeão, features, limiar e métricas no holdout |
| POST | `/predict` | recebe métricas de 1 a 1000 arquivos e devolve probabilidade e decisão |

Exemplo de requisição ao `POST /predict`:

```json
{"files": [{"file": "django/db/models/query.py", "n_changes": 8, "lines_added": 300,
            "lines_removed": 100, "cc_accum": 400, "n_authors": 5, "n_changes_3m": 4,
            "cc_last": 200, "nloc_last": 1200, "age_days": 1500, "days_since_last_change": 10}]}
```

Exemplo de resposta:

```json
{"model": "logreg", "threshold": 0.5,
 "predictions": [{"file": "django/db/models/query.py", "probability_change": 0.9738, "will_change": true}]}
```

O campo `churn` é calculado pela própria API (linhas adicionadas + removidas). Valores negativos ou campos ausentes são recusados com erro **422** pela validação do Pydantic. Se o modelo não existir, as previsões respondem **503**.

### Testando pelo navegador

Com o servidor rodando, abra **http://127.0.0.1:8000/docs**, a documentação interativa gerada automaticamente:

1. Clique em uma rota (`GET /health`, `GET /model` ou `POST /predict`).
2. Clique em **Try it out** e depois em **Execute**.
3. A resposta aparece logo abaixo, com o código HTTP (200 = sucesso).

A raiz `http://127.0.0.1:8000/` não tem página e retorna 404; use sempre `/docs`.

### Demonstração e testes

```bash
python demo.py          # com o uvicorn rodando, em outro terminal
pytest -q tests         # testes automatizados da API
```

O `demo.py` consulta `/health` e `/model`, envia 10 arquivos reais do corte mais recente ao `/predict`, mostra a tabela de previsões ordenada por probabilidade ao lado do resultado real e confirma que uma entrada inválida retorna 422.

---

## 8. Limitações e ameaças à validade

- **Dependência do repositório.** Os resultados são do Django; outros projetos podem se comportar de forma diferente e exigir nova avaliação.
- **Rótulo simples.** "Houve alteração" não distingue correção de bug, nova funcionalidade ou ajuste trivial.
- **Recorte de histórico.** A extração começa em 2020, então arquivos que não foram alterados desde então não aparecem. O histórico longo reduz esse viés, mas não o elimina.
- **Rastreio de renomeações aproximado** em históricos com várias branches.
- **Desempenho moderado.** Mudanças em software dependem de demandas externas ao código (correções, novas funcionalidades), que o modelo não observa. Por isso o modelo é indicado para **ordenar arquivos por risco**, e não para prever cada caso com certeza.
- **Trabalhos futuros:** incluir métricas como propriedade do código e correlação com correções de bugs, testar outros repositórios e linguagens, e comparar com validação por release real em vez de janelas fixas.

---

## 9. Mais detalhes

O racional completo das decisões de recorte dos dados está em `docs/racional_dados.md`.