# Racional do recorte dos dados (PMS)

Documento de apoio: os números reais de cada filtro ficam em `reports/cleaning_report.json`
e `reports/eda/resumo.txt` depois de rodar o pipeline.

## 1. Unidade de análise
Um exemplo = **(arquivo de código, data de corte T)**. Várias datas de corte (até 12, a cada 3 meses)
geram vários "snapshots" do projeto, o que aumenta o dataset e permite validação temporal.

## 2. Janelas de tempo
- **Features:** `[T − 6 meses, T)`. **Rótulo:** `[T, T + 3 meses)`, com `changed_next = 1` se houve alteração.
- 3 meses aproximam o intervalo entre releases de projetos ativos. Os parâmetros ficam em `src/config.py`.
- Cortes consecutivos distam 3 meses, então a janela de rótulo de um corte não invade o seguinte
  (sem vazamento de informação futura na validação temporal).
- Só entram cortes com janelas completas (histórico suficiente antes e depois).
- Foram usados os **12 cortes mais recentes** (27/11/2023 a 27/08/2026), para refletir o estado atual do
  projeto. O histórico anterior (2020 a 2023) não é descartado: ele alimenta as features de idade do arquivo
  e de tempo desde a última alteração, e permite saber quais arquivos já existiam em cada corte.

## 3. Quais arquivos entram
- **Código-fonte** por extensão (`CODE_EXT`): apenas `.py`. O Django inclui muitos arquivos `.js`
  vendorizados no admin, que não são código do projeto.
- **Excluídos:** testes, docs, exemplos, vendor/third_party, node_modules, migrations, build/dist, arquivos
  minificados e `conftest.py`. Motivo: o objetivo é prever mudança no código de produção; esses diretórios
  seguem dinâmicas próprias (arquivos gerados, dependências copiadas).
- **Existência no corte:** só arquivos que existem em T (último evento antes de T não é DELETE).
  Arquivos sem nenhuma alteração na janela de features **permanecem** com métricas 0, pois são
  justamente os exemplos "estáveis" que o modelo precisa distinguir.

## 4. Limpeza e tratamento
| Problema | Tratamento | Justificativa |
|---|---|---|
| Merges | `only_no_merge=True` | evita contar a mesma mudança duas vezes |
| Duplicatas (commit, arquivo) | removidas | integridade |
| Commits em massa (> 50 arquivos) | MODIFY descartados; ADD/DELETE/RENAME mantidos só para o ciclo de vida | reformatação/refactor global não indica "propensão a mudar"; mas renomeações são necessárias para não perder o histórico |
| Renomeações | id de arquivo estável, seguindo RENAME | sem isso o histórico do arquivo se fragmenta |
| Commits de branches de manutenção em caminhos antigos | atribuídos ao arquivo original | evita "arquivos fantasmas" que nunca seriam removidos |
| Separador de caminhos do Windows (`\`) | normalizado para `/` | sem isso o filtro de pastas (testes, docs etc.) não funciona no Windows |
| Complexidade/NLOC nulos (arquivo vazio ou não analisável) | preenchidos com 0 | ausência de código = complexidade 0 |
| Valores negativos | `clip(lower=0)` | defesa contra erros de extração |
| Caudas pesadas (churn, cc) | `log1p` + padronização no modelo linear; árvores não precisam | métricas de software são muito assimétricas |

## 5. Features
`n_changes`, `lines_added`, `lines_removed`, `churn`, `cc_accum` (complexidade acumulada na janela),
`n_authors`, `n_changes_3m` (atividade recente), `cc_last`, `nloc_last`, `age_days`, `days_since_last_change`.
Todas são calculadas só com dados anteriores a T.

## 6. Ameaças à validade
- Resultados dependem do repositório escolhido; generalizar exige testar em outros projetos.
- Rótulo = "houve commit", sem distinguir correção de bug de nova funcionalidade.
- Rastreio de renomeações é aproximado em histórico com várias branches.
- Com `--since 2020-01-01`, arquivos sem nenhum evento desde essa data não são vistos. O histórico de
  seis anos reduz bastante esse viés, mas não o elimina.
- O desempenho é moderado porque mudanças em software dependem de demandas externas ao código,
  que o modelo não observa.

## 7. Números do nosso recorte
- Repositório: Django (https://github.com/django/django), apenas arquivos `.py`
- Período extraído: 2020-01-01 a 2026-11-27 | commits com arquivos `.py`: 5.082 | registros commit×arquivo: 17.717
- Após filtro de commits em massa (>50 arquivos): 13.873 | após remover testes/docs/vendor/build: 6.191
- Arquivos distintos no histórico limpo: 661 | linhas do dataset: 6.996 (642 arquivos distintos) | cortes: 12 (2023-11-27 a 2026-08-27)
- % de rótulo 1: 19,1% (de 12,7% a 24,5% conforme o corte)

## 8. Resultados (extração de 2020-01-01 a 2026-11-27)
Foram comparados 6 candidatos com validação temporal de janela expansiva. O modelo campeão foi a
regressão logística (AUC médio de 0,808 na validação), seguido de perto pelo Random Forest raso
(0,805), diferença dentro da variação entre folds. No corte mais recente (27/08/2026), nunca visto na
seleção, o modelo obteve AUC de 0,805, precisão média de 0,527, precisão de 0,372 e recall de 0,742, contra
AUC de 0,500 e precisão média de 0,189 do baseline. Em outras palavras, o modelo encontra cerca de 74% dos
arquivos que de fato mudam e, entre os que marca como "vai mudar", 37% realmente mudam, cerca do dobro
da taxa-base. A variável mais importante foi o tamanho do arquivo (`nloc_last`), seguida do tempo desde a
última alteração, do número de autores e do churn: arquivos maiores e mais mexidos tendem a ser alterados
novamente. O desempenho é moderado, o que é esperado para um problema com muito ruído, já que mudanças
dependem de demandas externas ao código. Por isso o modelo é mais adequado para ordenar arquivos por risco
(por exemplo, para priorizar revisões) do que para prever cada caso com certeza.