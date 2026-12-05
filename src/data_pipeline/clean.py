"""ETAPA 2 — Limpeza e tratamento do histórico bruto."""
import json

import pandas as pd

# Importa caminhos de entrada/saída e parâmetros de filtragem definidos na configuração
from src.config import (CLEAN_HISTORY, CLEANING_REPORT, EXCLUDE_PATTERN,
                        MAX_COMMIT_FILES, RAW_HISTORY)


def assign_file_ids(df):
    """Dá um id estável a cada arquivo, seguindo renomeações (df em ordem topológica do Git).

    Retorna (ids, caminho_atual). Modificações em caminhos já renomeados/removidos (comuns em
    commits de branches de manutenção) são atribuídas ao arquivo original, sem criar "fantasmas".
    """
    # canon: mapeia caminho ativo -> file_id
    # retired: mapeia caminhos antigos (renomeados/deletados) -> file_id original
    # cur: mapeia file_id -> caminho mais recente conhecido do arquivo
    # ids, paths: listas acumuladoras para cada linha do DataFrame
    # nxt: contador sequencial para geração de novos file_ids
    canon, retired, cur, ids, paths, nxt = {}, {}, {}, [], [], 0
    
    # Percorre linha a linha as operações de mudança no histórico ordenado
    for ct, old, new in zip(df.change_type, df.old_path, df.new_path):
        if ct == "ADD":
            # Criação de arquivo: gera um novo ID e registra o caminho como ativo
            fid, nxt = nxt, nxt + 1
            canon[new] = fid
            cur[fid] = new
        elif ct == "DELETE":
            # Remoção de arquivo: tira o caminho de 'canon' e busca seu ID (ou em 'retired' se já tinha saído)
            fid = canon.pop(old, None)
            if fid is None:
                fid = retired.get(old)
            if fid is None:
                # Caso o DELETE apareça sem um ADD prévio registrado, cria um ID e guarda o caminho
                fid, nxt = nxt, nxt + 1
                cur[fid] = old
            # Marca o caminho removido como aposentado apontando para o mesmo ID
            retired[old] = fid
        elif ct == "RENAME":
            # Renomeação: transfere o mesmo ID do caminho antigo ('old') para o novo ('new')
            fid = canon.pop(old, None)
            if fid is None:
                fid = retired.get(old)
            if fid is None:
                # Fallback caso a origem da renomeação não tenha sido vista antes
                fid, nxt = nxt, nxt + 1
            retired[old] = fid
            canon[new] = fid
            cur[fid] = new
        else:  # MODIFY e demais
            # Modificação comum: tenta achar o ID ativo; se não existir, procura nos aposentados
            fid = canon.get(new)
            if fid is None:
                fid = retired.get(new)
            if fid is None:
                # Se for a primeira vez que o arquivo aparece (ex: início parcial do log), cria novo ID
                fid, nxt = nxt, nxt + 1
                canon[new] = fid
                cur[fid] = new
                
        # Registra o ID unificado e o caminho mais atual correspondente para esta linha
        ids.append(fid)
        paths.append(cur[fid])
    return ids, paths


def clean_history(raw=RAW_HISTORY, out=CLEAN_HISTORY, report_path=CLEANING_REPORT):
    """Executa o pipeline de higienização, filtragem, rastreio de identidade e exportação do histórico."""
    # Lê o CSV bruto extraído do repositório Git
    df = pd.read_csv(raw)
    
    # Padroniza separadores de diretório estilo Windows ('\') para padrão POSIX ('/')
    for col in ["old_path", "new_path"]:
        df[col] = df[col].str.replace("\\", "/", regex=False)
        
    # Inicializa o dicionário de métricas de auditoria (relatório de limpeza)
    report = {"registros_brutos": int(len(df)), "commits_brutos": int(df.commit.nunique())}

    # Converte datas para UTC e remove o fuso horário (datetime naive) para facilitar comparações
    df["date"] = pd.to_datetime(df["date"], utc=True).dt.tz_localize(None)
    
    # Define o caminho principal da linha (usa 'new_path', ou 'old_path' quando for DELETE)
    df["path"] = df["new_path"].fillna(df["old_path"])

    # Remove entradas duplicadas dentro de um mesmo commit
    df = df.drop_duplicates(["commit", "old_path", "new_path"])
    report["apos_remover_duplicatas"] = int(len(df))

    # Commits em massa (refactor/reformatação/migração de layout) não medem "esforço de mudança":
    # suas MODIFICAÇÕES são descartadas. ADD/DELETE/RENAME são mantidos (flag bulk) apenas para
    # rastrear o ciclo de vida dos arquivos; não contam como alteração em features nem rótulo.
    df["bulk"] = df["commit_size"] > MAX_COMMIT_FILES
    df = df[~df["bulk"] | df["change_type"].isin(["ADD", "DELETE", "RENAME"])]
    report[f"apos_filtrar_commits_em_massa_>{MAX_COMMIT_FILES}_arquivos"] = int(len(df))
    report["eventos_estruturais_em_commits_em_massa"] = int(df["bulk"].sum())

    # Descarta arquivos irrelevantes para análise de código-fonte (testes, docs, vendor, build) via regex
    df = df[~df["path"].str.contains(EXCLUDE_PATTERN, regex=True)]
    report["apos_remover_testes_docs_vendor_build"] = int(len(df))

    # Trata valores ausentes e garante que métricas de tamanho/complexidade não sejam negativas
    for col in ["added", "deleted", "complexity", "nloc"]:
        report[f"nulos_{col}"] = int(df[col].isna().sum())
        df[col] = df[col].fillna(0).clip(lower=0)      # complexidade ausente (ex.: arquivo vazio) vira 0

    # Ids de arquivo (rastreio de renomeações) precisam seguir a ORDEM TOPOLÓGICA do Git, não a data:
    # commits de branches de manutenção podem ter data posterior a um rename que os antecede no grafo.
    if df["date"].iloc[0] > df["date"].iloc[-1]:      # PyDriller devolveu do mais novo ao mais antigo
        df = df.iloc[::-1]
        
    # Reindexa após possível inversão e atribui IDs persistentes entre renomeações
    df = df.reset_index(drop=True)
    df["file_id"], df["path"] = assign_file_ids(df)
    
    # Reordena cronologicamente (com sort estável para preservar a ordem relativa em datas iguais)
    df = df.sort_values("date", kind="stable").reset_index(drop=True)   # a partir daqui, ordem temporal

    # Registra estatísticas finais do dataset limpo no relatório
    report["registros_limpos"] = int(len(df))
    report["arquivos_distintos"] = int(df.file_id.nunique())
    report["periodo"] = [str(df.date.min().date()), str(df.date.max().date())]

    # Garante que os diretórios de saída existam e salva o CSV limpo e o JSON do relatório
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    
    # Imprime o resumo da limpeza no console e retorna o DataFrame tratado
    print("[clean]", json.dumps(report, ensure_ascii=False))
    return df