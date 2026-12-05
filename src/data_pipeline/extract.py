"""ETAPA 1 — Extração: percorre o histórico Git com PyDriller (uma única vez)."""
from datetime import datetime

import pandas as pd
from pydriller import Repository

# Importa as extensões de código válidas e o caminho de saída do CSV bruto
from src.config import CODE_EXT, RAW_HISTORY


def is_code(path):
    """Verifica se o caminho do arquivo é válido e possui uma extensão de código-fonte configurada."""
    return path is not None and path.lower().endswith(CODE_EXT)


def extract_history(repo, since=None, to=None, out=RAW_HISTORY):
    """Gera uma linha por (commit, arquivo de código modificado)."""
    # Lista acumuladora que armazenará os dicionários de cada modificação encontrada
    rows = []
    
    # Configura o iterador do PyDriller ignorando commits de merge e percorrendo em ordem reversa (mais novo -> mais antigo)
    repo_iter = Repository(repo, since=since, to=to, only_no_merge=True, order="reverse")
    
    # Percorre cada commit do repositório mantendo um contador a partir de 1
    for i, c in enumerate(repo_iter.traverse_commits(), 1):
        # Obtém a lista de todos os arquivos modificados neste commit
        mods = c.modified_files
        
        # Itera sobre cada arquivo modificado no commit atual
        for f in mods:
            # Ignora o arquivo se não for de código-fonte (usa new_path, ou old_path no caso de deleção)
            if not is_code(f.new_path or f.old_path):
                continue
                
            # Coleta os metadados do commit e as métricas estruturais do arquivo calculadas pelo PyDriller/Lizard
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
            
        # Exibe uma mensagem de progresso no console a cada 200 commits analisados
        if i % 200 == 0:
            print(f"  ... {i} commits processados")
            
    # Converte a lista de registros em um DataFrame do pandas
    df = pd.DataFrame(rows)
    
    # Garante que o diretório de destino exista antes de salvar o arquivo
    out.parent.mkdir(parents=True, exist_ok=True)
    
    # Exporta os dados extraídos para CSV sem a coluna de índice numérico
    df.to_csv(out, index=False)
    
    # Informa o total de registros extraídos e retorna o DataFrame resultante
    print(f"[extract] {len(df)} registros (commit x arquivo) salvos em {out}")
    return df


def parse_date(s):
    """Converte uma string no formato 'AAAA-MM-DD' em objeto datetime, ou retorna None se vazia."""
    return datetime.strptime(s, "%Y-%m-%d") if s else None