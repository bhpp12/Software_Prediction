"""Análise exploratória: resumo em texto + gráficos em reports/eda/."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import DATASET, FEATURES, REPORTS_DIR, TARGET


def main():
    df = pd.read_csv(DATASET)
    out = REPORTS_DIR / "eda"
    out.mkdir(parents=True, exist_ok=True)

    por_corte = df.groupby("split_date").agg(arquivos=("file_id", "size"), pct_alterados=(TARGET, "mean"))
    resumo = [
        f"Linhas: {len(df)} | arquivos distintos: {df.file_id.nunique()} | cortes: {df.split_date.nunique()}",
        f"% alterados (rótulo=1): {df[TARGET].mean():.1%}",
        "\nPor data de corte:\n" + por_corte.round(3).to_string(),
        "\nEstatísticas das features:\n" + df[FEATURES].describe().T.round(2).to_string(),
        "\nMédia por classe:\n" + df.groupby(TARGET)[FEATURES].mean().T.round(2).to_string(),
        "\nCorrelação de Spearman com o rótulo:\n"
        + df[FEATURES + [TARGET]].corr(method="spearman")[TARGET].drop(TARGET).sort_values().round(3).to_string(),
    ]
    (out / "resumo.txt").write_text("\n".join(resumo), encoding="utf-8")
    print("\n".join(resumo))

    por_corte["pct_alterados"].plot(kind="bar", title="% de arquivos alterados por data de corte")
    plt.tight_layout(); plt.savefig(out / "balanceamento_por_corte.png"); plt.close()

    fig, axes = plt.subplots(3, 4, figsize=(16, 9))
    for ax, f in zip(axes.ravel(), FEATURES):
        data = [np.log1p(df.loc[df[TARGET] == k, f]) for k in (0, 1)]
        ax.boxplot(data, showfliers=False)
        ax.set_xticklabels(["não alterado", "alterado"])
        ax.set_title(f"log1p({f})")
    for ax in axes.ravel()[len(FEATURES):]:
        ax.axis("off")
    plt.tight_layout(); plt.savefig(out / "features_por_classe.png"); plt.close()
    print(f"\nGráficos salvos em {out}")


if __name__ == "__main__":
    main()
