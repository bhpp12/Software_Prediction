"""Pipeline de modelos: experimentos -> campeão -> avaliação final -> binário (.joblib)."""
import json
from datetime import datetime

import joblib
import pandas as pd
from sklearn.inspection import permutation_importance

from src.config import (DATASET, EXPERIMENTS_FILE, FEATURE_MONTHS, FEATURES, LABEL_MONTHS,
                        MODEL_CARD, MODEL_FILE, MODELS_DIR, SEED, TARGET, THRESHOLD)
from src.model_pipeline.experiment import candidates, run_experiments, score


def main():
    df = pd.read_csv(DATASET)
    print(f"Dataset: {len(df)} linhas | {df.split_date.nunique()} cortes | % alterados {df[TARGET].mean():.1%}")

    print("\n[1/3] Experimentos (validação temporal, janela expansiva):")
    res, holdout, cv_dates = run_experiments(df)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    res.to_csv(EXPERIMENTS_FILE, index=False)
    champion = res.iloc[0]["model"]
    print(f"\nCampeão (maior AUC médio na validação): {champion}")

    print(f"\n[2/3] Avaliação final no corte mais recente ({holdout}), nunca visto na seleção:")
    train, test = df[df.split_date < holdout], df[df.split_date == holdout]
    final = {}
    for name in ["baseline_prior", champion]:
        m = candidates()[name]
        m.fit(train[FEATURES], train[TARGET])
        final[name] = score(test[TARGET], m.predict_proba(test[FEATURES])[:, 1])
        print(f"  {name:20s}", {k: round(v, 3) for k, v in final[name].items()})

    champ = candidates()[champion].fit(train[FEATURES], train[TARGET])
    importance = {}
    if test[TARGET].nunique() > 1:
        pi = permutation_importance(champ, test[FEATURES], test[TARGET], scoring="roc_auc",
                                    n_repeats=10, random_state=SEED)
        importance = dict(sorted(zip(FEATURES, map(float, pi.importances_mean)), key=lambda x: -x[1]))
        print("\nImportância por permutação (queda de AUC):")
        for k, v in importance.items():
            print(f"  {k:24s}{v:+.4f}")

    print("\n[3/3] Treino final do campeão com todos os cortes e geração do binário:")
    model = candidates()[champion].fit(df[FEATURES], df[TARGET])
    joblib.dump(model, MODEL_FILE)
    card = {
        "champion": champion, "trained_at": datetime.now().isoformat(timespec="seconds"),
        "features": FEATURES, "threshold": THRESHOLD,
        "feature_months": FEATURE_MONTHS, "label_months": LABEL_MONTHS,
        "n_samples": int(len(df)), "positive_rate": float(df[TARGET].mean()),
        "cv_results": res.round(4).to_dict(orient="records"),
        "holdout_date": holdout, "holdout_metrics": final, "permutation_importance": importance,
    }
    MODEL_CARD.write_text(json.dumps(card, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  Modelo: {MODEL_FILE}\n  Ficha : {MODEL_CARD}\n  Tabela: {EXPERIMENTS_FILE}")


if __name__ == "__main__":
    main()
