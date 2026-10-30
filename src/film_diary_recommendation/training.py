"""MAE veya Recall ile seçilen bağımsız deneyler; teste erişmez."""
import numpy as np
import pandas as pd

from .evaluation import rating_metrics, ranking_metrics
from .model import copy_model, encode, initialize_model, predict, scores_for_user, train_one_epoch


def fit_experiment(train, validation, mappings, *, dimension=8, max_epochs=50,
                   check_every=5, learning_rate=0.01, regularization=0.05,
                   seed=42, selection="recall", ranking_context=None,
                   patience=None, patience_start_epoch=1, verbose=True):
    if max_epochs < 1 or check_every < 1:
        raise ValueError("Dönem sayısı ve kontrol aralığı pozitif olmalı.")
    if selection not in {"mae", "recall"}:
        raise ValueError("Seçim ölçütü mae veya recall olmalı.")
    if selection == "recall" and ranking_context is None:
        raise ValueError("Recall seçimi doğrulama sıralama bağlamını gerektirir.")
    if patience is not None and (patience < 1 or check_every != 1):
        raise ValueError("Sabır pozitif olmalı ve her dönem kontrol edilmeli.")
    train_arrays, val_arrays = encode(train, mappings), encode(validation, mappings)
    model, rng = initialize_model(train_arrays, mappings, dimension, seed)
    best_model, best_epoch, best_mae, best_recall = None, None, np.inf, -np.inf
    history, waiting, stopped = [], 0, False
    for epoch in range(1, max_epochs + 1):
        train_one_epoch(model, train_arrays, rng, learning_rate, regularization)
        if verbose:
            print(f"Boyut {dimension} | Dönem {epoch} tamamlandı.", flush=True)
        if epoch % check_every and epoch != max_epochs:
            continue
        train_metrics = rating_metrics(train_arrays[2], predict(model, *train_arrays[:2]))
        val_metrics = rating_metrics(val_arrays[2], predict(model, *val_arrays[:2]))
        ranking = {}
        if ranking_context is not None:
            ranking, _ = ranking_metrics(ranking_context, lambda u: scores_for_user(model, u))
        record = {"epoch": epoch, "egitim_mae": train_metrics["mae"],
                  "egitim_rmse": train_metrics["rmse"],
                  "dogrulama_mae": val_metrics["mae"],
                  "dogrulama_rmse": val_metrics["rmse"], **ranking}
        history.append(record)
        recall = ranking.get("recall_10", -np.inf)
        improved = (val_metrics["mae"] < best_mae) if selection == "mae" else (
            recall > best_recall or (recall == best_recall and val_metrics["mae"] < best_mae)
        )
        if improved:
            best_model, best_epoch = copy_model(model), epoch
            best_mae, best_recall, waiting = val_metrics["mae"], recall, 0
        elif epoch >= patience_start_epoch:
            waiting += 1
        if verbose:
            print(f"Kontrol | MAE {val_metrics['mae']:.6f} | "
                  f"En iyi dönem {best_epoch}" +
                  (f" | Recall@10 {recall:.6f}" if ranking else ""), flush=True)
        if patience is not None and epoch >= patience_start_epoch and waiting >= patience:
            stopped = True
            break
    return {"en_iyi_model": best_model, "en_iyi_epoch": best_epoch,
            "vektor_boyutu": dimension, "gecmis": pd.DataFrame(history),
            "erken_durduruldu": stopped, "son_epoch": epoch,
            "ayarlar": {"maksimum_epoch": max_epochs, "kontrol_araligi": check_every,
                        "ogrenme_orani": learning_rate, "duzenlilestirme": regularization,
                        "seed": seed, "baslangic_std": 0.05, "secim_olcutu": selection,
                        "sabir": patience, "sabir_baslangic_epoch": patience_start_epoch}}
