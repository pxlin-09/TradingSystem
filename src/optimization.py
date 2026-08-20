import numpy as np
import optuna
from sklearn.model_selection import TimeSeriesSplit

from src.data import scale_and_sequence
from src.models import build_transformer_lstm
from src.training import fit_classifier


def suggest_transformer_params(trial):
    d_model = trial.suggest_categorical("d_model", [32, 64, 128])
    nhead = trial.suggest_categorical("nhead", [2, 4, 8])
    if d_model % nhead != 0:
        raise optuna.TrialPruned()

    return {
        "d_model": d_model,
        "nhead": nhead,
        "lstm_hidden": trial.suggest_categorical("lstm_hidden", [32, 64, 128]),
        "dropout": trial.suggest_float("dropout", 0.01, 0.4),
        "lr": trial.suggest_float("lr", 1e-7, 1e-3, log=True),
        "transformer_layers": 1,
    }


def make_optuna_objective(X_dev, y_dev, sequence_length, n_splits=3, gap=15):
    def objective(trial):
        params = suggest_transformer_params(trial)
        tscv = TimeSeriesSplit(n_splits=n_splits, gap=gap)
        fold_aucs = []

        for fold, (train_idx, val_idx) in enumerate(tscv.split(X_dev)):
            X_train_fold = X_dev.iloc[train_idx]
            y_train_fold = y_dev.iloc[train_idx]
            X_val_fold = X_dev.iloc[val_idx]
            y_val_fold = y_dev.iloc[val_idx]

            _, X_train_seq, y_train_seq, X_val_seq, y_val_seq = scale_and_sequence(
                X_train_fold,
                y_train_fold,
                X_val_fold,
                y_val_fold,
                sequence_length,
            )

            model = build_transformer_lstm(
                num_features=X_train_seq.shape[2],
                sequence_length=X_train_seq.shape[1],
                params=params,
            )
            _, checkpoint = fit_classifier(
                model,
                X_train_seq,
                y_train_seq,
                X_val_seq,
                y_val_seq,
                max_epochs=30,
                logger=False,
                enable_progress_bar=False,
            )

            fold_auc = checkpoint.best_model_score.item()
            fold_aucs.append(fold_auc)
            trial.report(np.mean(fold_aucs), step=fold)
            if trial.should_prune():
                raise optuna.TrialPruned()

        trial.set_user_attr("fold_aucs", fold_aucs)
        return np.mean(fold_aucs)

    return objective


def run_optuna_study(X_dev, y_dev, sequence_length, n_trials=25, n_splits=3, gap=15):
    study = optuna.create_study(direction="maximize")
    study.optimize(
        make_optuna_objective(
            X_dev, y_dev, sequence_length, n_splits=n_splits, gap=gap
        ),
        n_trials=n_trials,
    )
    print("Best CV AUC:", study.best_value)
    print("Best parameters:")
    print(study.best_params)
    print("Fold AUCs:", study.best_trial.user_attrs["fold_aucs"])
    return study
