import lightning as L
import torch
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import pandas as pd
from src.data import scale_and_sequence
from src.models import MLP, TransformerLSTM, build_transformer_lstm


def to_tensors(X, y):
    return (
        torch.tensor(X, dtype=torch.float32),
        torch.tensor(y, dtype=torch.float32),
    )


def make_loaders(X_train, y_train, X_val, y_val, batch_size=256):
    train_loader = DataLoader(
        TensorDataset(*to_tensors(X_train, y_train)),
        batch_size=batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        TensorDataset(*to_tensors(X_val, y_val)),
        batch_size=batch_size,
        shuffle=False,
    )
    return train_loader, val_loader


def fit_classifier(
    model,
    X_train,
    y_train,
    X_val,
    y_val,
    batch_size=256,
    max_epochs=30,
    patience=5,
    checkpoint_filename=None,
    logger=True,
    enable_progress_bar=True,
):
    train_loader, val_loader = make_loaders(
        X_train, y_train, X_val, y_val, batch_size=batch_size
    )
    early_stop = EarlyStopping(monitor="val_auc", mode="max", patience=patience)
    checkpoint_kwargs = {"monitor": "val_auc", "mode": "max", "save_top_k": 1}
    if checkpoint_filename:
        checkpoint_kwargs["filename"] = checkpoint_filename
    checkpoint = ModelCheckpoint(**checkpoint_kwargs)

    trainer = L.Trainer(
        max_epochs=max_epochs,
        callbacks=[early_stop, checkpoint],
        logger=logger,
        enable_progress_bar=enable_progress_bar,
    )
    trainer.fit(model, train_dataloaders=train_loader, val_dataloaders=val_loader)
    print("Best model:", checkpoint.best_model_path)
    print("Best validation AUC:", checkpoint.best_model_score)
    return trainer, checkpoint


def load_best_model(model_cls, checkpoint, **model_kwargs):
    return model_cls.load_from_checkpoint(checkpoint.best_model_path, **model_kwargs)


def predict_proba(model, X):
    device = next(model.parameters()).device
    X_tensor = torch.as_tensor(X, dtype=torch.float32, device=device)
    model.eval()
    with torch.no_grad():
        logits = model(X_tensor)
        probs = torch.sigmoid(logits)
    return probs.cpu().numpy()


def evaluate_auc(model, X, y):
    probs = predict_proba(model, X)
    y_np = y.cpu().numpy() if torch.is_tensor(y) else y
    auc = roc_auc_score(y_np, probs)
    print("Test AUC:", auc)
    return auc


def train_mlp(X_train_flat, y_train, X_val_flat, y_val, lr=0.001, max_epochs=20):
    model = MLP(input_size=X_train_flat.shape[1], lr=lr)
    _, checkpoint = fit_classifier(
        model,
        X_train_flat,
        y_train,
        X_val_flat,
        y_val,
        max_epochs=max_epochs,
        checkpoint_filename="best-mlp-{epoch:02d}-{val_auc:.4f}",
    )
    best_model = load_best_model(MLP, checkpoint)
    return best_model, checkpoint


def train_transformer_lstm(
    X_train_seq,
    y_train,
    X_val_seq,
    y_val,
    params=None,
    max_epochs=30,
    checkpoint_filename="best-transformer-lstm-{epoch:02d}-{val_auc:.4f}",
    logger=True,
    enable_progress_bar=True,
):
    model = build_transformer_lstm(
        num_features=X_train_seq.shape[2],
        sequence_length=X_train_seq.shape[1],
        params=params,
    )
    _, checkpoint = fit_classifier(
        model,
        X_train_seq,
        y_train,
        X_val_seq,
        y_val,
        max_epochs=max_epochs,
        checkpoint_filename=checkpoint_filename,
        logger=logger,
        enable_progress_bar=enable_progress_bar,
    )
    best_model = load_best_model(TransformerLSTM, checkpoint)
    return best_model, checkpoint


def train_final_transformer(
    X_dev,
    y_dev,
    X_test,
    y_test,
    sequence_length,
    best_params,
    val_frac=0.90,
    max_epochs=50,
):
    final_val_start = int(len(X_dev) * val_frac)
    X_final_train = X_dev.iloc[:final_val_start]
    y_final_train = y_dev.iloc[:final_val_start]
    X_final_val = X_dev.iloc[final_val_start:]
    y_final_val = y_dev.iloc[final_val_start:]

    (
        scaler,
        X_train_seq,
        y_train_seq,
        X_val_seq,
        y_val_seq,
        X_test_seq,
        y_test_seq,
    ) = scale_and_sequence(
        X_final_train,
        y_final_train,
        X_final_val,
        y_final_val,
        sequence_length,
        X_test=X_test,
        y_test=y_test,
    )

    best_model, checkpoint = train_transformer_lstm(
        X_train_seq,
        y_train_seq,
        X_val_seq,
        y_val_seq,
        params=best_params,
        max_epochs=max_epochs,
        checkpoint_filename="final-transformer-lstm-{epoch:02d}-{val_auc:.4f}",
    )
    test_auc = evaluate_auc(best_model, X_test_seq, y_test_seq)
    return best_model, checkpoint, scaler, test_auc, X_test_seq, y_test_seq

def permutation_importance(
    model,
    X,
    y,
    feature_names,
    n_repeats=10,
):
    baseline_probs = predict_proba(model, X)
    baseline_auc = roc_auc_score(y, baseline_probs)

    results = []

    for feature_idx, feature_name in enumerate(feature_names):

        auc_drops = []

        for _ in range(n_repeats):

            X_permuted = X.copy()

            permutation = np.random.permutation(
                len(X_permuted)
            )

            X_permuted[:, :, feature_idx] = (
                X_permuted[
                    permutation,
                    :,
                    feature_idx
                ]
            )

            permuted_probs = predict_proba(
                model,
                X_permuted
            )

            permuted_auc = roc_auc_score(
                y,
                permuted_probs
            )

            auc_drops.append(
                baseline_auc - permuted_auc
            )

        results.append({
            "feature": feature_name,
            "mean_auc_drop": np.mean(auc_drops),
            "std_auc_drop": np.std(auc_drops),
        })

    importance_df = pd.DataFrame(results)

    importance_df = importance_df.sort_values(
        "mean_auc_drop",
        ascending=False
    )

    return baseline_auc, importance_df