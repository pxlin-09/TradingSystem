import copy

import numpy as np
import pandas as pd
import torch
from src.training import predict_proba
from sklearn.metrics import roc_auc_score
import shap

class ShapModelWrapper(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        output = self.model(x)

        if output.ndim == 1:
            output = output.unsqueeze(1)

        return output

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

def gradient_importance(
    model,
    X,
    feature_names,
):
    device = next(model.parameters()).device

    X_tensor = torch.tensor(
        X,
        dtype=torch.float32,
        device=device,
        requires_grad=True,
    )

    model.eval()

    logits = model(X_tensor)

    model.zero_grad()

    logits.sum().backward()

    gradients = X_tensor.grad.detach().abs().cpu().numpy()

    # gradients shape:
    # (samples, sequence_length, features)

    feature_importance = gradients.mean(axis=(0, 1))

    result = pd.DataFrame({
        "feature": feature_names,
        "gradient_importance": feature_importance,
    })

    return result.sort_values(
        "gradient_importance",
        ascending=False,
    )

def shap_importance(
    model,
    X_background,
    X_explain,
    feature_names,
    background_size=100,
    explain_size=500,
    nsamples=200,
):
    # SHAP tends to be simpler/safer on CPU.
    shap_model = copy.deepcopy(model).cpu()
    shap_model = ShapModelWrapper(shap_model)
    shap_model.eval()

    rng = np.random.default_rng(42)

    background_size = min(
        background_size,
        len(X_background),
    )

    explain_size = min(
        explain_size,
        len(X_explain),
    )

    background_idx = rng.choice(
        len(X_background),
        size=background_size,
        replace=False,
    )

    explain_idx = rng.choice(
        len(X_explain),
        size=explain_size,
        replace=False,
    )

    background = torch.tensor(
        X_background[background_idx],
        dtype=torch.float32,
    )

    X_sample = torch.tensor(
        X_explain[explain_idx],
        dtype=torch.float32,
    )

    explainer = shap.GradientExplainer(
        shap_model,
        background,
    )

    shap_values = explainer.shap_values(
        X_sample,
        nsamples=nsamples,
    )
    
    shap_values = np.asarray(shap_values)

    if shap_values.ndim == 4 and shap_values.shape[-1] == 1:
        shap_values = shap_values[..., 0]
        shap_values = np.asarray(shap_values)

    # Expected:
    # (samples, sequence_length, features)

    mean_abs_shap = np.abs(
        shap_values
    ).mean(axis=(0, 1))

    result = pd.DataFrame({
        "feature": feature_names,
        "shap_importance": mean_abs_shap,
    })

    result = result.sort_values(
        "shap_importance",
        ascending=False,
    )

    return result, shap_values, explain_idx