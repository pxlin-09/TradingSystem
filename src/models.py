import lightning as L
import torch
import torch.nn as nn
from torchmetrics.classification import BinaryAUROC


class BinaryClassifier(L.LightningModule):
    def __init__(self, lr=0.001):
        super().__init__()
        self.lr = lr
        self.criterion = nn.BCEWithLogitsLoss()
        self.train_auc = BinaryAUROC()
        self.val_auc = BinaryAUROC()

    def training_step(self, batch, batch_idx):
        X, y = batch
        logits = self(X)
        loss = self.criterion(logits, y)
        probs = torch.sigmoid(logits)
        self.train_auc.update(probs, y.int())
        self.log("train_loss", loss, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        X, y = batch
        logits = self(X)
        loss = self.criterion(logits, y)
        probs = torch.sigmoid(logits)
        self.val_auc.update(probs, y.int())
        self.log("val_loss", loss, prog_bar=True)

    def on_train_epoch_end(self):
        auc = self.train_auc.compute()
        self.log("train_auc", auc, prog_bar=True)
        self.train_auc.reset()

    def on_validation_epoch_end(self):
        auc = self.val_auc.compute()
        self.log("val_auc", auc, prog_bar=True)
        self.val_auc.reset()

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.lr)


class MLP(BinaryClassifier):
    def __init__(self, input_size, lr=0.001, hidden_1=64, hidden_2=32, dropout=0.2):
        super().__init__(lr=lr)
        self.save_hyperparameters()
        self.model = nn.Sequential(
            nn.Linear(input_size, hidden_1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_1, hidden_2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_2, 1),
        )

    def forward(self, x):
        return self.model(x).squeeze(1)


class TransformerLSTM(BinaryClassifier):
    def __init__(
        self,
        num_features,
        d_model=64,
        nhead=4,
        sequence_length=12,
        transformer_layers=1,
        lstm_hidden=64,
        dropout=0.2,
        lr=0.001,
    ):
        super().__init__(lr=lr)
        self.save_hyperparameters()

        self.input_proj = nn.Linear(num_features, d_model)
        self.position_embedding = nn.Parameter(
            torch.zeros(1, sequence_length, d_model)
        )
        self.transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=nhead,
                dropout=dropout,
                dim_feedforward=128,
                batch_first=True,
            ),
            num_layers=transformer_layers,
        )
        self.lstm = nn.LSTM(d_model, lstm_hidden, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(lstm_hidden, 1)

        nn.init.normal_(self.position_embedding, mean=0.0, std=0.02)
        self._init_weights()

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        for name, param in self.lstm.named_parameters():
            if "weight_ih" in name:
                nn.init.xavier_uniform_(param.data)
            elif "weight_hh" in name:
                nn.init.orthogonal_(param.data)
            elif "bias" in name:
                nn.init.zeros_(param.data)

    def forward(self, x):
        x = self.input_proj(x)
        x = x + self.position_embedding[:, : x.size(1), :]
        x = self.transformer(x)
        x, _ = self.lstm(x)
        x = x[:, -1, :]
        x = self.dropout(x)
        x = self.output(x)
        return x.squeeze(1)


def build_transformer_lstm(num_features, sequence_length, params=None, **overrides):
    config = {
        "d_model": 64,
        "nhead": 4,
        "transformer_layers": 1,
        "lstm_hidden": 64,
        "dropout": 0.2,
        "lr": 0.001,
    }
    if params:
        config.update(
            {
                key: params[key]
                for key in ("d_model", "nhead", "lstm_hidden", "dropout", "lr")
                if key in params
            }
        )
        if "transformer_layers" in params:
            config["transformer_layers"] = params["transformer_layers"]
    config.update(overrides)
    return TransformerLSTM(
        num_features=num_features,
        sequence_length=sequence_length,
        **config,
    )
