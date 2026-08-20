from collections import deque

import joblib
import pandas as pd

from vnpy_ctastrategy import CtaTemplate
from vnpy.trader.object import BarData

from src.data import prepare_live_sequence
from src.models import TransformerLSTM
from src.training import predict_proba


class ModelStrategy(CtaTemplate):

    author = "Peixi Lin"

    threshold = 0.479
    fixed_size = 100
    holding_minutes = 15
    max_simultaneous = 3

    model_path = "models/final_transformer_lstm.ckpt"
    scaler_path = "models/final_scaler.pkl"

    parameters = [
        "threshold",
        "fixed_size",
        "holding_minutes",
        "max_simultaneous",
    ]

    variables = [
        "probability",
    ]

    probability = 0.0

    def __init__(
        self,
        cta_engine,
        strategy_name,
        vt_symbol,
        setting,
    ):
        super().__init__(
            cta_engine,
            strategy_name,
            vt_symbol,
            setting,
        )

        self.bars = deque(maxlen=100)

        # Each positive prediction creates its own
        # scheduled 15-minute exit.
        self.exit_times = []

        self.model = None
        self.scaler = None

    def on_init(self):
        self.write_log("Loading model and scaler")

        self.scaler = joblib.load(
            self.scaler_path
        )

        self.model = TransformerLSTM.load_from_checkpoint(
            self.model_path,
            map_location="cpu",
        )

        self.model.eval()

    def on_start(self):
        self.write_log("Model strategy started")

    def on_stop(self):
        self.write_log("Model strategy stopped")

    def on_bar(
        self,
        bar: BarData,
    ):
        # These bars are already 5-minute bars.
        self.cancel_all()

        self.bars.append({
            "datetime": bar.datetime,
            "open": bar.open_price,
            "high": bar.high_price,
            "low": bar.low_price,
            "close": bar.close_price,
            "volume": bar.volume,
        })

        # First close trades whose 15-minute
        # holding period has finished.
        self.close_expired_trades(bar)

        # Need enough history to construct indicators
        # and the final 12-bar sequence.
        if len(self.bars) < 30:
            return

        df = pd.DataFrame(
            self.bars
        ).set_index("datetime")

        X_seq = prepare_live_sequence(
            df=df,
            scaler=self.scaler,
            sequence_length=12,
        )

        if X_seq is None:
            return

        probability = predict_proba(
            self.model,
            X_seq,
        )[0]

        self.probability = float(probability)

        if (
            self.probability >= self.threshold
            and len(self.exit_times) < self.max_simultaneous
        ):
            self.open_trade(bar)

        self.put_event()

    def open_trade(
        self,
        bar: BarData,
    ):
        # Marketable limit order for conceptual backtest.
        buy_price = bar.close_price * 1.1

        self.buy(
            buy_price,
            self.fixed_size,
        )

        exit_time = (
            bar.datetime
            + pd.Timedelta(
                minutes=self.holding_minutes
            )
        )

        self.exit_times.append({
            "exit_time": exit_time,
            "volume": self.fixed_size,
        })

    def close_expired_trades(
        self,
        bar: BarData,
    ):
        remaining = []

        for trade in self.exit_times:

            if bar.datetime >= trade["exit_time"]:

                # Very low sell limit so it is marketable
                # in the conceptual bar backtest.
                self.sell(
                    0,
                    trade["volume"],
                )

            else:
                remaining.append(trade)

        self.exit_times = remaining