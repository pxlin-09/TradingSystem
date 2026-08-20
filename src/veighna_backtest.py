from datetime import datetime

from vnpy.trader.constant import Interval
from vnpy.trader.setting import SETTINGS
from vnpy_ctastrategy.backtesting import BacktestingEngine

from src.veighna import ModelStrategy


SETTINGS["database.timezone"] = "Asia/Shanghai"


def run_backtest():

    engine = BacktestingEngine()

    engine.set_parameters(
        vt_symbol="688981.SSE",

        # Your imported 5-minute bars are stored
        # under Interval.MINUTE
        interval=Interval.MINUTE,

        # Use the held-out period first
        start=datetime(
            2025,
            3,
            5,
        ),

        end=datetime(
            2025,
            12,
            31,
        ),

        # Keep costs zero initially so we can
        # compare with your custom backtester
        rate=0.0,
        slippage=0.0,

        # One share of 688981 corresponds to
        # one unit of price movement here
        size=1,

        pricetick=0.01,

        capital=100_000,
    )

    engine.add_strategy(
        ModelStrategy,
        {
            "threshold": 0.479,
            "fixed_size": 100,
            "holding_minutes": 15,
            "max_simultaneous": 3,
        },
    )

    engine.load_data()

    print(
        "Loaded bars:",
        len(engine.history_data)
    )

    engine.run_backtesting()

    result_df = engine.calculate_result()

    statistics = engine.calculate_statistics()

    print(statistics)

    engine.show_chart()

    return engine, result_df, statistics


if __name__ == "__main__":
    engine, result_df, statistics = run_backtest()