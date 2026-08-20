import pandas as pd
from vnpy.trader.setting import SETTINGS

SETTINGS["database.timezone"] = "Asia/Shanghai"

from vnpy.trader.constant import Exchange, Interval
from vnpy.trader.database import get_database
from vnpy.trader.object import BarData
from vnpy.trader.utility import ZoneInfo


CSV_PATH = "688981_5min.csv"

SYMBOL = "688981"
EXCHANGE = Exchange.SSE

CHINA_TZ = ZoneInfo("Asia/Shanghai")


def load_csv():
    df = pd.read_csv(CSV_PATH)

    df["datetime"] = pd.to_datetime(
        df["time"].astype(str).str[:14],
        format="%Y%m%d%H%M%S",
    )

    df = df.sort_values("datetime")

    return df


def create_bars(df):
    bars = []

    for row in df.itertuples():

        dt = row.datetime.to_pydatetime()

        dt = dt.replace(
            tzinfo=CHINA_TZ
        )

        bar = BarData(
            symbol=SYMBOL,
            exchange=EXCHANGE,
            datetime=dt,
            interval=Interval.MINUTE,

            open_price=float(row.open),
            high_price=float(row.high),
            low_price=float(row.low),
            close_price=float(row.close),

            volume=float(row.volume),
            turnover=float(row.amount),

            gateway_name="BAOSTOCK",
        )

        bars.append(bar)

    return bars


def main():
    df = load_csv()

    print("CSV rows:", len(df))
    print(
        "Date range:",
        df["datetime"].min(),
        "->",
        df["datetime"].max(),
    )

    bars = create_bars(df)

    print("VeighNa bars:", len(bars))

    database = get_database()

    success = database.save_bar_data(
        bars
    )

    print("Saved:", success)

    from datetime import datetime

    loaded = database.load_bar_data(
        symbol="688981",
        exchange=Exchange.SSE,
        interval=Interval.MINUTE,
        start=datetime(2025, 1, 1, tzinfo=CHINA_TZ),
        end=datetime(2025, 1, 10, tzinfo=CHINA_TZ),
    )

    print("Loaded bars:", len(loaded))

    for bar in loaded[:5]:
        print(
            bar.datetime,
            bar.open_price,
            bar.high_price,
            bar.low_price,
            bar.close_price,
            bar.volume,
        )

if __name__ == "__main__":
    main()