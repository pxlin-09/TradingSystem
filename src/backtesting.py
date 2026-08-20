import pandas as pd


def backtest_fixed_horizon(
    probabilities,
    signal_index,
    prices,
    threshold=0.4971,
    horizon_minutes=15,
    max_simultaneous=3,
    available_fraction=0.30,
    starting_capital=100_000,
    commission=0.0,
    slippage=0.0,
):
    print("Threshold:", threshold)


    current_capital = starting_capital
    available_cash = starting_capital

    open_trades = []
    completed_trades = []

    for probability, timestamp in zip(
        probabilities,
        signal_index,
    ):

        # -----------------------------------
        # 1. Close trades that have ended
        # -----------------------------------

        still_open = []

        for trade in open_trades:

            if trade["exit_time"] <= timestamp:

                exit_price = prices.loc[
                    trade["exit_time"]
                ]

                # Sell slightly lower when slippage > 0
                exit_execution_price = (
                    exit_price * (1 - slippage)
                )

                proceeds_before_fee = (
                    trade["shares"]
                    * exit_execution_price
                )

                exit_commission = (
                    proceeds_before_fee
                    * commission
                )

                net_proceeds = (
                    proceeds_before_fee
                    - exit_commission
                )

                available_cash += net_proceeds

                realized_pnl = (
                    net_proceeds
                    - trade["investment"]
                    - trade["entry_commission"]
                )

                current_capital += realized_pnl

                trade["exit_price"] = exit_price
                trade["exit_execution_price"] = (
                    exit_execution_price
                )
                trade["exit_commission"] = (
                    exit_commission
                )
                trade["proceeds"] = net_proceeds
                trade["pnl"] = realized_pnl
                trade["return"] = (
                    realized_pnl
                    / (
                        trade["investment"]
                        + trade["entry_commission"]
                    )
                )

                completed_trades.append(
                    trade
                )

            else:
                still_open.append(
                    trade
                )

        open_trades = still_open

        # -----------------------------------
        # 2. Check whether we want to enter
        # -----------------------------------

        if probability < threshold:
            continue

        if len(open_trades) >= max_simultaneous:
            continue

        # -----------------------------------
        # 3. Find exact exit timestamp
        # -----------------------------------

        exit_time = (
            timestamp
            + pd.Timedelta(
                minutes=horizon_minutes
            )
        )

        if exit_time not in prices.index:
            continue

        # -----------------------------------
        # 4. Determine amount to invest
        # -----------------------------------

        investment = (
            available_cash
            * available_fraction
        )

        if investment <= 0:
            continue

        # -----------------------------------
        # 5. Open trade
        # -----------------------------------

        entry_price = prices.loc[
            timestamp
        ]

        # Buy slightly higher when slippage > 0
        entry_execution_price = (
            entry_price * (1 + slippage)
        )

        shares = (
            investment
            / entry_execution_price
        )

        entry_commission = (
            investment
            * commission
        )

        total_cash_required = (
            investment
            + entry_commission
        )

        # Safety check in case fees are large
        if total_cash_required > available_cash:
            investment = (
                available_cash
                / (1 + commission)
            )

            entry_commission = (
                investment
                * commission
            )

            shares = (
                investment
                / entry_execution_price
            )

            total_cash_required = (
                investment
                + entry_commission
            )

        available_cash -= total_cash_required

        open_trades.append({
            "entry_time": timestamp,
            "exit_time": exit_time,
            "probability": probability,
            "entry_price": entry_price,
            "entry_execution_price": entry_execution_price,
            "investment": investment,
            "shares": shares,
            "entry_commission": entry_commission,
        })

    # -----------------------------------
    # 6. Close remaining trades
    # -----------------------------------

    for trade in open_trades:

        if trade["exit_time"] not in prices.index:
            continue

        exit_price = prices.loc[
            trade["exit_time"]
        ]

        exit_execution_price = (
            exit_price * (1 - slippage)
        )

        proceeds_before_fee = (
            trade["shares"]
            * exit_execution_price
        )

        exit_commission = (
            proceeds_before_fee
            * commission
        )

        net_proceeds = (
            proceeds_before_fee
            - exit_commission
        )

        available_cash += net_proceeds

        realized_pnl = (
            net_proceeds
            - trade["investment"]
            - trade["entry_commission"]
        )

        current_capital += realized_pnl

        trade["exit_price"] = exit_price
        trade["exit_execution_price"] = exit_execution_price
        trade["exit_commission"] = exit_commission
        trade["proceeds"] = net_proceeds
        trade["pnl"] = realized_pnl
        trade["return"] = (
            realized_pnl
            / (
                trade["investment"]
                + trade["entry_commission"]
            )
        )

        completed_trades.append(
            trade
        )

    trades_df = pd.DataFrame(
        completed_trades
    )

    return {
        "starting_capital": starting_capital,
        "ending_capital": current_capital,
        "available_cash": available_cash,
        "total_return": (
            current_capital
            / starting_capital
            - 1
        ),
        "trades": trades_df,
    }