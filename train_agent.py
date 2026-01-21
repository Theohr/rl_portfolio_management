import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yfinance as yf

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import EvalCallback

from portfolio_env import PortfolioEnv


# -----------------------
# Metrics helpers
# -----------------------
def max_drawdown(equity: pd.Series) -> float:
    peak = equity.cummax()
    dd = (equity / peak) - 1.0
    return float(dd.min())


def annualized_return(equity: pd.Series, periods_per_year: int = 252) -> float:
    total_return = equity.iloc[-1] / equity.iloc[0] - 1.0
    n_periods = len(equity) - 1
    if n_periods <= 0:
        return np.nan
    return float((1 + total_return) ** (periods_per_year / n_periods) - 1)


def annualized_vol(returns: pd.Series, periods_per_year: int = 252) -> float:
    return float(returns.std(ddof=1) * np.sqrt(periods_per_year))


def sharpe_ratio(returns: pd.Series, rf: float = 0.0, periods_per_year: int = 252) -> float:
    rf_per_period = rf / periods_per_year
    excess = returns - rf_per_period
    denom = excess.std(ddof=1)
    if denom == 0 or np.isnan(denom):
        return np.nan
    return float(excess.mean() / denom * np.sqrt(periods_per_year))


def compute_metrics(equity: pd.Series, rf: float = 0.0) -> dict:
    rets = equity.pct_change().dropna()
    return {
        "final_value": float(equity.iloc[-1]),
        "total_return_%": float((equity.iloc[-1] / equity.iloc[0] - 1) * 100),
        "annual_return_%": float(annualized_return(equity) * 100),
        "annual_vol_%": float(annualized_vol(rets) * 100),
        "sharpe": sharpe_ratio(rets, rf=rf),
        "max_drawdown_%": float(max_drawdown(equity) * 100),
    }


# -----------------------
# Data download
# -----------------------
def download_prices(tickers, start, end):
    data = yf.download(tickers, start=start, end=end, auto_adjust=False, progress=True)
    if isinstance(data.columns, pd.MultiIndex):
        if "Adj Close" in data.columns.get_level_values(0):
            px = data["Adj Close"]
        else:
            px = data["Close"]
    else:
        px = data["Adj Close"] if "Adj Close" in data.columns else data["Close"]
    return px.dropna()


def main():
    # -----------------------
    # Config
    # -----------------------
    tickers = ["AAPL", "MSFT", "AMZN", "GOOG", "TSLA"]
    start_date = "2014-01-01"
    end_date = pd.Timestamp.today().strftime("%Y-%m-%d")

    window_length = 30
    trading_cost = 0.001
    leverage_limit = 1.0

    total_timesteps = 200_000
    eval_freq = 10_000

    # Step 6: multiple seeds (set to [0] if you want single run)
    SEEDS = [0, 1, 2]

    # Output folder
    OUTPUT_DIR = "output"
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    SHOW_PLOTS = False  # True opens a window; False saves PNG only

    # -----------------------
    # Load data & features
    # -----------------------
    print("Downloading data...")
    price_df = download_prices(tickers, start_date, end_date)
    print(price_df.head())
    print(f"Loaded {len(price_df)} days for {len(tickers)} assets.")

    returns_df = price_df.pct_change()
    mom_df = returns_df.rolling(10).mean()
    vol_df = returns_df.rolling(10).std()

    feat_idx = pd.concat([returns_df, mom_df, vol_df], axis=1).dropna().index
    price_df = price_df.loc[feat_idx]
    returns_df = returns_df.loc[feat_idx]
    mom_df = mom_df.loc[feat_idx]
    vol_df = vol_df.loc[feat_idx]

    prices = price_df.values.astype(np.float32)  # (T, N)
    rets = returns_df.values.astype(np.float32)
    mom = mom_df.values.astype(np.float32)
    vol = vol_df.values.astype(np.float32)

    # (T-1, N, 3) aligned with env returns length T-1
    features = np.stack([rets[1:], mom[1:], vol[1:]], axis=2).astype(np.float32)

    # -----------------------
    # Step 5: Train/Val/Test split (chronological)
    # -----------------------
    n_steps = len(prices)
    train_end = int(0.70 * n_steps)
    val_end = int(0.85 * n_steps)

    train_prices = prices[:train_end]
    val_prices = prices[train_end - window_length:val_end]
    test_prices = prices[val_end - window_length:]

    train_features = features[:train_end - 1]
    val_features = features[train_end - window_length - 1:val_end - 1]
    test_features = features[val_end - window_length - 1:]

    # Baseline test period dataframe
    test_price_df = price_df.iloc[val_end:]

    all_seed_rows = []

    for seed in SEEDS:
        print(f"\n====================")
        print(f"Run with seed = {seed}")
        print(f"====================")

        seed_dir = os.path.join(OUTPUT_DIR, f"seed_{seed}")
        os.makedirs(seed_dir, exist_ok=True)

        np.random.seed(seed)

        def make_train_env():
            return PortfolioEnv(
                prices=train_prices,
                features=train_features,
                window_length=window_length,
                trading_cost=trading_cost,
                leverage_limit=leverage_limit,
            )

        def make_val_env():
            return PortfolioEnv(
                prices=val_prices,
                features=val_features,
                window_length=window_length,
                trading_cost=trading_cost,
                leverage_limit=leverage_limit,
            )

        train_env = DummyVecEnv([make_train_env])
        val_env = DummyVecEnv([make_val_env])

        # PPO model
        model = PPO("MlpPolicy", train_env, verbose=1, seed=seed)

        # Best model selection on validation
        eval_callback = EvalCallback(
            val_env,
            best_model_save_path=os.path.join(seed_dir, "best_model"),
            log_path=os.path.join(seed_dir, "eval_logs"),
            eval_freq=eval_freq,
            deterministic=True,
            verbose=1,
        )

        print("Starting training...")
        model.learn(total_timesteps=total_timesteps, callback=eval_callback)

        # Load best model from validation
        best_model_path = os.path.join(seed_dir, "best_model", "best_model.zip")
        model = PPO.load(best_model_path)

        # Save a copy as the main model zip in seed folder
        model.save(os.path.join(seed_dir, "ppo_portfolio_multi_stock"))
        print("Saved model:", os.path.join(seed_dir, "ppo_portfolio_multi_stock.zip"))

        # -----------------------
        # Evaluate on test set
        # -----------------------
        print("Evaluating on test set...")
        test_env = PortfolioEnv(
            prices=test_prices,
            features=test_features,
            window_length=window_length,
            trading_cost=trading_cost,
            leverage_limit=leverage_limit,
        )

        obs, _ = test_env.reset()
        terminated = False
        truncated = False

        rl_values = [test_env.portfolio_value]
        weights_log, turnover_log, leverage_log = [], [], []

        while not (terminated or truncated):
            action, _ = model.predict(obs, deterministic=True)
            obs, _, terminated, truncated, info = test_env.step(action)

            rl_values.append(info["portfolio_value"])
            weights_log.append(info["weights"])
            turnover_log.append(info["turnover"])
            leverage_log.append(float(np.sum(np.abs(info["weights"]))))

        # Index alignment
        rl_index = test_price_df.index[:len(rl_values)]
        rl_equity = pd.Series(rl_values, index=rl_index, name="rl_equity")

        # Baselines (test only)
        test_returns = test_price_df.pct_change().dropna()

        equal_w = np.ones(len(tickers)) / len(tickers)
        ew_ret = test_returns.dot(equal_w)
        ew_equity = (1 + ew_ret).cumprod()
        ew_equity.name = "equal_weight_equity"

        bh_equity = (1 + test_returns.iloc[:, 0]).cumprod()
        bh_equity.name = f"buy_hold_{tickers[0]}"

        # Metrics
        metrics = pd.DataFrame([
            {"strategy": "RL Agent", **compute_metrics(rl_equity)},
            {"strategy": "Equal-Weight Buy&Hold", **compute_metrics(ew_equity)},
            {"strategy": f"Buy&Hold {tickers[0]}", **compute_metrics(bh_equity)},
        ])
        metrics.insert(0, "seed", seed)

        print("\n=== Performance Metrics (Test Period) ===")
        print(metrics.to_string(index=False))

        # Save outputs to seed folder
        metrics.to_csv(os.path.join(seed_dir, "metrics_test.csv"), index=False)
        rl_equity.to_csv(os.path.join(seed_dir, "equity_rl.csv"))
        ew_equity.to_csv(os.path.join(seed_dir, "equity_equal_weight.csv"))
        bh_equity.to_csv(os.path.join(seed_dir, "equity_buy_hold.csv"))

        weights_df = pd.DataFrame(weights_log, columns=tickers, index=rl_index[1:])
        weights_df.to_csv(os.path.join(seed_dir, "weights_rl.csv"))

        pd.Series(turnover_log, index=rl_index[1:], name="turnover").to_csv(os.path.join(seed_dir, "turnover_rl.csv"))
        pd.Series(leverage_log, index=rl_index[1:], name="leverage_l1").to_csv(os.path.join(seed_dir, "leverage_rl.csv"))

        # Plot 3 lines
        plt.figure(figsize=(10, 6))
        rl_equity.plot(label="RL Agent")
        ew_equity.plot(label="Equal-Weight Buy & Hold")
        bh_equity.plot(label=f"Buy & Hold {tickers[0]}")
        plt.title("Equity Curves - Test Period")
        plt.xlabel("Date")
        plt.ylabel("Portfolio Value (normalised)")
        plt.grid(True)
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(seed_dir, "equity_curves.png"), dpi=200)
        print("Saved plot:", os.path.join(seed_dir, "equity_curves.png"))

        if SHOW_PLOTS:
            plt.show()
        else:
            plt.close()

        # For cross-seed summary: keep RL metrics only
        rl_row = {"seed": seed, **compute_metrics(rl_equity)}
        all_seed_rows.append(rl_row)

    # Cross-seed summary (RL only)
    summary = pd.DataFrame(all_seed_rows)
    summary.to_csv(os.path.join(OUTPUT_DIR, "metrics_rl_seeds.csv"), index=False)

    print("\n=== RL Metrics across seeds (summary) ===")
    print(summary.to_string(index=False))
    print("\n=== RL Metrics describe() ===")
    print(summary.describe().to_string())


if __name__ == "__main__":
    main()
