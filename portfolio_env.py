import gym
from gym import spaces
import numpy as np
from gym.utils import seeding


class PortfolioEnv(gym.Env):
    def __init__(
        self,
        prices: np.ndarray,
        features: np.ndarray | None = None,
        window_length: int = 30,
        trading_cost: float = 0.001,
        leverage_limit: float = 1.0,
    ):
        super().__init__()

        assert prices.ndim == 2, "prices must be shape (T, N)"
        self.prices = prices.astype(np.float32)
        self.window_length = int(window_length)
        self.trading_cost = float(trading_cost)
        self.leverage_limit = float(leverage_limit)

        self.n_steps, self.n_assets = self.prices.shape

        # Compute returns (T-1, N)
        self.returns = (self.prices[1:] - self.prices[:-1]) / (self.prices[:-1] + 1e-12)

        # Features aligned to returns time index (T-1, N, F)
        if features is None:
            self.features = self.returns[:, :, None].astype(np.float32)  # (T-1, N, 1)
        else:
            features = features.astype(np.float32)
            assert features.ndim == 3, "features must be shape (T-1, N, F)"
            assert features.shape[1] == self.n_assets, "features asset dim must equal N"

            min_len = min(features.shape[0], self.returns.shape[0])
            self.returns = self.returns[:min_len]
            self.features = features[:min_len]

        self.n_features = self.features.shape[2]

        # Now the effective timeline is returns_len
        self.max_step = self.returns.shape[0] - 1

        obs_size = self.window_length * self.n_assets * self.n_features + self.n_assets + 1
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(obs_size,), dtype=np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(self.n_assets,), dtype=np.float32)

        self.np_random, _ = seeding.np_random(None)

        self.current_step = None
        self.portfolio_value = None
        self.weights = None

        self.reset()

    def seed(self, seed=None):
        self.np_random, seed = seeding.np_random(seed)
        return [seed]

    def reset(self, seed=None, options=None):
        if seed is not None:
            self.seed(seed)

        self.current_step = self.window_length
        self.portfolio_value = 1.0
        self.weights = np.zeros(self.n_assets, dtype=np.float32)

        obs = self._get_observation()
        info = {}
        return obs, info

    def _get_observation(self):
        start = self.current_step - self.window_length
        end = self.current_step
        window = self.features[start:end]  # (window, N, F)
        obs = np.concatenate(
            [window.reshape(-1), self.weights, np.array([self.portfolio_value], dtype=np.float32)]
        ).astype(np.float32)
        return obs

    def step(self, action):
        action = np.asarray(action, dtype=np.float32)
        action = np.clip(action, -1.0, 1.0)

        # leverage constraint: sum(|w|) <= limit
        abs_sum = float(np.sum(np.abs(action)))
        if abs_sum > self.leverage_limit and abs_sum > 0:
            action = action * (self.leverage_limit / abs_sum)

        turnover = float(np.sum(np.abs(action - self.weights)))
        cost = self.trading_cost * turnover

        asset_returns = self.returns[self.current_step]
        gross = float(np.dot(action, asset_returns))
        net = gross - cost

        prev_value = self.portfolio_value
        self.portfolio_value *= (1.0 + net)
        reward = float(np.log(self.portfolio_value + 1e-8) - np.log(prev_value + 1e-8))

        self.weights = action
        self.current_step += 1

        info = {
            "portfolio_value": self.portfolio_value,
            "weights": self.weights.copy(),
            "turnover": turnover,
            "gross_return": gross,
            "net_return": net,
            "transaction_cost": cost,
        }

        terminated = bool(self.current_step >= self.max_step)
        truncated = False
        return self._get_observation(), reward, terminated, truncated, info

