"""Trading environment modülü"""

import logging
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class TradingEnvironment:
    """
    Trading environment - Gym/Gymnasium tarzı API.

    Observation Space:
    - OHLCV (son N bar)
    - Technical indicators (SMA, RSI, MACD vs.)
    - Position state (açık pozisyon var mı, entry, PnL)
    - Risk state (rr_weights, risk_score, drawdown)

    Action Space:
    - 0: HOLD
    - 1: BUY
    - 2: SELL
    """

    def __init__(
        self,
        df: pd.DataFrame,
        initial_balance: float = 10000.0,
        window_size: int = 20,
        transaction_cost: float = 0.001,
        max_position_size: float = 0.02,
        seed: int = 42
    ):
        """
        Args:
            df: OHLCV + indicators dataframe
            initial_balance: Başlangıç bakiyesi
            window_size: Observation window boyutu
            transaction_cost: İşlem maliyeti (0.1%)
            max_position_size: Max pozisyon büyüklüğü (portföy %)
            seed: Rastgelelik seed
        """
        self.df = df.reset_index(drop=True)
        self.initial_balance = initial_balance
        self.window_size = window_size
        self.transaction_cost = transaction_cost
        self.max_position_size = max_position_size
        self.seed = seed

        np.random.seed(seed)

        self.current_step = 0
        self.balance = initial_balance
        self.position = None
        self.position_entry_price = 0.0
        self.position_quantity = 0.0
        self.total_pnl = 0.0
        self.trade_count = 0
        self.risk_violations = 0

        self.episode_trades = []
        self.max_balance = initial_balance
        self.current_drawdown = 0.0

        logger.info(
            f"TradingEnvironment initialized: balance={initial_balance}, "
            f"window={window_size}, data_size={len(df)}"
        )

    def reset(self) -> np.ndarray:
        """
        Environment'ı sıfırla.

        Returns:
            observation: Initial observation
        """
        self.current_step = self.window_size
        self.balance = self.initial_balance
        self.position = None
        self.position_entry_price = 0.0
        self.position_quantity = 0.0
        self.total_pnl = 0.0
        self.trade_count = 0
        self.risk_violations = 0
        self.episode_trades = []
        self.max_balance = self.initial_balance
        self.current_drawdown = 0.0

        observation = self._get_observation()

        logger.debug(f"Environment reset. Observation shape: {observation.shape}")

        return observation

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, Dict]:
        """
        Action uygula.

        Args:
            action: 0=HOLD, 1=BUY, 2=SELL

        Returns:
            (observation, reward, done, info)
        """
        if action not in [0, 1, 2]:
            raise ValueError(f"Invalid action: {action}")

        current_price = self.df.loc[self.current_step, 'close']

        pnl, trade_executed = self._execute_trade(action, current_price)

        self.current_step += 1

        done = self.current_step >= len(self.df) - 1

        if self.balance <= 0:
            done = True
            logger.warning("Balance depleted. Episode terminated.")

        observation = self._get_observation()

        self._update_risk_state()

        reward = self._calculate_reward(pnl, trade_executed)

        info = {
            'balance': self.balance,
            'position': self.position,
            'pnl': pnl,
            'total_pnl': self.total_pnl,
            'trade_count': self.trade_count,
            'current_price': current_price,
            'drawdown': self.current_drawdown,
            'risk_violations': self.risk_violations
        }

        return observation, reward, done, info

    def _get_observation(self) -> np.ndarray:
        """
        Mevcut observation'ı oluştur.

        Shape: (window_size * n_features + position_state + risk_state,)
        """
        if self.current_step < self.window_size:
            start_idx = 0
            end_idx = self.window_size
        else:
            start_idx = self.current_step - self.window_size
            end_idx = self.current_step

        window_df = self.df.iloc[start_idx:end_idx]

        ohlcv_cols = ['open', 'high', 'low', 'close', 'volume']
        available_ohlcv = [col for col in ohlcv_cols if col in window_df.columns]

        ohlcv_data = window_df[available_ohlcv].values.flatten()

        indicator_cols = [
            col for col in window_df.columns
            if col not in ohlcv_cols + ['timestamp', 'symbol', 'target']
        ]

        if len(indicator_cols) > 0:
            indicator_data = window_df[indicator_cols].fillna(0).values.flatten()
        else:
            indicator_data = np.array([])

        current_price = self.df.loc[self.current_step, 'close'] if self.current_step < len(self.df) else 1.0

        if self.position == 'LONG':
            unrealized_pnl = (current_price - self.position_entry_price) * self.position_quantity
            position_state = np.array([
                1.0,
                self.position_entry_price / current_price,
                self.position_quantity / self.balance,
                unrealized_pnl / self.balance
            ])
        else:
            position_state = np.array([0.0, 0.0, 0.0, 0.0])

        risk_state = np.array([
            1.0,
            self.current_drawdown,
            float(self.risk_violations) / max(1, self.trade_count),
            0.0,
            0.0
        ])

        observation = np.concatenate([
            ohlcv_data,
            indicator_data,
            position_state,
            risk_state
        ])

        return observation.astype(np.float32)

    def _execute_trade(self, action: int, current_price: float) -> Tuple[float, bool]:
        """
        Trade simülasyonu.

        Args:
            action: 0=HOLD, 1=BUY, 2=SELL
            current_price: Mevcut fiyat

        Returns:
            (pnl, success)
        """
        pnl = 0.0
        trade_executed = False

        if action == 1:
            if self.position is None:
                position_value = self.balance * self.max_position_size
                self.position_quantity = position_value / current_price

                cost = position_value * self.transaction_cost
                self.balance -= cost

                self.position = 'LONG'
                self.position_entry_price = current_price

                self.trade_count += 1
                trade_executed = True

                logger.debug(
                    f"BUY executed: price={current_price:.2f}, "
                    f"qty={self.position_quantity:.4f}, cost={cost:.2f}"
                )

        elif action == 2:
            if self.position == 'LONG':
                exit_value = self.position_quantity * current_price
                cost = exit_value * self.transaction_cost

                pnl = (current_price - self.position_entry_price) * self.position_quantity - cost

                self.balance += exit_value - cost
                self.total_pnl += pnl

                self.episode_trades.append({
                    'entry': self.position_entry_price,
                    'exit': current_price,
                    'pnl': pnl,
                    'quantity': self.position_quantity
                })

                self.position = None
                self.position_entry_price = 0.0
                self.position_quantity = 0.0

                trade_executed = True

                logger.debug(
                    f"SELL executed: price={current_price:.2f}, pnl={pnl:.2f}"
                )

        return pnl, trade_executed

    def _update_risk_state(self) -> None:
        """
        Risk state güncelle (RR sistem entegrasyonu hook'u).

        Gelecekte:
        - AdaptiveRRSystem.calculate_rr()
        - RiskManager.validate_trade()
        """
        if self.balance > self.max_balance:
            self.max_balance = self.balance

        self.current_drawdown = (self.max_balance - self.balance) / self.max_balance

        if self.current_drawdown > 0.1:
            self.risk_violations += 1

    def _calculate_reward(self, pnl: float, trade_executed: bool) -> float:
        """
        Reward hesapla (basit implementasyon).

        Args:
            pnl: Trade PnL
            trade_executed: Trade gerçekleşti mi

        Returns:
            float: Reward
        """
        if trade_executed and pnl != 0:
            reward = np.log1p(abs(pnl)) * np.sign(pnl)
        else:
            reward = 0.0

        drawdown_penalty = -self.current_drawdown * 10.0
        reward += drawdown_penalty

        return reward

    def render(self, mode: str = "human") -> None:
        """
        Görselleştirme (opsiyonel).

        Args:
            mode: Render modu
        """
        if mode == "human":
            logger.info(
                f"Step {self.current_step}: Balance={self.balance:.2f}, "
                f"Position={self.position}, PnL={self.total_pnl:.2f}"
            )

    def close(self) -> None:
        """Environment'ı kapat"""
        logger.debug("Environment closed")

    @property
    def observation_space_shape(self) -> Tuple[int]:
        """Observation shape"""
        dummy_obs = self._get_observation()
        return (dummy_obs.shape[0],)

    @property
    def action_space_size(self) -> int:
        """Action space size (3)"""
        return 3
