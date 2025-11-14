"""Reward function modülü"""

import logging
from typing import Dict, Optional

import numpy as np

logger = logging.getLogger(__name__)


class RewardFunction:
    """
    RL reward function.

    Bileşenler:
    1. PnL reward (normalized)
    2. Drawdown penalty
    3. Overtrading penalty
    4. Risk violation penalty
    5. Position duration bonus
    """

    def __init__(
        self,
        pnl_weight: float = 1.0,
        drawdown_penalty: float = 2.0,
        overtrading_penalty: float = 0.5,
        risk_violation_penalty: float = 5.0,
        position_duration_bonus: float = 0.1
    ):
        """
        Args:
            pnl_weight: PnL ağırlığı
            drawdown_penalty: Drawdown ceza katsayısı
            overtrading_penalty: Overtrading ceza katsayısı
            risk_violation_penalty: Risk ihlali ceza katsayısı
            position_duration_bonus: Pozisyon tutma bonus katsayısı
        """
        self.pnl_weight = pnl_weight
        self.drawdown_penalty = drawdown_penalty
        self.overtrading_penalty = overtrading_penalty
        self.risk_violation_penalty = risk_violation_penalty
        self.position_duration_bonus = position_duration_bonus

        logger.info(
            f"RewardFunction initialized: pnl_w={pnl_weight}, "
            f"dd_pen={drawdown_penalty}, ot_pen={overtrading_penalty}"
        )

    def compute_reward(
        self,
        pnl: float,
        drawdown: float,
        trade_count: int,
        risk_violations: int,
        position_duration: int,
        total_balance: float,
        **kwargs
    ) -> float:
        """
        Reward hesapla.

        Args:
            pnl: Trade PnL (USDT)
            drawdown: Mevcut drawdown (%)
            trade_count: Episode içindeki trade sayısı
            risk_violations: Risk ihlali sayısı
            position_duration: Pozisyon tutma süresi (bar)
            total_balance: Toplam bakiye

        Returns:
            reward: Toplam reward değeri

        Formula:
            reward = pnl_normalized * pnl_weight
                   - drawdown * drawdown_penalty
                   - overtrading_score * overtrading_penalty
                   - risk_violations * risk_violation_penalty
                   + duration_bonus
        """
        try:
            pnl_norm = np.log1p(abs(pnl)) * np.sign(pnl)

            max_trades_per_episode = 50
            overtrading_score = max(0, trade_count - max_trades_per_episode)

            duration_bonus = min(position_duration * self.position_duration_bonus, 5.0)

            reward = (
                pnl_norm * self.pnl_weight
                - drawdown * self.drawdown_penalty
                - overtrading_score * self.overtrading_penalty
                - risk_violations * self.risk_violation_penalty
                + duration_bonus
            )

            reward = self.normalize_reward(reward)

            return reward

        except Exception as e:
            logger.error(f"Error computing reward: {e}")
            return 0.0

    def normalize_reward(self, reward: float) -> float:
        """
        Reward normalizasyonu (PPO stabilitesi için).

        Simple approach: clip to [-10, 10]

        Args:
            reward: Raw reward

        Returns:
            float: Normalized reward
        """
        return np.clip(reward, -10.0, 10.0)

    def compute_episode_metrics(
        self,
        trades: list,
        initial_balance: float,
        final_balance: float
    ) -> Dict[str, float]:
        """
        Episode metriklerini hesapla.

        Args:
            trades: Trade listesi
            initial_balance: Başlangıç bakiyesi
            final_balance: Bitiş bakiyesi

        Returns:
            Dict[str, float]: Metrikler
        """
        try:
            if len(trades) == 0:
                return {
                    'total_return': 0.0,
                    'win_rate': 0.0,
                    'avg_profit': 0.0,
                    'avg_loss': 0.0,
                    'profit_factor': 0.0,
                    'sharpe_ratio': 0.0
                }

            pnls = [trade.get('pnl', 0.0) for trade in trades]

            total_return = (final_balance - initial_balance) / initial_balance

            winning_trades = [p for p in pnls if p > 0]
            losing_trades = [p for p in pnls if p < 0]

            win_rate = len(winning_trades) / len(pnls) if len(pnls) > 0 else 0.0

            avg_profit = np.mean(winning_trades) if len(winning_trades) > 0 else 0.0
            avg_loss = abs(np.mean(losing_trades)) if len(losing_trades) > 0 else 0.0

            total_profit = sum(winning_trades)
            total_loss = abs(sum(losing_trades))

            profit_factor = total_profit / total_loss if total_loss > 0 else 0.0

            if len(pnls) > 1:
                returns = np.array(pnls) / initial_balance
                sharpe_ratio = (
                    np.mean(returns) / (np.std(returns) + 1e-10) * np.sqrt(len(returns))
                )
            else:
                sharpe_ratio = 0.0

            return {
                'total_return': total_return,
                'win_rate': win_rate,
                'avg_profit': avg_profit,
                'avg_loss': avg_loss,
                'profit_factor': profit_factor,
                'sharpe_ratio': sharpe_ratio
            }

        except Exception as e:
            logger.error(f"Error computing episode metrics: {e}")
            return {}
