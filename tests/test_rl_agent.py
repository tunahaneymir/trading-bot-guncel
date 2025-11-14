"""RL bileşenleri testleri"""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.rl import PPOAgent, TradingEnvironment, RewardFunction, RLTrainer


@pytest.fixture
def dummy_ohlcv():
    """Dummy OHLCV data"""
    np.random.seed(42)
    return pd.DataFrame({
        'timestamp': pd.date_range('2024-01-01', periods=200, freq='1h'),
        'open': np.random.uniform(100, 110, 200),
        'high': np.random.uniform(105, 115, 200),
        'low': np.random.uniform(95, 105, 200),
        'close': np.random.uniform(100, 110, 200),
        'volume': np.random.uniform(1000, 2000, 200)
    })


class TestTradingEnvironment:
    def test_reset(self, dummy_ohlcv):
        """Reset testi"""
        env = TradingEnvironment(df=dummy_ohlcv, window_size=20, seed=42)
        obs = env.reset()

        assert obs.shape == env.observation_space_shape
        assert isinstance(obs, np.ndarray)
        assert env.current_step == 20
        assert env.balance == 10000.0

    def test_step(self, dummy_ohlcv):
        """Step testi"""
        env = TradingEnvironment(df=dummy_ohlcv, window_size=20, seed=42)
        env.reset()

        obs, reward, done, info = env.step(action=0)

        assert obs.shape == env.observation_space_shape
        assert isinstance(reward, (int, float))
        assert isinstance(done, bool)
        assert isinstance(info, dict)
        assert 'balance' in info
        assert 'position' in info

    def test_action_space(self, dummy_ohlcv):
        """Action space testi"""
        env = TradingEnvironment(df=dummy_ohlcv, seed=42)

        assert env.action_space_size == 3

    def test_buy_sell_cycle(self, dummy_ohlcv):
        """Buy-sell döngüsü testi"""
        env = TradingEnvironment(df=dummy_ohlcv, window_size=20, seed=42)
        env.reset()

        obs, reward, done, info = env.step(action=1)
        assert env.position == 'LONG'
        assert env.position_quantity > 0

        obs, reward, done, info = env.step(action=2)
        assert env.position is None
        assert env.position_quantity == 0
        assert env.trade_count == 2

    def test_episode_completion(self, dummy_ohlcv):
        """Episode tamamlanma testi"""
        env = TradingEnvironment(df=dummy_ohlcv, window_size=20, seed=42)
        env.reset()

        done = False
        steps = 0
        max_steps = len(dummy_ohlcv) - 20

        while not done and steps < max_steps:
            obs, reward, done, info = env.step(action=0)
            steps += 1

        assert done or steps >= max_steps - 1

    def test_observation_shape_consistency(self, dummy_ohlcv):
        """Observation shape tutarlılığı testi"""
        env = TradingEnvironment(df=dummy_ohlcv, window_size=20, seed=42)
        obs1 = env.reset()

        obs2, _, _, _ = env.step(action=0)

        assert obs1.shape == obs2.shape


class TestPPOAgent:
    def test_select_action(self):
        """Action selection testi"""
        agent = PPOAgent(obs_dim=50, action_dim=3, seed=42)
        obs = np.random.randn(50)

        action, log_prob, value = agent.select_action(obs)

        assert 0 <= action < 3
        assert isinstance(log_prob, (int, float))
        assert isinstance(value, (int, float))

    def test_deterministic_action(self):
        """Deterministik action testi"""
        agent = PPOAgent(obs_dim=50, action_dim=3, seed=42)
        obs = np.random.randn(50)

        action1, _, _ = agent.select_action(obs, deterministic=True)
        action2, _, _ = agent.select_action(obs, deterministic=True)

        assert action1 == action2

    def test_update(self):
        """Update testi"""
        agent = PPOAgent(obs_dim=50, action_dim=3, seed=42)

        trajectories = {
            'obs': [np.random.randn(50) for _ in range(10)],
            'actions': [np.random.randint(0, 3) for _ in range(10)],
            'rewards': [np.random.randn() for _ in range(10)],
            'values': [np.random.randn() for _ in range(10)],
            'log_probs': [np.random.randn() for _ in range(10)],
            'dones': [False] * 10
        }

        losses = agent.update(trajectories, epochs=2)

        assert 'policy_loss' in losses
        assert 'value_loss' in losses
        assert 'total_loss' in losses
        assert isinstance(losses['policy_loss'], float)

    def test_compute_advantages(self):
        """Advantage hesaplama testi"""
        agent = PPOAgent(obs_dim=50, action_dim=3, seed=42)

        rewards = [1.0, 2.0, 3.0, 4.0, 5.0]
        values = [1.5, 2.5, 3.5, 4.5, 5.5]
        dones = [False, False, False, False, True]

        advantages, returns = agent.compute_advantages(rewards, values, dones)

        assert len(advantages) == len(rewards)
        assert len(returns) == len(rewards)

    def test_save_load(self, tmp_path):
        """Save-load testi"""
        agent = PPOAgent(obs_dim=50, action_dim=3, seed=42)

        path = tmp_path / "agent.zip"
        agent.save(str(path))

        new_agent = PPOAgent(obs_dim=50, action_dim=3, seed=42)
        new_agent.load(str(path))

        obs = np.random.randn(50)
        action1, _, _ = agent.select_action(obs, deterministic=True)
        action2, _, _ = new_agent.select_action(obs, deterministic=True)

        assert action1 == action2


class TestRewardFunction:
    def test_compute_reward(self):
        """Reward hesaplama testi"""
        reward_fn = RewardFunction()

        reward = reward_fn.compute_reward(
            pnl=100.0,
            drawdown=2.0,
            trade_count=5,
            risk_violations=0,
            position_duration=10,
            total_balance=10000.0
        )

        assert isinstance(reward, (int, float))
        assert -100 < reward < 100

    def test_normalize_reward(self):
        """Reward normalizasyon testi"""
        reward_fn = RewardFunction()

        normalized = reward_fn.normalize_reward(100.0)
        assert -10.0 <= normalized <= 10.0

        normalized = reward_fn.normalize_reward(-100.0)
        assert -10.0 <= normalized <= 10.0

    def test_compute_episode_metrics(self):
        """Episode metrikleri testi"""
        reward_fn = RewardFunction()

        trades = [
            {'pnl': 100.0},
            {'pnl': -50.0},
            {'pnl': 150.0},
            {'pnl': -30.0}
        ]

        metrics = reward_fn.compute_episode_metrics(
            trades=trades,
            initial_balance=10000.0,
            final_balance=10170.0
        )

        assert 'total_return' in metrics
        assert 'win_rate' in metrics
        assert 'avg_profit' in metrics
        assert 'profit_factor' in metrics
        assert 'sharpe_ratio' in metrics

        assert 0.0 <= metrics['win_rate'] <= 1.0

    def test_empty_trades_metrics(self):
        """Boş trade listesi metrikleri testi"""
        reward_fn = RewardFunction()

        metrics = reward_fn.compute_episode_metrics(
            trades=[],
            initial_balance=10000.0,
            final_balance=10000.0
        )

        assert metrics['win_rate'] == 0.0
        assert metrics['total_return'] == 0.0


class TestRLTrainer:
    def test_run_episode(self, dummy_ohlcv):
        """Episode çalıştırma testi"""
        env = TradingEnvironment(df=dummy_ohlcv, window_size=20, seed=42)
        agent = PPOAgent(obs_dim=env.observation_space_shape[0], action_dim=3, seed=42)
        reward_fn = RewardFunction()

        trainer = RLTrainer(env=env, agent=agent, reward_fn=reward_fn, seed=42)

        total_reward, length, trajectories = trainer.run_episode(max_steps=50)

        assert isinstance(total_reward, (int, float))
        assert length > 0
        assert 'obs' in trajectories
        assert 'actions' in trajectories
        assert len(trajectories['obs']) == length

    def test_train_short(self, dummy_ohlcv):
        """Kısa training testi (2 episode)"""
        env = TradingEnvironment(df=dummy_ohlcv, window_size=20, seed=42)
        agent = PPOAgent(obs_dim=env.observation_space_shape[0], action_dim=3, seed=42)
        reward_fn = RewardFunction()

        trainer = RLTrainer(env=env, agent=agent, reward_fn=reward_fn, seed=42)

        results = trainer.train(
            episodes=2,
            max_steps_per_episode=50,
            update_every=1,
            log_every=1
        )

        assert len(results['episode_rewards']) == 2
        assert len(results['episode_lengths']) == 2

    def test_evaluate(self, dummy_ohlcv):
        """Evaluation testi"""
        env = TradingEnvironment(df=dummy_ohlcv, window_size=20, seed=42)
        agent = PPOAgent(obs_dim=env.observation_space_shape[0], action_dim=3, seed=42)
        reward_fn = RewardFunction()

        trainer = RLTrainer(env=env, agent=agent, reward_fn=reward_fn, seed=42)

        eval_results = trainer.evaluate(episodes=2, deterministic=True)

        assert 'avg_reward' in eval_results
        assert 'avg_pnl' in eval_results
        assert 'win_rate' in eval_results
        assert 'sharpe_ratio' in eval_results

    def test_checkpoint_save_load(self, dummy_ohlcv, tmp_path):
        """Checkpoint save-load testi"""
        env = TradingEnvironment(df=dummy_ohlcv, window_size=20, seed=42)
        agent = PPOAgent(obs_dim=env.observation_space_shape[0], action_dim=3, seed=42)
        reward_fn = RewardFunction()

        trainer = RLTrainer(env=env, agent=agent, reward_fn=reward_fn, seed=42)

        trainer.episode_rewards = [1.0, 2.0, 3.0]

        import os
        os.makedirs("models/checkpoints", exist_ok=True)

        trainer.save_checkpoint(episode=5)

        new_trainer = RLTrainer(env=env, agent=agent, reward_fn=reward_fn, seed=42)
        new_trainer.load_checkpoint(episode=5)

        assert len(new_trainer.episode_rewards) == 3
