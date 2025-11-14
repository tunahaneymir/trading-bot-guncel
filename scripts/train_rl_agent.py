"""
RL agent eğitim script'i.

Usage:
    python -m scripts.train_rl_agent --episodes 1000
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.core.config_manager import ConfigManager
from src.rl import RLTrainer, PPOAgent, TradingEnvironment, RewardFunction


def setup_logging():
    """Logging kurulumu"""
    log_dir = Path("logs")
    log_dir.mkdir(exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s | %(levelname)-8s | %(name)s | %(message)s',
        handlers=[
            logging.FileHandler('logs/rl_training.log'),
            logging.StreamHandler()
        ]
    )


def generate_dummy_data(n_samples: int = 5000, seed: int = 42) -> pd.DataFrame:
    """
    Dummy OHLCV data oluştur.

    Args:
        n_samples: Örnek sayısı
        seed: Random seed

    Returns:
        pd.DataFrame: OHLCV data
    """
    np.random.seed(seed)

    base_price = 100.0
    prices = [base_price]

    for _ in range(n_samples - 1):
        change = np.random.randn() * 0.02
        new_price = prices[-1] * (1 + change)
        prices.append(new_price)

    df = pd.DataFrame({
        'timestamp': pd.date_range('2020-01-01', periods=n_samples, freq='1h'),
        'open': prices,
        'high': [p * (1 + abs(np.random.randn() * 0.01)) for p in prices],
        'low': [p * (1 - abs(np.random.randn() * 0.01)) for p in prices],
        'close': prices,
        'volume': np.random.uniform(1000, 2000, n_samples)
    })

    for window in [5, 10, 20]:
        df[f'sma_{window}'] = df['close'].rolling(window).mean()
        df[f'rsi_{window}'] = 50 + np.random.randn(n_samples) * 20

    df = df.fillna(method='bfill')

    return df


def main():
    parser = argparse.ArgumentParser(description='RL Agent Training')
    parser.add_argument('--episodes', type=int, default=1000,
                        help='Number of episodes')
    parser.add_argument('--max-steps', type=int, default=500,
                        help='Max steps per episode')
    parser.add_argument('--update-every', type=int, default=10,
                        help='Update agent every N episodes')
    parser.add_argument('--checkpoint-every', type=int, default=100,
                        help='Save checkpoint every N episodes')
    parser.add_argument('--eval-episodes', type=int, default=10,
                        help='Evaluation episode count')
    parser.add_argument('--config', type=str, default=None,
                        help='Config file path')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    args = parser.parse_args()

    setup_logging()
    logger = logging.getLogger(__name__)

    try:
        logger.info("="*60)
        logger.info("RL AGENT TRAINING STARTED")
        logger.info("="*60)
        logger.info(f"Episodes: {args.episodes}")
        logger.info(f"Max Steps: {args.max_steps}")
        logger.info(f"Update Every: {args.update_every}")
        logger.info(f"Seed: {args.seed}")

        config_manager = ConfigManager()
        rl_config = config_manager.get('rl', {})

        if args.config:
            logger.info(f"Loading custom config from {args.config}")

        logger.info("Generating training data...")
        df = generate_dummy_data(n_samples=5000, seed=args.seed)
        logger.info(f"Data generated: {len(df)} samples")

        logger.info("Creating trading environment...")
        env = TradingEnvironment(
            df=df,
            initial_balance=10000.0,
            window_size=20,
            transaction_cost=0.001,
            max_position_size=0.02,
            seed=args.seed
        )

        obs_dim = env.observation_space_shape[0]
        logger.info(f"Observation dimension: {obs_dim}")

        logger.info("Creating PPO agent...")
        agent = PPOAgent(
            obs_dim=obs_dim,
            action_dim=3,
            hidden_sizes=[128, 64],
            lr=rl_config.get('training', {}).get('learning_rate', 0.0001),
            gamma=rl_config.get('training', {}).get('gamma', 0.99),
            clip_ratio=0.2,
            seed=args.seed
        )

        logger.info("Creating reward function...")
        reward_fn = RewardFunction(
            pnl_weight=rl_config.get('reward', {}).get('pnl_weight', 1.0),
            drawdown_penalty=2.0,
            overtrading_penalty=0.5,
            risk_violation_penalty=5.0,
            position_duration_bonus=0.1
        )

        logger.info("Creating RL trainer...")
        trainer = RLTrainer(
            env=env,
            agent=agent,
            reward_fn=reward_fn,
            config=rl_config,
            seed=args.seed
        )

        logger.info("Starting training...")
        results = trainer.train(
            episodes=args.episodes,
            max_steps_per_episode=args.max_steps,
            update_every=args.update_every,
            checkpoint_every=args.checkpoint_every,
            log_every=10
        )

        logger.info("="*60)
        logger.info("TRAINING COMPLETED")
        logger.info("="*60)
        logger.info(f"Total Episodes: {len(results['episode_rewards'])}")
        logger.info(f"Avg Reward (last 100): {np.mean(results['episode_rewards'][-100:]):.2f}")
        logger.info(f"Avg Length (last 100): {np.mean(results['episode_lengths'][-100:]):.1f}")

        if len(results['policy_losses']) > 0:
            logger.info(f"Avg Policy Loss (last 10): {np.mean(results['policy_losses'][-10:]):.4f}")
            logger.info(f"Avg Value Loss (last 10): {np.mean(results['value_losses'][-10:]):.4f}")

        logger.info("\nEvaluating agent...")
        eval_results = trainer.evaluate(episodes=args.eval_episodes, deterministic=True)

        logger.info("="*60)
        logger.info("EVALUATION RESULTS")
        logger.info("="*60)
        logger.info(f"Avg Reward: {eval_results['avg_reward']:.2f}")
        logger.info(f"Avg PnL: {eval_results['avg_pnl']:.2f}")
        logger.info(f"Win Rate: {eval_results['win_rate']:.2%}")
        logger.info(f"Sharpe Ratio: {eval_results['sharpe_ratio']:.2f}")

        logger.info("\nSaving final agent...")
        agent.save("models/ppo_agent_final.zip")
        logger.info("Agent saved to: models/ppo_agent_final.zip")

        logger.info("="*60)
        logger.info("RL AGENT TRAINING COMPLETED SUCCESSFULLY")
        logger.info("="*60)

    except Exception as e:
        logger.error(f"Error in training: {e}", exc_info=True)
        sys.exit(1)


if __name__ == '__main__':
    main()
