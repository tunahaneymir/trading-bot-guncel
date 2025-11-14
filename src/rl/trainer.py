"""RL training modülü"""

import logging
import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .environment import TradingEnvironment
from .ppo_agent import PPOAgent
from .reward_function import RewardFunction

logger = logging.getLogger(__name__)


class RLTrainer:
    """
    RL training pipeline.

    Bileşenler:
    - TradingEnvironment
    - PPOAgent
    - RewardFunction
    """

    def __init__(
        self,
        env: TradingEnvironment,
        agent: PPOAgent,
        reward_fn: RewardFunction,
        config: Optional[Dict] = None,
        seed: int = 42
    ):
        """
        Args:
            env: Trading environment
            agent: PPO agent
            reward_fn: Reward function
            config: Training config
            seed: Rastgelelik seed
        """
        self.env = env
        self.agent = agent
        self.reward_fn = reward_fn
        self.config = config or {}
        self.seed = seed

        np.random.seed(seed)

        self.episode_rewards = []
        self.episode_lengths = []
        self.policy_losses = []
        self.value_losses = []

        logger.info(
            f"RLTrainer initialized with config={config}"
        )

    def train(
        self,
        episodes: int = 1000,
        max_steps_per_episode: int = 500,
        update_every: int = 10,
        checkpoint_every: int = 100,
        log_every: int = 10
    ) -> Dict[str, List]:
        """
        RL eğitimi.

        Args:
            episodes: Toplam episode sayısı
            max_steps_per_episode: Episode başına max adım
            update_every: Kaç episode'da bir PPO update
            checkpoint_every: Kaç episode'da bir checkpoint
            log_every: Kaç episode'da bir log

        Returns:
            {
                'episode_rewards': List[float],
                'episode_lengths': List[int],
                'policy_losses': List[float],
                'value_losses': List[float]
            }
        """
        try:
            logger.info(
                f"Starting RL training: episodes={episodes}, "
                f"max_steps={max_steps_per_episode}"
            )

            trajectory_buffer = {
                'obs': [],
                'actions': [],
                'rewards': [],
                'values': [],
                'log_probs': [],
                'dones': []
            }

            for episode in range(episodes):
                total_reward, episode_length, trajectories = self.run_episode(
                    max_steps=max_steps_per_episode
                )

                self.episode_rewards.append(total_reward)
                self.episode_lengths.append(episode_length)

                for key in trajectory_buffer.keys():
                    trajectory_buffer[key].extend(trajectories[key])

                if (episode + 1) % update_every == 0 and len(trajectory_buffer['obs']) > 0:
                    losses = self.agent.update(trajectory_buffer, epochs=10)

                    self.policy_losses.append(losses['policy_loss'])
                    self.value_losses.append(losses['value_loss'])

                    trajectory_buffer = {
                        'obs': [],
                        'actions': [],
                        'rewards': [],
                        'values': [],
                        'log_probs': [],
                        'dones': []
                    }

                    logger.debug(
                        f"Episode {episode}: Updated agent. "
                        f"Policy loss={losses['policy_loss']:.4f}, "
                        f"Value loss={losses['value_loss']:.4f}"
                    )

                if (episode + 1) % log_every == 0:
                    avg_reward = np.mean(self.episode_rewards[-log_every:])
                    avg_length = np.mean(self.episode_lengths[-log_every:])

                    logger.info(
                        f"Episode {episode + 1}/{episodes}: "
                        f"Avg Reward={avg_reward:.2f}, "
                        f"Avg Length={avg_length:.1f}, "
                        f"Total Reward={total_reward:.2f}"
                    )

                if (episode + 1) % checkpoint_every == 0:
                    self.save_checkpoint(episode + 1)

            logger.info("RL training completed")

            return {
                'episode_rewards': self.episode_rewards,
                'episode_lengths': self.episode_lengths,
                'policy_losses': self.policy_losses,
                'value_losses': self.value_losses
            }

        except Exception as e:
            logger.error(f"Error in training: {e}")
            raise

    def run_episode(self, max_steps: int = 500) -> Tuple[float, int, Dict]:
        """
        Tek episode çalıştır.

        Args:
            max_steps: Maksimum adım sayısı

        Returns:
            (total_reward, episode_length, trajectories)
        """
        try:
            obs = self.env.reset()
            done = False
            step = 0
            total_reward = 0.0

            trajectories = {
                'obs': [],
                'actions': [],
                'rewards': [],
                'values': [],
                'log_probs': [],
                'dones': []
            }

            while not done and step < max_steps:
                action, log_prob, value = self.agent.select_action(obs, deterministic=False)

                next_obs, reward, done, info = self.env.step(action)

                trajectories['obs'].append(obs)
                trajectories['actions'].append(action)
                trajectories['rewards'].append(reward)
                trajectories['values'].append(value)
                trajectories['log_probs'].append(log_prob)
                trajectories['dones'].append(done)

                total_reward += reward
                obs = next_obs
                step += 1

            return total_reward, step, trajectories

        except Exception as e:
            logger.error(f"Error running episode: {e}")
            raise

    def evaluate(
        self,
        episodes: int = 10,
        deterministic: bool = True
    ) -> Dict[str, float]:
        """
        Agent değerlendirmesi.

        Args:
            episodes: Değerlendirme episode sayısı
            deterministic: Deterministik policy kullan

        Returns:
            {
                'avg_reward': float,
                'avg_pnl': float,
                'win_rate': float,
                'sharpe_ratio': float
            }
        """
        try:
            logger.info(f"Evaluating agent for {episodes} episodes...")

            rewards = []
            pnls = []
            all_trades = []

            for episode in range(episodes):
                obs = self.env.reset()
                done = False
                episode_reward = 0.0

                while not done:
                    action, _, _ = self.agent.select_action(obs, deterministic=deterministic)
                    obs, reward, done, info = self.env.step(action)
                    episode_reward += reward

                rewards.append(episode_reward)
                pnls.append(info['total_pnl'])

                if hasattr(self.env, 'episode_trades'):
                    all_trades.extend(self.env.episode_trades)

            avg_reward = np.mean(rewards)
            avg_pnl = np.mean(pnls)

            if len(all_trades) > 0:
                winning_trades = [t for t in all_trades if t.get('pnl', 0) > 0]
                win_rate = len(winning_trades) / len(all_trades)

                trade_pnls = [t.get('pnl', 0) for t in all_trades]
                if len(trade_pnls) > 1:
                    sharpe_ratio = (
                        np.mean(trade_pnls) / (np.std(trade_pnls) + 1e-10)
                        * np.sqrt(len(trade_pnls))
                    )
                else:
                    sharpe_ratio = 0.0
            else:
                win_rate = 0.0
                sharpe_ratio = 0.0

            results = {
                'avg_reward': avg_reward,
                'avg_pnl': avg_pnl,
                'win_rate': win_rate,
                'sharpe_ratio': sharpe_ratio
            }

            logger.info(
                f"Evaluation results: Avg Reward={avg_reward:.2f}, "
                f"Avg PnL={avg_pnl:.2f}, Win Rate={win_rate:.2%}, "
                f"Sharpe={sharpe_ratio:.2f}"
            )

            return results

        except Exception as e:
            logger.error(f"Error in evaluation: {e}")
            raise

    def save_checkpoint(self, episode: int) -> None:
        """
        Checkpoint kaydet.

        Args:
            episode: Episode numarası

        Saves to: models/checkpoints/rl_checkpoint_ep{episode}.pkl
        """
        try:
            checkpoint_dir = Path("models/checkpoints")
            checkpoint_dir.mkdir(parents=True, exist_ok=True)

            checkpoint_path = checkpoint_dir / f"rl_checkpoint_ep{episode}.pkl"

            checkpoint_data = {
                'episode': episode,
                'agent_state': {
                    'actor': self.agent.actor.state_dict(),
                    'critic': self.agent.critic.state_dict()
                },
                'training_stats': {
                    'episode_rewards': self.episode_rewards,
                    'episode_lengths': self.episode_lengths,
                    'policy_losses': self.policy_losses,
                    'value_losses': self.value_losses
                },
                'config': self.config
            }

            with open(checkpoint_path, 'wb') as f:
                pickle.dump(checkpoint_data, f)

            logger.info(f"Checkpoint saved: {checkpoint_path}")

        except Exception as e:
            logger.error(f"Error saving checkpoint: {e}")
            raise

    def load_checkpoint(self, episode: int) -> None:
        """
        Checkpoint yükle.

        Args:
            episode: Episode numarası
        """
        try:
            checkpoint_path = Path(f"models/checkpoints/rl_checkpoint_ep{episode}.pkl")

            if not checkpoint_path.exists():
                raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

            with open(checkpoint_path, 'rb') as f:
                checkpoint_data = pickle.load(f)

            self.agent.actor.load_state_dict(checkpoint_data['agent_state']['actor'])
            self.agent.critic.load_state_dict(checkpoint_data['agent_state']['critic'])

            stats = checkpoint_data['training_stats']
            self.episode_rewards = stats['episode_rewards']
            self.episode_lengths = stats['episode_lengths']
            self.policy_losses = stats['policy_losses']
            self.value_losses = stats['value_losses']

            logger.info(f"Checkpoint loaded from episode {episode}")

        except Exception as e:
            logger.error(f"Error loading checkpoint: {e}")
            raise
