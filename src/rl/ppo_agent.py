"""PPO Agent implementasyonu"""

import logging
import pickle
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

logger = logging.getLogger(__name__)


class ActorNetwork(nn.Module):
    """Policy network"""

    def __init__(self, obs_dim: int, action_dim: int, hidden_sizes: List[int]):
        super().__init__()

        layers = []
        input_dim = obs_dim

        for hidden_dim in hidden_sizes:
            layers.append(nn.Linear(input_dim, hidden_dim))
            layers.append(nn.ReLU())
            input_dim = hidden_dim

        layers.append(nn.Linear(input_dim, action_dim))
        layers.append(nn.Softmax(dim=-1))

        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


class CriticNetwork(nn.Module):
    """Value network"""

    def __init__(self, obs_dim: int, hidden_sizes: List[int]):
        super().__init__()

        layers = []
        input_dim = obs_dim

        for hidden_dim in hidden_sizes:
            layers.append(nn.Linear(input_dim, hidden_dim))
            layers.append(nn.ReLU())
            input_dim = hidden_dim

        layers.append(nn.Linear(input_dim, 1))

        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


class PPOAgent:
    """
    Basitleştirilmiş ama çalışır PPO implementasyonu.

    Bileşenler:
    - Actor network (policy)
    - Critic network (value function)
    - Advantage estimation
    - Clipped objective
    """

    def __init__(
        self,
        obs_dim: int,
        action_dim: int = 3,
        hidden_sizes: List[int] = [128, 64],
        lr: float = 3e-4,
        gamma: float = 0.99,
        clip_ratio: float = 0.2,
        seed: int = 42
    ):
        """
        Args:
            obs_dim: Observation boyutu
            action_dim: Action space boyutu (3: HOLD/BUY/SELL)
            hidden_sizes: Hidden layer boyutları
            lr: Learning rate
            gamma: Discount factor
            clip_ratio: PPO clip oranı
            seed: Rastgelelik seed
        """
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.hidden_sizes = hidden_sizes
        self.lr = lr
        self.gamma = gamma
        self.clip_ratio = clip_ratio
        self.seed = seed

        torch.manual_seed(seed)
        np.random.seed(seed)

        self.actor = ActorNetwork(obs_dim, action_dim, hidden_sizes)
        self.critic = CriticNetwork(obs_dim, hidden_sizes)

        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=lr)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=lr)

        logger.info(
            f"PPOAgent initialized: obs_dim={obs_dim}, "
            f"action_dim={action_dim}, hidden={hidden_sizes}"
        )

    def select_action(
        self,
        obs: np.ndarray,
        deterministic: bool = False
    ) -> Tuple[int, float, float]:
        """
        Action seç.

        Args:
            obs: Observation
            deterministic: Eğitimde False, inference'da True

        Returns:
            (action, log_prob, value)
        """
        with torch.no_grad():
            obs_tensor = torch.FloatTensor(obs).unsqueeze(0)

            action_probs = self.actor(obs_tensor)
            value = self.critic(obs_tensor)

            if deterministic:
                action = torch.argmax(action_probs, dim=-1).item()
            else:
                action_dist = torch.distributions.Categorical(action_probs)
                action = action_dist.sample().item()

            log_prob = torch.log(action_probs[0, action] + 1e-10).item()
            value = value.item()

        return action, log_prob, value

    def update(
        self,
        trajectories: Dict[str, List],
        epochs: int = 10
    ) -> Dict[str, float]:
        """
        PPO update.

        Args:
            trajectories: {
                'obs': List[np.ndarray],
                'actions': List[int],
                'rewards': List[float],
                'values': List[float],
                'log_probs': List[float]
            }
            epochs: PPO update epoch sayısı

        Returns:
            {
                'policy_loss': float,
                'value_loss': float,
                'total_loss': float
            }
        """
        try:
            obs = np.array(trajectories['obs'])
            actions = np.array(trajectories['actions'])
            old_log_probs = np.array(trajectories['log_probs'])
            rewards = trajectories['rewards']
            values = trajectories['values']
            dones = trajectories.get('dones', [False] * len(rewards))

            advantages, returns = self.compute_advantages(rewards, values, dones)

            obs_tensor = torch.FloatTensor(obs)
            actions_tensor = torch.LongTensor(actions)
            old_log_probs_tensor = torch.FloatTensor(old_log_probs)
            advantages_tensor = torch.FloatTensor(advantages)
            returns_tensor = torch.FloatTensor(returns)

            total_policy_loss = 0.0
            total_value_loss = 0.0

            for epoch in range(epochs):
                action_probs = self.actor(obs_tensor)
                action_dist = torch.distributions.Categorical(action_probs)
                new_log_probs = action_dist.log_prob(actions_tensor)

                ratio = torch.exp(new_log_probs - old_log_probs_tensor)

                clipped_ratio = torch.clamp(
                    ratio,
                    1 - self.clip_ratio,
                    1 + self.clip_ratio
                )

                policy_loss = -torch.min(
                    ratio * advantages_tensor,
                    clipped_ratio * advantages_tensor
                ).mean()

                self.actor_optimizer.zero_grad()
                policy_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 0.5)
                self.actor_optimizer.step()

                values_pred = self.critic(obs_tensor).squeeze()
                value_loss = ((values_pred - returns_tensor) ** 2).mean()

                self.critic_optimizer.zero_grad()
                value_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 0.5)
                self.critic_optimizer.step()

                total_policy_loss += policy_loss.item()
                total_value_loss += value_loss.item()

            avg_policy_loss = total_policy_loss / epochs
            avg_value_loss = total_value_loss / epochs

            return {
                'policy_loss': avg_policy_loss,
                'value_loss': avg_value_loss,
                'total_loss': avg_policy_loss + avg_value_loss
            }

        except Exception as e:
            logger.error(f"Error in PPO update: {e}")
            raise

    def compute_advantages(
        self,
        rewards: List[float],
        values: List[float],
        dones: List[bool]
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Advantage ve return hesapla (basit TD yöntemi).

        Args:
            rewards: Reward listesi
            values: Value listesi
            dones: Episode bitişleri

        Returns:
            (advantages, returns)
        """
        advantages = []
        returns = []

        running_return = 0.0

        for t in reversed(range(len(rewards))):
            if dones[t]:
                running_return = 0.0

            running_return = rewards[t] + self.gamma * running_return
            returns.insert(0, running_return)

        returns = np.array(returns)
        values = np.array(values)

        advantages = returns - values

        if len(advantages) > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        return advantages, returns

    def save(self, path: str = "models/ppo_agent_checkpoint.zip") -> None:
        """
        Agent kaydet.

        Args:
            path: Kayıt yolu
        """
        try:
            Path(path).parent.mkdir(parents=True, exist_ok=True)

            checkpoint = {
                'actor_state_dict': self.actor.state_dict(),
                'critic_state_dict': self.critic.state_dict(),
                'actor_optimizer_state_dict': self.actor_optimizer.state_dict(),
                'critic_optimizer_state_dict': self.critic_optimizer.state_dict(),
                'config': {
                    'obs_dim': self.obs_dim,
                    'action_dim': self.action_dim,
                    'hidden_sizes': self.hidden_sizes,
                    'lr': self.lr,
                    'gamma': self.gamma,
                    'clip_ratio': self.clip_ratio,
                    'seed': self.seed
                }
            }

            torch.save(checkpoint, path)
            logger.info(f"PPOAgent saved to {path}")

        except Exception as e:
            logger.error(f"Error saving agent: {e}")
            raise

    def load(self, path: str = "models/ppo_agent_checkpoint.zip") -> None:
        """
        Agent yükle.

        Args:
            path: Yükleme yolu
        """
        try:
            checkpoint = torch.load(path)

            self.actor.load_state_dict(checkpoint['actor_state_dict'])
            self.critic.load_state_dict(checkpoint['critic_state_dict'])
            self.actor_optimizer.load_state_dict(checkpoint['actor_optimizer_state_dict'])
            self.critic_optimizer.load_state_dict(checkpoint['critic_optimizer_state_dict'])

            config = checkpoint['config']
            self.obs_dim = config['obs_dim']
            self.action_dim = config['action_dim']
            self.hidden_sizes = config['hidden_sizes']
            self.lr = config['lr']
            self.gamma = config['gamma']
            self.clip_ratio = config['clip_ratio']
            self.seed = config['seed']

            logger.info(f"PPOAgent loaded from {path}")

        except Exception as e:
            logger.error(f"Error loading agent: {e}")
            raise
