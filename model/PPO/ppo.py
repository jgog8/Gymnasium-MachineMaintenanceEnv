import os
import random
from typing import Callable, List, Optional, Tuple
import numpy as np
import gymnasium as gym
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical


class ActorCritic(nn.Module):
    """Rede Actor-Critic compartilhada para espaços de ação discretos."""

    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 64):
        super().__init__()
        self.actor = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
        )
        self.critic = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        logits = self.actor(state)
        value = self.critic(state).squeeze(-1)
        return logits, value


class PPOAgent:
    """Implementação genérica de PPO para ambientes Gymnasium (Box + Discrete)."""

    def __init__(
        self,
        env_fn: Callable[[], gym.Env],
        num_envs: int = 8,
        num_steps: int = 360,
        ppo_epochs: int = 6,
        mini_batch_size: int = 64,
        gamma: float = 0.99,
        clip_epsilon: float = 0.2,
        learning_rate: float = 3e-4,
        entropy_beta: float = 0.01,
        max_grad_norm: float = 0.5,
        hidden_dim: int = 64,
        seed: int = 42,
        device: Optional[str] = None,
    ):
        self.num_envs = num_envs
        self.num_steps = num_steps
        self.ppo_epochs = ppo_epochs
        self.mini_batch_size = mini_batch_size
        self.gamma = gamma
        self.clip_epsilon = clip_epsilon
        self.entropy_beta = entropy_beta
        self.max_grad_norm = max_grad_norm
        self.seed = seed
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

        self._set_seed(seed)

        def _make_seeded_env(env_seed: int):
            def _thunk():
                env = env_fn()
                env.action_space.seed(env_seed)
                return env
            return _thunk

        self.envs = gym.vector.SyncVectorEnv([_make_seeded_env(seed + i) for i in range(num_envs)])

        assert isinstance(self.envs.single_observation_space, gym.spaces.Box), (
            "Este PPO espera observation_space do tipo Box."
        )
        assert isinstance(self.envs.single_action_space, gym.spaces.Discrete), (
            "Este PPO espera action_space do tipo Discrete."
        )

        self.state_dim = self.envs.single_observation_space.shape[0]
        self.action_dim = int(self.envs.single_action_space.n)

        self.model = ActorCritic(self.state_dim, self.action_dim, hidden_dim).to(self.device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)

    def _set_seed(self, seed: int) -> None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

    def train(self, total_steps: int = 100_000, log_interval: int = 5) -> List[float]:
        """Treina o agente e retorna a lista de retornos de cada episódio concluído."""
        self.model.train()
        episode_rewards = np.zeros(self.num_envs, dtype=np.float32)
        completed_returns: List[float] = []

        states, _ = self.envs.reset(seed=self.seed)
        num_updates = total_steps // (self.num_envs * self.num_steps)

        for update in range(1, num_updates + 1):
            obs_list, actions_list, logprobs_list = [], [], []
            rewards_list, dones_list, values_list = [], [], []

            for _ in range(self.num_steps):
                state_tensor = torch.tensor(states, dtype=torch.float32, device=self.device)

                with torch.no_grad():
                    logits, values = self.model(state_tensor)
                    dist = Categorical(logits=logits)
                    actions = dist.sample()
                    log_probs = dist.log_prob(actions)

                next_states, rewards, terminateds, truncateds, _ = self.envs.step(
                    actions.cpu().numpy()
                )
                dones = terminateds | truncateds

                obs_list.append(state_tensor)
                actions_list.append(actions)
                logprobs_list.append(log_probs)
                rewards_list.append(torch.tensor(rewards, dtype=torch.float32, device=self.device))
                dones_list.append(torch.tensor(dones, dtype=torch.float32, device=self.device))
                values_list.append(values)

                episode_rewards += rewards
                for i, done in enumerate(dones):
                    if done:
                        completed_returns.append(float(episode_rewards[i]))
                        episode_rewards[i] = 0.0

                states = next_states

            with torch.no_grad():
                next_state_tensor = torch.tensor(next_states, dtype=torch.float32, device=self.device)
                _, next_values = self.model(next_state_tensor)

            obs_tensor = torch.stack(obs_list)
            actions_tensor = torch.stack(actions_list)
            logprobs_tensor = torch.stack(logprobs_list)
            rewards_tensor = torch.stack(rewards_list)
            dones_tensor = torch.stack(dones_list)
            values_tensor = torch.stack(values_list)

            returns_tensor = torch.zeros_like(rewards_tensor)
            G = next_values
            for t in reversed(range(self.num_steps)):
                non_terminal = 1.0 - dones_tensor[t]
                G = rewards_tensor[t] + self.gamma * G * non_terminal
                returns_tensor[t] = G

            advantages = returns_tensor - values_tensor

            b_obs = obs_tensor.reshape(-1, self.state_dim)
            b_actions = actions_tensor.reshape(-1)
            b_logprobs = logprobs_tensor.reshape(-1)
            b_advantages = advantages.reshape(-1)
            b_returns = returns_tensor.reshape(-1)

            b_advantages = (b_advantages - b_advantages.mean()) / (b_advantages.std() + 1e-8)

            batch_size = b_obs.size(0)
            indices = np.arange(batch_size)

            for _ in range(self.ppo_epochs):
                np.random.shuffle(indices)

                for start in range(0, batch_size, self.mini_batch_size):
                    mb_idx = indices[start : start + self.mini_batch_size]

                    logits, new_values = self.model(b_obs[mb_idx])
                    dist = Categorical(logits=logits)
                    new_logprobs = dist.log_prob(b_actions[mb_idx])
                    entropy = dist.entropy().mean()

                    ratios = torch.exp(new_logprobs - b_logprobs[mb_idx])
                    surr1 = ratios * b_advantages[mb_idx]
                    surr2 = (
                        torch.clamp(ratios, 1.0 - self.clip_epsilon, 1.0 + self.clip_epsilon)
                        * b_advantages[mb_idx]
                    )
                    policy_loss = -torch.min(surr1, surr2).mean()
                    value_loss = nn.functional.mse_loss(new_values, b_returns[mb_idx])
                    entropy_loss = -self.entropy_beta * entropy

                    total_loss = policy_loss + 0.5 * value_loss + entropy_loss

                    self.optimizer.zero_grad()
                    total_loss.backward()
                    nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                    self.optimizer.step()

            current_timesteps = update * self.num_envs * self.num_steps
            if update % log_interval == 0 and completed_returns:
                avg_return = np.mean(completed_returns[-100:])
                print(
                    f"Step {current_timesteps:6d} / {total_steps} | "
                    f"Retorno Médio (últimos 100 ep.): {avg_return:8.2f}"
                )

        self.envs.close()
        return completed_returns

    def predict(self, state: np.ndarray, deterministic: bool = True) -> int:
        """Retorna a ação escolhida pela política para uma observação."""
        self.model.eval()
        state_tensor = torch.tensor(state, dtype=torch.float32, device=self.device)
        with torch.no_grad():
            logits, _ = self.model(state_tensor)
            if deterministic:
                return int(torch.argmax(logits, dim=-1).item())
            return int(Categorical(logits=logits).sample().item())

    def save(self, path: str) -> None:
        dir_name = os.path.dirname(path)
        if dir_name:
            os.makedirs(dir_name, exist_ok=True)
        torch.save(self.model.state_dict(), path)

    def load(self, path: str) -> None:
        self.model.load_state_dict(
            torch.load(path, map_location=self.device, weights_only=True)
        )
        self.model.eval()