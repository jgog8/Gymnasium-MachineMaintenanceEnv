from typing import Any, Dict, Optional, Tuple
import gymnasium as gym
from gymnasium import spaces
import numpy as np


class ContinuousMachineMaintenanceEnv(gym.Env):
    """
    Ambiente Gymnasium contínuo para manutenção baseada em Índice de Saúde (HI):
    - Estado contínuo: HI em [1.0, 5.0] (1.0: Novo -> 5.0: Crítico)
    - Falha terminal: estocástica em qualquer HI, com probabilidade crescente
    - Ações: 0 (Operar) e 1 (Manutenção)
    """

    metadata = {"render_modes": ["human"], "render_fps": 4}

    def __init__(
        self,
        degradation_mean: float = 0.18,
        degradation_std: float = 0.08,
        p_fail_min: float = 0.002,
        p_fail_max: float = 0.95,
        fail_exponent: float = 3.0,
        maintenance_cost: float = 1_000.0,
        failure_penalty: float = 55_000.0,
        max_steps: int = 200,
        render_mode: Optional[str] = None,
    ) -> None:
        super().__init__()

        self.hi_min = 1.0
        self.hi_max = 5.0
        self.max_steps = max_steps
        self.render_mode = render_mode

        # Parâmetros de degradação e risco de falha
        self.degradation_mean = degradation_mean
        self.degradation_std = degradation_std
        self.p_fail_min = p_fail_min
        self.p_fail_max = p_fail_max
        self.fail_exponent = fail_exponent

        # Custos e penalidades
        self.maintenance_cost = maintenance_cost
        self.failure_penalty = failure_penalty
        self.operating_min_reward = 0.0
        self.operating_max_reward = 10.0

        # Espaço de observação contínuo [1.0, 5.0] e ação discreta {0, 1}
        self.observation_space = spaces.Box(
            low=np.array([self.hi_min], dtype=np.float32),
            high=np.array([self.hi_max], dtype=np.float32),
            dtype=np.float32,
        )
        self.action_space = spaces.Discrete(2)  # 0: Operar, 1: Manutenção

        self.health_index: float = self.hi_min
        self.current_step: int = 0
        self.reward: float = 0.0
        self.info: Dict[str, Any] = {}

    def _failure_probability(self, hi: float) -> float:
        """Calcula a probabilidade de falha terminal para qualquer HI em [1.0, 5.0]."""
        norm_hi = (hi - self.hi_min) / (self.hi_max - self.hi_min)
        return float(
            self.p_fail_min
            + (self.p_fail_max - self.p_fail_min) * (norm_hi ** self.fail_exponent)
        )

    def _operating_reward(self, hi: float) -> float:
        """Lucro operativo contínuo: 10.0 em HI=1.0 até 1.0 em HI=5.0."""
        norm_hi = (hi - self.hi_min) / (self.hi_max - self.hi_min)
        return float(self.operating_max_reward - (self.operating_max_reward - self.operating_min_reward) * norm_hi)

    def _get_obs(self) -> np.ndarray:
        return np.array([self.health_index], dtype=np.float32)

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        super().reset(seed=seed)

        if options and "initial_hi" in options:
            self.health_index = float(
                np.clip(options["initial_hi"], self.hi_min, self.hi_max)
            )
        else:
            self.health_index = self.hi_min

        self.current_step = 0
        self.reward = 0.0
        self.info = {
            "step": self.current_step,
            "action": "Início",
            "health_index": self.health_index,
            "fail_prob": self._failure_probability(self.health_index),
            "failed": False,
            "reward": self.reward,
        }

        return self._get_obs(), self.info.copy()

    def step(
        self, action: int
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        assert self.action_space.contains(action), f"Ação inválida: {action}"
        self.current_step += 1

        if action == 1:
            # Manutenção imperfeita: recupera entre 70% e 100% da degradação acumulada
            residual_factor = float(self.np_random.uniform(0.0, 0.3))
            next_hi = self.hi_min + (self.health_index - self.hi_min) * residual_factor
            fail_prob = 0.0
            terminated = False
            reward = -self.maintenance_cost
        else:
            # Operação: testa falha no estado atual e aplica degradação contínua
            fail_prob = self._failure_probability(self.health_index)
            terminated = bool(self.np_random.random() < fail_prob)

            if terminated:
                next_hi = self.hi_max
                reward = -self.failure_penalty
            else:
                degradation = float(
                    max(0.0, self.np_random.normal(self.degradation_mean, self.degradation_std))
                )
                next_hi = float(np.clip(self.health_index + degradation, self.hi_min, self.hi_max))
                reward = self._operating_reward(self.health_index)

        truncated = (not terminated) and (self.current_step >= self.max_steps)

        self.health_index = next_hi
        self.reward = reward
        self.info = {
            "step": self.current_step,
            "action": "Manutenção" if action == 1 else "Operação",
            "health_index": self.health_index,
            "fail_prob": fail_prob,
            "failed": terminated,
            "reward": reward,
        }

        if self.render_mode == "human":
            self.render()

        return self._get_obs(), reward, terminated, truncated, self.info.copy()

    def render(self) -> None:
        status = (
            "FALHA (Terminal)"
            if self.info["failed"]
            else f"HI = {self.health_index:.2f} (p_falha = {self.info['fail_prob']:.1%})"
        )
        print(
            f"Passo {self.current_step:03d} | "
            f"Ação: {self.info['action']}\t | "
            f"Estado: {status} | "
            f"Recompensa: {self.reward:.2f}"
        )