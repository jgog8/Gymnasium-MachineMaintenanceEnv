from typing import Any, Dict, Optional, Tuple
import gymnasium as gym
from gymnasium import spaces
import numpy as np


class ContinuousMachineMaintenanceEnv(gym.Env):
    """
    Ambiente Gymnasium contínuo para manutenção baseada em Índice de Saúde (HI):
    - Estado contínuo: HI em [1.0, 5.0] (1.0: Novo -> 5.0: Crítico)
    - Escala temporal: 1 step = 1 mês (vida útil máxima padrão: 30 anos = 360 meses)
    - Estados terminais: falha estocástica ou fim da vida útil (age_months >= max_steps)
    - Ações: 0 (Operar: +1), 1 (Manut. Leve: -10), 2 (Manut. Pesada: -50)
    """

    metadata = {"render_modes": ["human"], "render_fps": 4}

    def __init__(
        self,
        initial_month: int = 0,
        max_steps: int = 360,
        degradation_mean: float = 0.18,
        degradation_std: float = 0.08,
        maintenance_configs: Optional[Dict[int, Dict[str, Any]]] = None,
        p_fail_min: float = 0.01,
        p_fail_max: float = 0.80,
        fail_exponent: float = 5.0,
        operating_reward: float = 1.0,
        render_mode: Optional[str] = None,
    ) -> None:
        super().__init__()

        if not (0 <= initial_month < max_steps):
            raise ValueError(
                f"initial_month ({initial_month}) deve estar entre 0 e {max_steps - 1}."
            )

        self.hi_min = 1.0
        self.hi_max = 5.0
        self.max_steps = max_steps
        self.age_months: int = self.initial_month
        self.initial_month = initial_month
        self.render_mode = render_mode

        # Parâmetros de degradação e risco de falha
        self.degradation_mean = degradation_mean
        self.degradation_std = degradation_std
        self.p_fail_min = p_fail_min
        self.p_fail_max = p_fail_max
        self.fail_exponent = fail_exponent

        # Recompensa por passo operando sem falha
        self.operating_reward = operating_reward

        # Configuração padrão com 2 tipos de manutenção (ações 1 e 2)
        self.maintenance_configs: Dict[int, Dict[str, Any]] = maintenance_configs or {
            1: {
                "name": "Manut. Leve",
                "residual_mean": 0.45,  # recupera ~55% da degradação
                "residual_std": 0.08,
                "residual_min": 0.25,
                "residual_max": 0.65,
                "cost": 10.0,
            },
            2: {
                "name": "Manut. Pesada",
                "residual_mean": 0.15,  # recupera ~85% da degradação
                "residual_std": 0.05,
                "residual_min": 0.05,
                "residual_max": 0.30,
                "cost": 50.0,
            },
        }

        # Espaço de observação contínuo [1.0, 5.0] e ação discreta {0, 1, ..., N}
        self.observation_space = spaces.Box(
            low=np.array([self.hi_min], dtype=np.float32),
            high=np.array([self.hi_max], dtype=np.float32),
            dtype=np.float32,
        )
        self.action_space = spaces.Discrete(1 + len(self.maintenance_configs))

        self.health_index: float = self.hi_min
        self.age_months: int = self.initial_age_months
        self.current_step: int = 0
        self.reward: float = 0.0
        self.info: Dict[str, Any] = {}

    def _failure_probability(self, hi: float, hi_std: float = 0.15) -> float:
        """Calcula a probabilidade de falha com incerteza na estimativa do HI."""
        noisy_hi = np.clip(self.np_random.normal(hi, hi_std), self.hi_min, self.hi_max)
        norm_hi = (noisy_hi - self.hi_min) / (self.hi_max - self.hi_min)
        return float(
            self.p_fail_min
            + (self.p_fail_max - self.p_fail_min) * (norm_hi ** self.fail_exponent)
        )

    def _get_obs(self) -> np.ndarray:
        return np.array([self.health_index], dtype=np.float32)

    def _execute_action(
        self, action: int
    ) -> Tuple[float, float, bool, float, str]:
        """Executa a ação escolhida e retorna (next_hi, reward, failed, fail_prob, action_name)."""
        if action == 0:
            action_name = "Operação"
            fail_prob = self._failure_probability(self.health_index)
            failed = bool(self.np_random.random() < fail_prob)

            if failed:
                next_hi = self.hi_max
                reward = 0.0
            else:
                degradation = float(
                    max(0.0, self.np_random.normal(self.degradation_mean, self.degradation_std))
                )
                next_hi = float(
                    np.clip(self.health_index + degradation, self.hi_min, self.hi_max)
                )
                reward = self.operating_reward

            return next_hi, reward, failed, fail_prob, action_name

        # Manutenção imperfeita conforme a ação escolhida (1, 2, ...)
        cfg = self.maintenance_configs[action]
        action_name = cfg["name"]
        residual_factor = float(
            np.clip(
                self.np_random.normal(cfg["residual_mean"], cfg["residual_std"]),
                cfg["residual_min"],
                cfg["residual_max"],
            )
        )
        next_hi = self.hi_min + (self.health_index - self.hi_min) * residual_factor
        fail_prob = self.p_fail_min
        failed = False
        reward = -cfg["cost"]

        return next_hi, reward, failed, fail_prob, action_name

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

        if options and "initial_age_months" in options:
            self.age_months = int(
                np.clip(options["initial_age_months"], 0, self.max_steps - 1)
            )
        else:
            self.age_months = self.initial_age_months

        self.current_step = 0
        self.reward = 0.0
        self.info = {
            "step": self.current_step,
            "age_months": self.age_months,
            "action": "Início",
            "health_index": self.health_index,
            "fail_prob": self._failure_probability(self.health_index),
            "failed": False,
            "end_of_life": False,
            "reward": self.reward,
        }

        return self._get_obs(), self.info.copy()

    def step(
        self, action: int
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        assert self.action_space.contains(action), f"Ação inválida: {action}"
        self.current_step += 1
        self.age_months += 1

        next_hi, reward, failed, fail_prob, action_name = self._execute_action(action)
        end_of_life = self.age_months >= self.max_steps
        terminated = failed or end_of_life
        truncated = False

        self.health_index = next_hi
        self.reward = reward
        self.info = {
            "step": self.current_step,
            "age_months": self.age_months,
            "action": action_name,
            "health_index": self.health_index,
            "fail_prob": fail_prob,
            "failed": failed,
            "end_of_life": end_of_life,
            "reward": reward,
        }

        if self.render_mode == "human":
            self.render()

        return self._get_obs(), reward, terminated, truncated, self.info.copy()

    def render(self) -> None:
        if self.info["failed"]:
            status = "FALHA (Terminal)"
        elif self.info["end_of_life"]:
            status = f"FIM DE VIDA ÚTIL (Terminal) | HI = {self.health_index:.2f}"
        else:
            status = f"HI = {self.health_index:.2f} (p_falha = {self.info['fail_prob']:.1%})"

        print(
            f"Passo {self.current_step:03d} | "
            f"Idade: {self.age_months:03d}/{self.max_steps}m | "
            f"Ação: {self.info['action']:<13} | "
            f"Estado: {status} | "
            f"Recompensa: {self.reward:.2f}"
        )