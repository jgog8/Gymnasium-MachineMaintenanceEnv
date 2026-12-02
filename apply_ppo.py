import os
import numpy as np
import torch
from torch.distributions import Categorical
from gymnasium.utils.env_checker import check_env

from enviroment.machine_env import ContinuousMachineMaintenanceEnv
from model.PPO.ppo import ActorCritic
from enviroment.view_env import plot_history


def normalize_obs(obs: np.ndarray, low: np.ndarray, high: np.ndarray) -> np.ndarray:
    """Normaliza a observação para [0.0, 1.0], igual ao ambiente de treino."""
    return (obs - low) / (high - low)


def predict_action(
    model: ActorCritic,
    obs: np.ndarray,
    device: torch.device,
    deterministic: bool = True,
) -> int:
    state_tensor = torch.as_tensor(obs, dtype=torch.float32, device=device)
    with torch.no_grad():
        logits, _ = model(state_tensor)
        if deterministic:
            return int(torch.argmax(logits, dim=-1).item())
        return int(Categorical(logits=logits).sample().item())


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    env = ContinuousMachineMaintenanceEnv(render_mode=None, max_steps=360)
    check_env(env, skip_render_check=True)
    env.render_mode = "human"

    state_dim = env.observation_space.shape[0]
    action_dim = int(env.action_space.n)
    obs_low = env.observation_space.low
    obs_high = env.observation_space.high

    save_dir = "trained_agents"
    model_path = os.path.join(save_dir, "ppo_machine_maintenance.pt")

    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Modelo não encontrado em '{model_path}'. Treine e salve o agente antes de avaliar."
        )

    model = ActorCritic(state_dim, action_dim, hidden_dim=64).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.eval()

    obs, info = env.reset(seed=42)
    total_reward = 0.0
    done = False

    steps = [0]
    states = [float(obs[0])]
    maint_steps = []
    maint_states = []
    maint_actions = []
    failed = False

    while not done:
        hi = float(obs[0])

        # Normaliza o HI antes de passar para a rede (caso tenha treinado com TransformObservation)
        norm_obs = normalize_obs(obs, obs_low, obs_high)
        action = predict_action(model, norm_obs, device, deterministic=True)

        obs, reward, terminated, truncated, info = env.step(action)

        current_step = info["step"]
        current_hi = float(obs[0])
        steps.append(current_step)
        states.append(current_hi)

        if action != 0:
            maint_steps.append(current_step - 1)
            maint_states.append(hi)
            maint_actions.append(action)

        total_reward += reward
        failed = terminated
        done = terminated or truncated

    env.close()

    n_leve = maint_actions.count(1)
    n_pesada = maint_actions.count(2)
    status_final = "FALHA" if failed else "CONCLUÍDO"

    print("-" * 50)
    print(f"Status final:        {status_final}")
    print(f"Passos executados:   {steps[-1]}")
    print(f"Manut. Leve (1):     {n_leve}x")
    print(f"Manut. Pesada (2):   {n_pesada}x")
    print(f"Recompensa total:    {total_reward:.2f}")
    print("-" * 50)

    plot_history(
        steps=steps,
        states=states,
        maint_steps=maint_steps,
        maint_states=maint_states,
        maint_actions=maint_actions,
        total_reward=total_reward,
        failed=failed,
    )
