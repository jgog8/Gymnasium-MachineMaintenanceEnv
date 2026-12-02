import os

import numpy as np
import matplotlib.pyplot as plt
import gymnasium as gym
from model.PPO.ppo import PPOAgent
from enviroment.machine_env import ContinuousMachineMaintenanceEnv


def make_env():
    """Fábrica do ambiente com normalização e shaping para estabilidade do PPO."""
    env = ContinuousMachineMaintenanceEnv(max_steps=360)

    assert isinstance(env.action_space, gym.spaces.Discrete) and env.action_space.n == 3, (
        f"Esperado Discrete(3), mas o ambiente retornou {env.action_space}"
    )

    env = gym.wrappers.TransformReward(env, lambda r: r / 100.0)

    # Normaliza a observação (HI de [1.0, 5.0] -> [0.0, 1.0])
    low = env.observation_space.low
    high = env.observation_space.high
    env = gym.wrappers.TransformObservation(
        env,
        lambda obs: (obs - low) / (high - low),
        observation_space=gym.spaces.Box(
            low=0.0,
            high=1.0,
            shape=env.observation_space.shape,
            dtype=np.float32,
        ),
    )
    return env


def plot_learning_curve(returns: list, window: int = 20, save_path: str = "curva_aprendizado.png"):
    """Plota e salva a curva de retorno por episódio."""
    plt.figure(figsize=(10, 5))
    plt.plot(returns, alpha=0.3, label="Retorno por episódio (shaped / 100)")

    if len(returns) >= window:
        moving_avg = np.convolve(returns, np.ones(window) / window, mode="valid")
        plt.plot(
            range(window - 1, len(returns)),
            moving_avg,
            linewidth=2,
            label=f"Média móvel ({window} episódios)",
        )

    plt.xlabel("Episódios Concluídos")
    plt.ylabel("Retorno Escalonado (÷ 100)")
    plt.title("Curva de Aprendizado - PPO (ContinuousMachineMaintenanceEnv)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.show()


def evaluate_policy(agent: PPOAgent, seed: int = 42):
    """Roda 1 episódio completo com a política treinada e imprime as decisões."""
    eval_env = make_env()
    state, info = eval_env.reset(seed=seed)

    done = False
    total_real_reward = 0.0
    action_counts = {0: 0, 1: 0, 2: 0}

    print("\n--- Avaliação da Política Treinada ---")
    while not done:
        action = int(agent.predict(state, deterministic=True))
        action_counts[action] += 1

        next_state, _, terminated, truncated, info = eval_env.step(action)
        done = terminated or truncated
        total_real_reward += info["reward"]  # Recompensa original do ambiente (+1, -50, -200)

        if action in (1, 2) or info["failed"] or info["end_of_life"]:
            print(
                f"Passo {info['step']:3d} | Idade: {info['age_months']:3d}/360m | "
                f"Ação ({action}): {str(info['action']):13s} | "
                f"HI: {info['health_index']:.2f} | "
                f"Falhou: {info['failed']} | Recompensa: {info['reward']:7.2f}"
            )

        state = next_state

    eval_env.close()
    status = "FIM DE VIDA ÚTIL" if info.get("end_of_life") else "FALHA"
    print("\n--- Resumo do Episódio ---")
    print(f"Status final: {status}")
    print(f"Passos sobrevividos: {info['step']}/360")
    print(f"Operação (0): {action_counts[0]}x | Manut. Leve (1): {action_counts[1]}x | Manut. Pesada (2): {action_counts[2]}x")
    print(f"Retorno real total (ambiente): {total_real_reward:,.2f}")


if __name__ == "__main__":
    # 1. Inicializa o agente PPO ajustado para horizonte longo (360 passos)
    agent = PPOAgent(
        env_fn=make_env,
        num_envs=8,
        num_steps=256,        # Aumentado de 128 -> 256 para capturar melhor o horizonte de 360 meses
        ppo_epochs=6,
        mini_batch_size=64,
        gamma=0.995,          # Aumentado de 0.99 -> 0.995 para valorizar a sobrevivência a longo prazo
        learning_rate=3e-4,
        entropy_beta=0.01,
        seed=42,
    )

    # 2. Treina o agente
    print("Iniciando treinamento no ContinuousMachineMaintenanceEnv...")
    returns = agent.train(total_steps=300_000, log_interval=10)

    # 3. Salva os pesos treinados
    save_dir = "trained_agents"
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, "ppo_machine_maintenance.pt")

    agent.save(save_path)
    print(f"Modelo salvo em '{save_path}'.")

    # 4. Plota a curva de aprendizado e avalia a política
    plot_learning_curve(returns, window=20)
    evaluate_policy(agent, seed=42)