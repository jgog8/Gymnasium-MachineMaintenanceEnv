import numpy as np
import matplotlib.pyplot as plt
import gymnasium as gym
from model.PPO.ppo import PPOAgent
from ambiente.machine_env import ContinuousMachineMaintenanceEnv


def make_env():
    """Fábrica do ambiente com wrappers de normalização para estabilidade do PPO."""
    env = ContinuousMachineMaintenanceEnv()

    # Escala a recompensa (ex.: -55000 -> -55.0) para estabilizar o treino do Critic
    env = gym.wrappers.TransformReward(env, lambda r: r / 1000.0)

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
    plt.plot(returns, alpha=0.3, label="Retorno por episódio (escalonado)")

    if len(returns) >= window:
        moving_avg = np.convolve(returns, np.ones(window) / window, mode="valid")
        plt.plot(
            range(window - 1, len(returns)),
            moving_avg,
            linewidth=2,
            label=f"Média móvel ({window} episódios)",
        )

    plt.xlabel("Episódios Concluídos")
    plt.ylabel("Retorno (x 1.000 R$)")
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
    total_reward = 0.0
    maintenances = 0

    print("\n--- Avaliação da Política Treinada ---")
    while not done:
        action = agent.predict(state, deterministic=True)
        if action == 1:
            maintenances += 1

        next_state, reward, terminated, truncated, info = eval_env.step(action)
        done = terminated or truncated
        total_reward += info["reward"]

        if action == 1 or info["failed"]:
            print(
                f"Passo {info['step']:3d} | Ação: {info['action']:10s} | "
                f"HI resultante: {info['health_index']:.2f} | "
                f"Falhou: {info['failed']} | Recompensa: R$ {info['reward']:,.2f}"
            )

        state = next_state

    eval_env.close()
    print("\n--- Resumo do Episódio ---")
    print(f"Passos sobrevividos: {info['step']}")
    print(f"Total de manutenções preventivas: {maintenances}")
    print(f"Retorno financeiro total: R$ {total_reward:,.2f}")


if __name__ == "__main__":
    # 1. Inicializa o agente PPO
    agent = PPOAgent(
        env_fn=make_env,
        num_envs=8,
        num_steps=128,
        ppo_epochs=6,
        mini_batch_size=64,
        gamma=0.99,
        learning_rate=3e-4,
        entropy_beta=0.01,
        seed=42,
    )

    # 2. Treina o agente
    print("Iniciando treinamento no ContinuousMachineMaintenanceEnv...")
    returns = agent.train(total_steps=150_000, log_interval=10)

    # 3. Salva os pesos treinados
    agent.save("ppo_machine_maintenance.pt")
    print("Modelo salvo em 'ppo_machine_maintenance.pt'.")

    # 4. Plota a curva de aprendizado e avalia a política
    plot_learning_curve(returns, window=20)
    evaluate_policy(agent, seed=42)
