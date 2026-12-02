from gymnasium.utils.env_checker import check_env
from machine_env import ContinuousMachineMaintenanceEnv
from view_env import plot_history

if __name__ == "__main__":
    env = ContinuousMachineMaintenanceEnv(render_mode=None, max_steps=200)
    check_env(env, skip_render_check=True)
    env.render_mode = "human"

    obs, info = env.reset(seed=42)
    total_reward = 0.0
    done = False

    # Histórico para o gráfico (armazenando o escalar do HI)
    steps = [0]
    states = [float(obs[0])]
    maint_steps = []
    maint_states = []
    failed = False

    while not done:
        prev_hi = float(obs[0])
        action = 1 if prev_hi >= 3.5 else 0
        # action = 0
        obs, reward, terminated, truncated, info = env.step(action)

        current_step = info["step"]
        current_hi = float(obs[0])
        steps.append(current_step)
        states.append(current_hi)

        if action == 1:
            # Marca o passo e o HI em que a manutenção foi decidida
            maint_steps.append(current_step - 1)
            maint_states.append(prev_hi)

        total_reward += reward
        failed = terminated
        done = terminated or truncated

    print(f"Episódio encerrado | Recompensa total: {total_reward:.2f}")
    plot_history(steps, states, maint_steps, maint_states, total_reward, failed=failed)