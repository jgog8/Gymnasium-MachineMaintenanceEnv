from gymnasium.utils.env_checker import check_env
from enviroment.machine_env import ContinuousMachineMaintenanceEnv
from enviroment.view_env import plot_history

if __name__ == "__main__":
    env = ContinuousMachineMaintenanceEnv(render_mode=None, max_steps=360)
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
    maint_actions = []
    failed = False

    while not done:

        # Threshold Policy: Decisão de ação baseada no valor do HI
        hi = float(obs[0])
        if hi >= 3.75:
            action = 1 if env.np_random.random() < 0.7 else 2
        else:
            action = 0

        # Observa ambiente
        obs, reward, terminated, truncated, info = env.step(action)

        current_step = info["step"]
        current_hi = float(obs[0])
        steps.append(current_step)
        states.append(current_hi)

        if action != 0:
            # Marca o passo, o HI e o tipo de manutenção decidida
            maint_steps.append(current_step - 1)
            maint_states.append(hi)
            maint_actions.append(action)

        total_reward += reward
        failed = terminated
        done = terminated or truncated

    print(f"Episódio encerrado | Recompensa total: {total_reward:.2f}")
    plot_history(
        steps,
        states,
        maint_steps,
        maint_states,
        maint_actions,
        total_reward,
        failed=failed,
    )