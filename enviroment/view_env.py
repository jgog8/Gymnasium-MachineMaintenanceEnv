import matplotlib.pyplot as plt


def plot_history(
    steps: list[int],
    states: list[float],
    maint_steps: list[int],
    maint_states: list[float],
    maint_actions: list[int],
    total_reward: float,
    failed: bool = False,
) -> None:
    fig, ax = plt.subplots(figsize=(12, 5))

    # Trajetória contínua do Índice de Saúde (HI)
    ax.plot(
        steps,
        states,
        color="navy",
        linewidth=1.6,
        label="Índice de Saúde (HI)",
    )

    # Estilos por tipo de manutenção (ação -> cor, marcador e rótulo)
    maint_styles = {
        1: {"label": "Manut. Leve", "color": "teal", "marker": "o"},
        2: {"label": "Manut. Pesada", "color": "orangered", "marker": "D"},
    }

    # Marcações diferenciadas por tipo de manutenção
    for action_id, style in maint_styles.items():
        m_steps = [s for s, a in zip(maint_steps, maint_actions) if a == action_id]
        m_states = [st for st, a in zip(maint_states, maint_actions) if a == action_id]

        if m_steps:
            ax.scatter(
                m_steps,
                m_states,
                color=style["color"],
                marker=style["marker"],
                s=55,
                zorder=5,
                label=f"{style['label']} ({len(m_steps)}x)",
            )
            for s in m_steps:
                ax.axvline(
                    x=s,
                    color=style["color"],
                    linestyle="--",
                    alpha=0.25,
                    linewidth=1.0,
                )

    # Marcação do ponto de falha terminal, caso ocorra
    if failed:
        ax.scatter(
            [steps[-1]],
            [states[-1]],
            color="crimson",
            marker="X",
            s=110,
            zorder=6,
            label="Falha Terminal",
        )

    # Linha de referência para o limite crítico
    ax.axhline(
        y=5.0,
        color="crimson",
        linestyle=":",
        linewidth=1.2,
        label="Limite Crítico (HI = 5.0)",
    )

    ax.set_title(f"Histórico do Índice de Saúde | Recompensa Total: {total_reward:.2f}")
    ax.set_xlabel("Passo (Step)")
    ax.set_ylabel("Índice de Saúde (HI)")
    ax.set_yticks([1.0, 2.0, 3.0, 4.0, 5.0])
    ax.set_yticklabels(["1.0 (Novo)", "2.0", "3.0", "4.0", "5.0 (Crítico)"])
    ax.set_xlim(0, max(steps))
    ax.set_ylim(0.8, 5.2)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="upper right")

    plt.tight_layout()
    plt.show()