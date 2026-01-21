import matplotlib.pyplot as plt
import numpy as np
import imageio


def plot_rewards(rewards, window=20, save_path=None):
    """
    Piirtää episodien rewardit ja moving average -käyrän
    """
    rewards = np.array(rewards)

    plt.figure(figsize=(10, 5))
    plt.plot(rewards, label="Episode reward", alpha=0.4)

    if len(rewards) >= window:
        moving_avg = np.convolve(
            rewards, np.ones(window) / window, mode="valid"
        )
        plt.plot(
            range(window - 1, len(rewards)),
            moving_avg,
            label=f"Moving avg ({window})",
            linewidth=2,
        )

    plt.xlabel("Episode")
    plt.ylabel("Reward")
    plt.title("Training rewards")
    plt.legend()
    plt.grid(True)

    if save_path:
        plt.savefig(save_path, bbox_inches="tight")

    plt.show()


def record_episode(env, agent, path="lunarlander.gif", fps=30):
    """
    Tallentaa yhden episodin GIFiksi
    """
    frames = []
    state, _ = env.reset()
    done = False

    while not done:
        frame = env.render()
        frames.append(frame)

        action = agent.select_action(state)
        state, _, terminated, truncated, _ = env.step(action)
        done = terminated or truncated

    imageio.mimsave(path, frames, fps=fps)
