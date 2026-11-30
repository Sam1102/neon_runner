"""Entraîner l'IA (stable-baselines3). DQN par défaut, PPO en option.

    python train.py --steps 3000000            # DQN
    python train.py --algo ppo --steps 3000000

Pourquoi DQN ? Dans ce jeu, tout se joue sur quelques décisions rares et très précises
(sauter dans une fenêtre de 2 à 6 décisions). DQN réutilise ses expériences passées
(replay buffer) et apprend bien mieux que PPO ici : 53 % contre 14 % de progression
à budget égal lors de nos tests.
Suivi en direct :  tensorboard --logdir runs
"""
import argparse
import numpy as np
from stable_baselines3 import PPO, DQN
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback

from env import NeonRunnerEnv


def evaluate(model, seeds=range(1000, 1020), difficulty=1.0):
    """Joue des niveaux jamais vus pendant l'entraînement."""
    progresses, wins = [], 0
    for sd in seeds:
        env = NeonRunnerEnv(difficulty=difficulty, fixed_seed=sd)
        obs, _ = env.reset()
        done = False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, done, _, info = env.step(action)
        progresses.append(info["progress"])
        wins += info["won"]
    return float(np.mean(progresses)), wins / len(seeds)


class EvalCallback(BaseCallback):
    def __init__(self, every=100_000):
        super().__init__()
        self.every, self.next = every, every
        self.best = -1.0

    def _on_step(self):
        if self.num_timesteps >= self.next:
            self.next += self.every
            prog, win = evaluate(self.model)
            self.logger.record("eval/progress", prog)
            self.logger.record("eval/win_rate", win)
            print(f"[{self.num_timesteps:>9}] niveaux inédits : progression moy. {prog*100:5.1f}%  "
                  f"réussite {win*100:5.1f}%", flush=True)
            if prog > self.best:
                self.best = prog
                self.model.save("models/best")
        return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", choices=["dqn", "ppo"], default="dqn")
    ap.add_argument("--steps", type=int, default=3_000_000)
    ap.add_argument("--envs", type=int, default=8)
    ap.add_argument("--resume", type=str, default=None)
    args = ap.parse_args()

    Algo = DQN if args.algo == "dqn" else PPO
    if args.algo == "dqn":
        venv = make_vec_env(NeonRunnerEnv, n_envs=4)
    else:
        venv = make_vec_env(NeonRunnerEnv, n_envs=args.envs, vec_env_cls=SubprocVecEnv)
    if args.resume:
        model = Algo.load(args.resume, env=venv)
    elif args.algo == "dqn":
        model = DQN("MlpPolicy", venv, learning_rate=5e-4, buffer_size=500_000,
                    learning_starts=10_000, batch_size=256, gamma=0.99, train_freq=4,
                    gradient_steps=1, target_update_interval=4_000,
                    exploration_fraction=0.2, exploration_final_eps=0.02,
                    policy_kwargs=dict(net_arch=[256, 256]), verbose=0,
                    tensorboard_log="runs", device="cpu")
    else:
        model = PPO("MlpPolicy", venv, n_steps=1024, batch_size=1024, n_epochs=6,
                    learning_rate=3e-4, gamma=0.995, gae_lambda=0.95, ent_coef=0.01,
                    policy_kwargs=dict(net_arch=[128, 128]), verbose=0,
                    tensorboard_log="runs", device="cpu")
    model.learn(args.steps, callback=[EvalCallback(),
                                      CheckpointCallback(max(1, 250_000 // venv.num_envs),
                                                         "models", name_prefix="ckpt")],
                reset_num_timesteps=not args.resume)
    model.save("models/final")
    print("Modèle sauvegardé dans models/final.zip et models/best.zip")


if __name__ == "__main__":
    main()
