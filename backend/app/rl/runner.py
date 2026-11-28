"""Background DQN training loop with live status — progress while you sleep."""
import base64
import io
import json
import os
import threading
import time
from typing import Optional

import numpy as np
import torch

from .env import CatchEnv, SIZE
from .agent import Agent

SAVE_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "data", "rl")
LATEST = os.path.join(SAVE_DIR, "catch_latest.pt")
BEST = os.path.join(SAVE_DIR, "catch_best.pt")


def frame_to_png_b64(frame: np.ndarray) -> str:
    from PIL import Image
    img = Image.fromarray((frame * 255).astype(np.uint8), mode="L").resize((128, 128), Image.NEAREST)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


class GameRunner:
    def __init__(self):
        self.lock = threading.Lock()
        self.thread: Optional[threading.Thread] = None
        self.stop_requested = False
        self.status = self._idle_status()

    def _idle_status(self):
        return {
            "running": False,
            "env": "catch",
            "episode": 0,
            "targetEpisodes": 0,
            "epsilon": 1.0,
            "avgReward": 0.0,
            "bestAvg": 0.0,
            "totalSteps": 0,
            "recent": [],          # [{episode, reward}]
            "frame": None,         # base64 PNG of current screen
            "modelSaved": os.path.isfile(LATEST),
            "message": "Idle — press Start to begin training.",
        }

    def start(self, episodes: int = 50, lr: float = 1e-3):
        with self.lock:
            if self.status.get("running"):
                return {"ok": False, "message": "Already running."}
            self.stop_requested = False
            self.thread = threading.Thread(target=self._run, args=(int(episodes), float(lr)), daemon=True)
            self.status = {
                **self._idle_status(),
                "running": True,
                "targetEpisodes": int(episodes),
                "message": "Warming up…",
            }
            self.thread.start()
            return {"ok": True}

    def stop(self):
        self.stop_requested = True
        return {"ok": True}

    def get_status(self):
        with self.lock:
            return dict(self.status)

    def _snapshot(self, **kw):
        with self.lock:
            self.status.update(kw)

    def _run(self, episodes: int, lr: float):
        os.makedirs(SAVE_DIR, exist_ok=True)
        env = CatchEnv()
        agent = Agent(lr=lr)
        epsilon = 1.0
        eps_end, eps_decay = 0.05, max(episodes * 0.9, 1)
        recent = []
        total_steps = 0
        best_avg = -1e9

        if os.path.isfile(LATEST):
            try:
                agent.load_state_dict(torch.load(LATEST, map_location="cpu", weights_only=True))
                self._snapshot(message="Resumed from checkpoint catch_latest.pt")
            except Exception:
                self._snapshot(message="Checkpoint unreadable — starting fresh.")

        try:
            for ep in range(1, episodes + 1):
                if self.stop_requested:
                    break
                frame = env.reset()
                ep_reward, ep_steps = 0.0, 0
                while True:
                    action = agent.act(frame, epsilon)
                    next_frame, reward, done, info = env.step(action)
                    agent.buffer.push(frame, action, reward, next_frame, done)
                    agent.learn(64)
                    frame = next_frame
                    ep_reward += reward
                    ep_steps += 1
                    total_steps += 1
                    if done:
                        break

                epsilon = max(eps_end, 1.0 - (1.0 - eps_end) * (ep / eps_decay))
                recent.append({"episode": ep, "reward": round(float(ep_reward), 2)})
                recent = recent[-300:]
                window = [r["reward"] for r in recent[-20:]]
                avg_reward = float(np.mean(window)) if window else 0.0

                torch.save(agent.state_dict(), LATEST)
                improved = avg_reward > best_avg and ep >= 5
                if improved:
                    best_avg = avg_reward
                    torch.save(agent.state_dict(), BEST)

                self._snapshot(
                    episode=ep,
                    epsilon=round(epsilon, 3),
                    avgReward=round(avg_reward, 3),
                    bestAvg=round(best_avg if best_avg > -1e8 else avg_reward, 3),
                    totalSteps=total_steps,
                    recent=list(recent),
                    frame=frame_to_png_b64(frame),
                    modelSaved=True,
                    message=f"Episode {ep}/{episodes} — last reward {ep_reward:+.1f}, avg(20) {avg_reward:+.2f}" + (" — new best! 🏆" if improved else ""),
                )
        except Exception as e:
            self._snapshot(running=False, message=f"Training stopped by error: {e}")
            try:
                torch.save(agent.state_dict(), LATEST)
            except Exception:
                pass
            return

        torch.save(agent.state_dict(), LATEST)
        reason = "stopped by user" if self.stop_requested else "all episodes done"
        self._snapshot(running=False, message=f"Training {reason}. Checkpoint saved to {LATEST}")


RUNNER = GameRunner()
