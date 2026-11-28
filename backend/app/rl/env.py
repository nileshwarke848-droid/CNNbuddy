"""Star Catcher — built-in practice game (32x32 grayscale, tiny CNN-friendly).
One star at a time; paddle slides left/right. Catch = +1, miss = -1.
Episode ends after RESOLVED stars or MAX_STEPS steps."""
import numpy as np

SIZE = 32
RESOLVED = 12
MAX_STEPS = 300


class CatchEnv:
    def __init__(self):
        self.rng = np.random.default_rng(None)
        self.reset()

    def reset(self):
        self.paddle_x = SIZE / 2
        self.resolved = 0
        self.steps = 0
        self.score = 0
        self._spawn_star()
        return self.render()

    def _spawn_star(self):
        self.ball_x = float(self.rng.uniform(3, SIZE - 4))
        self.ball_y = 1.0
        self.ball_vx = float(self.rng.uniform(-0.4, 0.4))
        self.speed = float(self.rng.uniform(0.8, 1.5))

    def step(self, action: int):
        move = (-1.6, 0.0, 1.6)[int(action)]
        self.paddle_x = float(np.clip(self.paddle_x + move, 3.5, SIZE - 4.5))
        self.steps += 1
        self.ball_x = float(np.clip(self.ball_x + self.ball_vx, 0, SIZE - 2))
        self.ball_y += self.speed

        reward = 0.0
        if self.ball_y >= SIZE - 3:
            hit = abs(self.ball_x - self.paddle_x) <= 4.5
            reward = 1.0 if hit else -1.0
            if hit:
                self.score += 1
            self.resolved += 1
            self._spawn_star()

        done = self.resolved >= RESOLVED or self.steps >= MAX_STEPS
        info = {"score": self.score, "resolved": self.resolved}
        return self.render(), reward, done, info

    def render(self) -> np.ndarray:
        frame = np.zeros((SIZE, SIZE), dtype=np.float32)
        px = int(self.paddle_x)
        frame[SIZE - 2:SIZE, max(0, px - 4):min(SIZE, px + 5)] = 1.0
        bx, by = int(self.ball_x), int(self.ball_y)
        if 0 <= by < SIZE and 0 <= bx < SIZE:
            frame[by, bx] = 1.0
        return frame
