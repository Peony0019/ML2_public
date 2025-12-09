"""Simple replay buffer logger to record (s,a,r,s') tuples to CSV."""
import pandas as pd
import os


class ReplayBuffer:
    def __init__(self, path: str):
        self.path = path
        self.rows = []
        os.makedirs(os.path.dirname(path), exist_ok=True)

    def add(self, state: dict, action: dict, reward: float, next_state: dict):
        row = {'state': str(state), 'action': str(action), 'reward': float(reward), 'next_state': str(next_state)}
        self.rows.append(row)

    def save(self):
        if not self.rows:
            return
        df = pd.DataFrame(self.rows)
        if os.path.exists(self.path):
            df.to_csv(self.path, mode='a', header=False, index=False)
        else:
            df.to_csv(self.path, index=False)
