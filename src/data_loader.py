from pathlib import Path
import pandas as pd
import os

def load_data(base_path=None):
    if not base_path:
        base_path = Path(__file__).resolve().parent.parent / "data"
    else:
        base_path = Path(base_path).resolve()

    users_path = base_path / "users.csv"
    videos_path = base_path / "videos.csv"
    interactions_path = base_path / "interactions.csv"

    # Validate files exist
    for p in [users_path, videos_path, interactions_path]:
        if not p.exists():
            raise FileNotFoundError(f"Missing file: {p}")
            
    users = pd.read_csv(users_path)
    videos = pd.read_csv(videos_path)
    interactions = pd.read_csv(interactions_path)
    return users, videos, interactions

