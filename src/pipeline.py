import torch
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from data_loader import load_data
from retrieval_two_tower import TwoTowerModel, loss_fn
from ranker import Ranker
from pathlib import Path
from utils import make_id_maps, sample_negatives

def main():
    print("Starting recommendation pipeline...\n")
    users, videos, interactions = load_data()
    data_path = Path(__file__).resolve().parent.parent / "data"
    print(f"Data path: {data_path}\n")
    
    print(f"Loaded {len(users)} users, {len(videos)} videos, and {len(interactions)} interactions\n")
    user2idx, _ = make_id_maps(users, "user_id")
    vid2idx, _ = make_id_maps(videos, "video_id")

    num_users, num_videos = len(user2idx), len(vid2idx)

    u_ids = torch.tensor(interactions["user_id"].map(user2idx).values)
    v_ids = torch.tensor(interactions["video_id"].map(vid2idx).values)

    neg_u, neg_v = sample_negatives(num_users, num_videos, size=len(u_ids))
    neg_u = torch.tensor(neg_u)
    neg_v = torch.tensor(neg_v)

    # Train simple two-tower retrieval
    model = TwoTowerModel(num_users, num_videos)
    opt = torch.optim.Adam(model.parameters(), lr=0.01)

    for epoch in range(100):
        pos_s, neg_s = model(u_ids, v_ids, neg_v)
        loss = loss_fn(pos_s, neg_s)
        opt.zero_grad()
        loss.backward()
        opt.step()
    print("Retrieval training done!")

    # Retrieve candidates for a test user
    user_vecs = model.user_emb.weight.detach()
    video_vecs = model.video_emb.weight.detach()

    test_user = 1
    u_vec = user_vecs[user2idx[test_user]]
    scores = (video_vecs @ u_vec)
    top_k = torch.topk(scores, k=3)
    print("\nTop 3 candidate video IDs for user", test_user)
    for idx in top_k.indices:
        print("-", list(vid2idx.keys())[list(vid2idx.values()).index(idx.item())])

    # Simple ranking model
    ranker = Ranker(num_features=3)
    print("\nRanking model initialized (placeholder).")

if __name__ == "__main__":
    main()
import torch
import numpy as np
from sklearn.preprocessing import LabelEncoder
from data_loader import load_data
from retrieval_two_tower import TwoTowerModel, loss_fn
from ranker import Ranker
from utils import make_id_maps, sample_negatives

def main():
    users, videos, interactions = load_data()
    user2idx, _ = make_id_maps(users, "user_id")
    vid2idx, _ = make_id_maps(videos, "video_id")

    num_users, num_videos = len(user2idx), len(vid2idx)

    u_ids = torch.tensor(interactions["user_id"].map(user2idx).values)
    v_ids = torch.tensor(interactions["video_id"].map(vid2idx).values)

    neg_u, neg_v = sample_negatives(num_users, num_videos, size=len(u_ids))
    neg_u = torch.tensor(neg_u)
    neg_v = torch.tensor(neg_v)

    # Train simple two-tower retrieval
    model = TwoTowerModel(num_users, num_videos)
    opt = torch.optim.Adam(model.parameters(), lr=0.01)

    for epoch in range(100):
        pos_s, neg_s = model(u_ids, v_ids, neg_v)
        loss = loss_fn(pos_s, neg_s)
        opt.zero_grad()
        loss.backward()
        opt.step()
    print("Retrieval training done!")

    # Retrieve candidates for a test user
    user_vecs = model.user_emb.weight.detach()
    video_vecs = model.video_emb.weight.detach()

    test_user = 1
    u_vec = user_vecs[user2idx[test_user]]
    scores = (video_vecs @ u_vec)
    top_k = torch.topk(scores, k=3)
    print("\nTop 3 candidate video IDs for user", test_user)
    for idx in top_k.indices:
        print("-", list(vid2idx.keys())[list(vid2idx.values()).index(idx.item())])

    # Simple ranking model
    ranker = Ranker(num_features=3)
    print("\nRanking model initialized (placeholder).")

if __name__ == "__main__":
    main()
