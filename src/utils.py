import numpy as np
import torch

def make_id_maps(df, col):
    unique = df[col].unique()
    id2idx = {i: idx for idx, i in enumerate(unique)}
    idx2id = {idx: i for i, idx in id2idx.items()}
    return id2idx, idx2id

def sample_negatives(num_users, num_videos, size=10):
    neg_u = np.random.randint(0, num_users, size)
    neg_v = np.random.randint(0, num_videos, size)
    return neg_u, neg_v
