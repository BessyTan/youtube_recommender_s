import torch
import torch.nn as nn
import torch.nn.functional as F

class TwoTowerModel(nn.Module):
    def __init__(self, num_users, num_videos, emb_dim=32):
        super().__init__()
        self.user_emb = nn.Embedding(num_users, emb_dim)
        self.video_emb = nn.Embedding(num_videos, emb_dim)

    def forward(self, user_ids, pos_video_ids, neg_video_ids):
        u = F.normalize(self.user_emb(user_ids), dim=-1)
        v_pos = F.normalize(self.video_emb(pos_video_ids), dim=-1)
        v_neg = F.normalize(self.video_emb(neg_video_ids), dim=-1)
        pos_score = (u * v_pos).sum(dim=-1)
        neg_score = (u * v_neg).sum(dim=-1)
        return pos_score, neg_score

def loss_fn(pos_score, neg_score):
    return -torch.log(torch.sigmoid(pos_score - neg_score)).mean()
