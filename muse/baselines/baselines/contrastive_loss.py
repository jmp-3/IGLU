import torch
import torch.nn.functional as F
from torch import nn

class TripletLoss(nn.Module):
    def __init__(self, margin=1.0):
        super().__init__()
        self.margin = margin

    def forward(self, anchor, positive, negative):
        """
        Args:
            anchor: The anchor output of the model.
            positive: The positive output of the model.
            negative: The negative output of the model.
        """
        # Compute the Euclidean distance between the anchor-positive and anchor-negative pairs
        pos_distance = F.pairwise_distance(anchor, positive)
        neg_distance = F.pairwise_distance(anchor, negative)
        
        # Compute the triplet loss
        loss = torch.mean(F.relu(pos_distance - neg_distance + self.margin))
        
        return loss