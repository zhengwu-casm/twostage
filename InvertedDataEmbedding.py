import torch
import torch.nn as nn

class DataEmbedding_inverted(nn.Module):
    def __init__(self, c_in, d_model, embed_type='fixed', freq='h', dropout=0.1):
        super(DataEmbedding_inverted, self).__init__()
        self.value_embedding = nn.Linear(c_in, d_model)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x, x_mark):
        x_out = x.permute(0, 2, 1)
        # x: [Batch Variate Time]
        if x_mark is None:
            x_out = self.value_embedding(x_out)
        else:
            x_out = self.value_embedding(torch.cat([x_out, x_mark.permute(0, 2, 1)], 1))
        # x: [Batch Variate d_model]
        return self.dropout(x_out)

