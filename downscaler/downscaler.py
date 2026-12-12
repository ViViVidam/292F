import torch


class DownScaler(torch.nn.Module):
    def __init__(self,config,out_dim=768):
        super().__init__()
        self.linear_1 = torch.nn.Linear(config.hidden_size,config.hidden_size)
        self.gelu = torch.nn.GELU()
        if out_dim==None:
            out_dim=768
        self.linear_2 = torch.nn.Linear(config.hidden_size,out_dim)

    def forward(self,embds_a):
        x = self.linear_1(embds_a)
        return self.linear_2(self.gelu(x))
