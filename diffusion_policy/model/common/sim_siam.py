import torch
import torch.nn as nn



class SimSiam(nn.Module):
    def __init__(
        self,
        input_dim,
        pred_dim,
        obs_dim,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.pred_dim = pred_dim
        self.obs_dim = obs_dim

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, input_dim * 4),
            nn.ReLU(),
            nn.Linear(input_dim * 4, pred_dim),
        )

        self.predictor = nn.Sequential(
            nn.Linear(pred_dim, input_dim * 4),
            nn.ReLU(),
            nn.Linear(input_dim * 4, pred_dim),
        )

        self.transition = nn.Sequential(
            nn.Linear(obs_dim + input_dim, 4 * obs_dim),
            nn.ReLU(),
            nn.Linear(4 * obs_dim, obs_dim)
        )

        self.controller = nn.Sequential(
            nn.Linear(obs_dim, 4 * obs_dim),
            nn.ReLU(),
            nn.Linear(4 * obs_dim, input_dim)
        )


    def forward(self, o, x, x_next):
        """
            o: (B, Do)
            x, x_next: (B, Da)
        """
        trans = torch.cat([o, x], dim=-1)
        o_hat = self.transition(trans)
        x_next_hat = self.controller(o_hat)

        x1 = x_next_hat
        x2 = x_next

        z1 = self.encoder(x1)
        z2 = self.encoder(x2)

        p1 = self.predictor(z1)
        p2 = self.predictor(z2)

        return p1, p2, z1.detach(), z2.detach()



class SimaSiamLoss:
    def __init__(self, simsiam_model: SimSiam):
        self.model = simsiam_model
        # frozen parameters
        for param in self.model.parameters():
            param.requires_grad = False

        self.model.eval()

        self.criterion = nn.CosineSimilarity(dim=1)

    def __call__(self, o, x, x_next):
        """
            o: (B, Do)
            x, x_next: (B, Da)
        """
        
        p1, p2, z1, z2 = self.model(o, x, x_next)

        loss = -(self.criterion(p1, z2).mean() + self.criterion(p2, z1).mean()) * 0.5

        return loss