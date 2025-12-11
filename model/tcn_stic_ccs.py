import torch
import torch.nn as nn

class TCN_STIC_CCS(nn.Module):
    def __init__(self, seq_len=10, hidden_dim=16, head_dim1 = 32, head_dim2 = 16, dropout=0.2, static_dim=6):
        super().__init__()
        self.seq_len = seq_len
        self.hidden_dim = hidden_dim

        # 障碍物速度编码器
        self.obs_encoder = nn.Sequential(
            nn.Conv1d(1, hidden_dim, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1), # [B, hidden_dim, 1]
            nn.Flatten()
        )

        # 自车速度编码器
        self.ego_speed_encoder = nn.Sequential(
            nn.Conv1d(1, hidden_dim, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten()
        )

        fusion_dim = hidden_dim + hidden_dim + 1 + static_dim
        self.head = nn.Sequential(
            nn.Linear(fusion_dim, head_dim1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(head_dim1, head_dim2),
            nn.ReLU(),
            nn.Linear(head_dim2, 1),
            nn.Sigmoid()
        )

        self.clamp_min = 0.05
        self.clamp_max = 0.95

    def forward(self, obs_speed, ego_speed, ego_acc_mean, static_feat):
        """
        Args:
            obs_speed: [B, T, 1] 障碍物速度序列
            ego_speed: [B, T, 1] 自车速度序列
            ego_acc_mean: [B, 1] 自车加速度均值
            static_feat: [B, static_dim] 静态特征

        Returns:
            CCS: [B] CCS预测值
        """
        B = obs_speed.shape[0]

        #Add channel dim for Conv1d: [B, T, 1] -> [B, 1, T]
        obs_in = obs_speed.permute(0, 2, 1)
        ego_in = ego_speed.permute(0, 2, 1)

        h_obs = self.obs_encoder(obs_in)
        h_ego = self.ego_speed_encoder(ego_in)

        fusion_input = torch.cat([h_obs, h_ego, ego_acc_mean, static_feat], dim=-1)
        out = self.head(fusion_input).squeeze(-1)
        out = torch.clamp(out, self.clamp_min, self.clamp_max)
        return out
