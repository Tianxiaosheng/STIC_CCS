# inference.py
import torch
import numpy as np
from model.tcn_stic_ccs import TCN_STIC_CCS

class TCNSTICCCSInfer:
    def __init__(self, ckpt_path='./model/tcn_stic_ccs.pth', device='cpu'):
        self.device = device
        self.model = TCN_STIC_CCS(seq_len=10, static_dim=6).to(device)
        self.model.load_state_dict(torch.load(ckpt_path, map_location=device))
        self.model.eval()

    def __call__(self, obs_speed_seq, ego_speed_seq, ego_acc_mean,
                 obs_dist_cp, ego_dist_cp, agent_type):
        """
        输入:
          obs_speed_seq: list of float, length=T - 障碍物速度序列
          ego_speed_seq: list of float, length=T - 自车速度序列
          ego_acc_mean: float - 自车加速度均值
          obs_dist_cp: float - 障碍物到冲突点距离
          ego_dist_cp: float - 自车到冲突点距离
          agent_type: int (0: car, 1: pedestrian, 2: cyclist) - 智能体类型
        输出:
          ccs: float in [0.05, 0.95] - 冲突预测分数
        """
        with torch.no_grad():
            # 转换为tensor并添加batch和channel维度: [B, T, 1]
            obs_sp = torch.tensor(obs_speed_seq, dtype=torch.float32).view(1, -1, 1).to(self.device)
            ego_sp = torch.tensor(ego_speed_seq, dtype=torch.float32).view(1, -1, 1).to(self.device)

            # 自车加速度均值: [B, 1]
            ego_acc_mean_tensor = torch.tensor([[ego_acc_mean]], dtype=torch.float32).to(self.device)

            # 构建静态特征: [B, 6]
            # 包括: obs_dist_cp, ego_dist_cp, obs_dist_cp - ego_dist_cp, agent_onehot(3维)
            agent_onehot = [0.0, 0.0, 0.0]
            agent_onehot[agent_type] = 1.0
            static_feat = torch.tensor([
                [obs_dist_cp, ego_dist_cp, obs_dist_cp - ego_dist_cp,
                 agent_onehot[0], agent_onehot[1], agent_onehot[2]]
            ], dtype=torch.float32).to(self.device)

            ccs = self.model(obs_sp, ego_sp, ego_acc_mean_tensor, static_feat).item()
            return ccs

# 示例
if __name__ == "__main__":
    infer = TCNSTICCCSInfer()

    # 使用符合训练数据分布的测试用例
    # TCN模型需要: obs_speed_seq, ego_speed_seq, ego_acc_mean, obs_dist_cp, ego_dist_cp, agent_type
    # 假设数据频率为 10Hz，每个时间步为 0.1 秒，序列长度为10（对应1秒历史）

    # 场景1: 正常场景（障碍物减速让行）
    # 障碍物：初始速度 3.0 m/s，加速度 -0.2 m/s²，速度逐渐减小
    # 自车：初始速度 6.0 m/s，加速度 0.2 m/s²，速度逐渐增大
    dt = 0.1  # 时间步长（秒）
    seq_len = 10  # TCN模型使用的序列长度
    obs_speed_seq1 = [3.0 - 0.2 * i * dt for i in range(seq_len)]  # 从3.0逐渐减小
    ego_speed_seq1 = [6.0 + 0.2 * i * dt for i in range(seq_len)]  # 从6.0逐渐增大
    ego_acc_mean1 = 0.2  # 自车平均加速度
    ccs1 = infer(
        obs_speed_seq=obs_speed_seq1,
        ego_speed_seq=ego_speed_seq1,
        ego_acc_mean=ego_acc_mean1,
        obs_dist_cp=8.0,
        ego_dist_cp=10.0,
        agent_type=0  # car
    )
    print(f"场景1 - 正常场景（障碍物减速让行）: CCS = {ccs1:.3f}")
    print(f"  障碍物速度: {obs_speed_seq1[0]:.2f} → {obs_speed_seq1[-1]:.2f} m/s")
    print(f"  自车速度: {ego_speed_seq1[0]:.2f} → {ego_speed_seq1[-1]:.2f} m/s")
    print(f"  自车平均加速度: {ego_acc_mean1:.2f} m/s²")

    # 场景2: 高风险场景（近距离，障碍物加速）
    # 障碍物：初始速度 8.0 m/s，加速度 0.3 m/s²，速度逐渐增大
    # 自车：初始速度 7.0 m/s，加速度 0.25 m/s²，速度逐渐增大
    obs_speed_seq2 = [8.0 + 0.3 * i * dt for i in range(seq_len)]  # 从8.0逐渐增大
    ego_speed_seq2 = [7.0 + 0.25 * i * dt for i in range(seq_len)]  # 从7.0逐渐增大
    ego_acc_mean2 = 0.25  # 自车平均加速度
    ccs2 = infer(
        obs_speed_seq=obs_speed_seq2,
        ego_speed_seq=ego_speed_seq2,
        ego_acc_mean=ego_acc_mean2,
        obs_dist_cp=2.0,              # 近距离
        ego_dist_cp=1.0,
        agent_type=0  # car
    )
    print(f"\n场景2 - 高风险场景（近距离，障碍物加速）: CCS = {ccs2:.3f}")
    print(f"  障碍物速度: {obs_speed_seq2[0]:.2f} → {obs_speed_seq2[-1]:.2f} m/s")
    print(f"  自车速度: {ego_speed_seq2[0]:.2f} → {ego_speed_seq2[-1]:.2f} m/s")
    print(f"  自车平均加速度: {ego_acc_mean2:.2f} m/s²")

    # 场景3: 低风险场景（远距离，障碍物急减速）
    # 障碍物：初始速度 4.0 m/s，加速度 -1.0 m/s²，速度急减
    # 自车：初始速度 5.0 m/s，加速度 0.15 m/s²，速度逐渐增大
    obs_speed_seq3 = [max(0.1, 4.0 - 1.0 * i * dt) for i in range(seq_len)]  # 从4.0急减
    ego_speed_seq3 = [5.0 + 0.15 * i * dt for i in range(seq_len)]  # 从5.0逐渐增大
    ego_acc_mean3 = 0.15  # 自车平均加速度
    ccs3 = infer(
        obs_speed_seq=obs_speed_seq3,
        ego_speed_seq=ego_speed_seq3,
        ego_acc_mean=ego_acc_mean3,
        obs_dist_cp=20.0,             # 远距离
        ego_dist_cp=15.0,
        agent_type=0  # car
    )
    print(f"\n场景3 - 低风险场景（远距离，障碍物急减速）: CCS = {ccs3:.3f}")
    print(f"  障碍物速度: {obs_speed_seq3[0]:.2f} → {obs_speed_seq3[-1]:.2f} m/s")
    print(f"  自车速度: {ego_speed_seq3[0]:.2f} → {ego_speed_seq3[-1]:.2f} m/s")
    print(f"  自车平均加速度: {ego_acc_mean3:.2f} m/s²")