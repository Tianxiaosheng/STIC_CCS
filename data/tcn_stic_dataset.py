# data/tcn_stic_dataset.py
import os
import pickle
import torch
from torch.utils.data import Dataset
import numpy as np

class TCN_STICDataset(Dataset):
    def __init__(self, data_dir, agent_types=None):
        if agent_types is None:
            agent_types = [0, 1, 2]
        self.samples = []
        if not os.path.exists(data_dir):
            raise FileNotFoundError(f"Data directory not found: {data_dir}")
        file_count = 0
        for fname in os.listdir(data_dir):
            # 支持 .pkl 和 .pkl-xxxxx 格式的文件名
            if not (fname.endswith('.pkl') or '.pkl' in fname):
                continue
            file_count += 1
            try:
                with open(os.path.join(data_dir, fname), 'rb') as f:
                    samples = pickle.load(f)
                    if not isinstance(samples, list):
                        print(f"警告: {fname} 中的数据不是列表格式，跳过")
                        continue
                    file_samples = 0
                    for s in samples:
                        if s['agent_type'] in agent_types:
                            self.samples.append(s)
                            file_samples += 1
                    print(f"从 {fname} 加载了 {file_samples} 个样本 (总样本数: {len(samples)})")
            except Exception as e:
                print(f"警告: 加载 {fname} 时出错: {e}，跳过")
                import traceback
                traceback.print_exc()
                continue

        if file_count == 0:
            print(f"警告: 在 {data_dir} 中没有找到 .pkl 文件")
        print(f"总共加载了 {len(self.samples)} 个样本")

    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        s = self.samples[idx]
        # one-hot agent type
        agent_onehot = np.zeros(3, dtype=np.float32)
        agent_onehot[s['agent_type']] = 1.0

        static_feat = np.array([
            s['obs_dist_cp'],
            s['ego_dist_cp'],
            s['obs_dist_cp'] - s['ego_dist_cp']
        ], dtype=np.float32)

        static_feat = np.concatenate([static_feat, agent_onehot])

        # 获取自车加速度均值
        if 'ego_acc_mean' in s:
            ego_acc_mean = s['ego_acc_mean']
        else:
            # 兼容旧数据：如果没有 ego_acc_mean，使用默认值
            ego_acc_mean = 0.0

        return {
            'obs_speed': torch.from_numpy(s['obs_speed']).unsqueeze(-1),  # [T, 1]
            'ego_speed': torch.from_numpy(s['ego_speed']).unsqueeze(-1),  # [T, 1]
            'ego_acc_mean': torch.tensor(ego_acc_mean, dtype=torch.float32).unsqueeze(-1),  # [1]
            'static_feat': torch.from_numpy(static_feat),
            'label': torch.tensor(s['label'], dtype=torch.float32)
        }
