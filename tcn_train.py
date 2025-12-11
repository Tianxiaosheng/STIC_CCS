import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from model.tcn_stic_ccs import TCN_STIC_CCS
from data.tcn_stic_dataset import TCN_STICDataset

def train():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 数据 - 使用 data/data_training 目录下的所有数据
    dataset = TCN_STICDataset('data/data_training')
    train_loader = DataLoader(dataset, batch_size=128, shuffle=True, num_workers=4)

    # 模型
    model = TCN_STIC_CCS(seq_len=10, hidden_dim=16,
            head_dim1=32, head_dim2=16, dropout=0.2, static_dim=6).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.MSELoss()

    # 训练
    model.train()
    for epoch in range(50):
        total_loss = 0
        for batch in train_loader:
            obs_sp = batch['obs_speed'].to(device)
            ego_sp = batch['ego_speed'].to(device)
            ego_acc_mean = batch['ego_acc_mean'].to(device)
            stat = batch['static_feat'].to(device)
            label = batch['label'].to(device).float()

            if label.dim() > 1:
                label = label.squeeze(-1)

            pred = model(obs_sp, ego_sp, ego_acc_mean, stat)
            loss = criterion(pred, label)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        if len(train_loader) > 0:
            print(f"Epoch {epoch}, Loss: {total_loss/len(train_loader):.4f}")
        else:
            print(f"Epoch {epoch}: No data in train_loader!")

    # 保存
    torch.save(model.state_dict(), './model/tcn_stic_ccs.pth')

if __name__ == "__main__":
    train()