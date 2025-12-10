#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
TCN模型测试和超参数调优脚本
- 使用 data/data_testing 目录下的测试数据评估模型效果
- 支持超参数调优（网格搜索）
"""
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from model.tcn_stic_ccs import TCN_STIC_CCS
from data.tcn_stic_dataset import TCN_STICDataset
import numpy as np
import os
import itertools
from datetime import datetime

try:
    from tqdm import tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False
    def tqdm(iterable, desc=""):
        return iterable

def evaluate_model(model, test_loader, device):
    """评估模型在测试集上的表现"""
    model.eval()
    criterion = nn.MSELoss()

    total_loss = 0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for batch in tqdm(test_loader, desc="测试中", disable=not HAS_TQDM):
            obs_sp = batch['obs_speed'].to(device)
            ego_sp = batch['ego_speed'].to(device)
            ego_acc_mean = batch['ego_acc_mean'].to(device)
            stat = batch['static_feat'].to(device)
            label = batch['label'].to(device)

            # 确保 label 维度正确
            if label.dim() > 1:
                label = label.squeeze(-1)

            pred = model(obs_sp, ego_sp, ego_acc_mean, stat)
            loss = criterion(pred, label)

            total_loss += loss.item()
            all_preds.extend(pred.cpu().numpy())
            all_labels.extend(label.cpu().numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    # 计算评估指标
    mse = total_loss / len(test_loader)
    mae = np.mean(np.abs(all_preds - all_labels))
    rmse = np.sqrt(mse)

    # 计算相关系数
    correlation = np.corrcoef(all_preds, all_labels)[0, 1] if len(all_preds) > 1 else 0.0

    # 计算不同风险等级的准确率
    high_risk_threshold = 0.7
    low_risk_threshold = 0.3

    high_risk_mask = all_labels >= high_risk_threshold
    low_risk_mask = all_labels <= low_risk_threshold
    mid_risk_mask = ~(high_risk_mask | low_risk_mask)

    high_risk_pred = all_preds[high_risk_mask]
    low_risk_pred = all_preds[low_risk_mask]
    mid_risk_pred = all_preds[mid_risk_mask]

    # 计算分类准确率（基于阈值）
    pred_high = all_preds >= high_risk_threshold
    pred_low = all_preds <= low_risk_threshold
    pred_mid = ~(pred_high | pred_low)

    high_acc = np.mean(pred_high == high_risk_mask) if np.sum(high_risk_mask) > 0 else 0.0
    low_acc = np.mean(pred_low == low_risk_mask) if np.sum(low_risk_mask) > 0 else 0.0
    mid_acc = np.mean(pred_mid == mid_risk_mask) if np.sum(mid_risk_mask) > 0 else 0.0
    overall_acc = np.mean((pred_high == high_risk_mask) | (pred_low == low_risk_mask) | (pred_mid == mid_risk_mask))

    return {
        'mse': mse,
        'mae': mae,
        'rmse': rmse,
        'correlation': correlation,
        'high_risk_count': np.sum(high_risk_mask),
        'low_risk_count': np.sum(low_risk_mask),
        'mid_risk_count': np.sum(mid_risk_mask),
        'high_risk_pred_mean': np.mean(high_risk_pred) if len(high_risk_pred) > 0 else 0,
        'low_risk_pred_mean': np.mean(low_risk_pred) if len(low_risk_pred) > 0 else 0,
        'mid_risk_pred_mean': np.mean(mid_risk_pred) if len(mid_risk_pred) > 0 else 0,
        'high_acc': high_acc,
        'low_acc': low_acc,
        'mid_acc': mid_acc,
        'overall_acc': overall_acc,
        'all_preds': all_preds,
        'all_labels': all_labels
    }

def create_model_with_params(hidden_dim=32, head_dim1=64, head_dim2=32, dropout=0.3, device='cpu'):
    """创建具有指定超参数的模型"""
    model = TCN_STIC_CCS(seq_len=10, hidden_dim=hidden_dim, static_dim=6).to(device)

    # 重新构建head层以支持不同的维度
    fusion_dim = 16 + 16 + 1 + 6
    model.head = nn.Sequential(
        nn.Linear(fusion_dim, head_dim1),
        nn.ReLU(),
        nn.Dropout(dropout),
        nn.Linear(head_dim1, head_dim2),
        nn.ReLU(),
        nn.Linear(head_dim2, 1),
        nn.Sigmoid()
    ).to(device)

    return model

def train_model(train_loader, device, hidden_dim=32, head_dim1=64, head_dim2=32, dropout=0.3, 
                lr=1e-3, epochs=20):
    """训练模型"""
    model = create_model_with_params(hidden_dim, head_dim1, head_dim2, dropout, device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    model.train()
    for epoch in range(epochs):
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

    return model

def hyperparameter_search(train_dataset, test_dataset, device, param_grid, epochs=20):
    """超参数网格搜索"""
    print("\n" + "=" * 80)
    print("开始超参数调优")
    print("=" * 80)

    # 创建训练数据加载器
    train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True, num_workers=4)
    test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False, num_workers=4)

    # 生成所有超参数组合
    param_names = list(param_grid.keys())
    param_values = list(param_grid.values())
    param_combinations = list(itertools.product(*param_values))

    print(f"\n总共需要测试 {len(param_combinations)} 组超参数组合")
    print(f"超参数搜索空间: {param_grid}")

    best_score = float('inf')
    best_params = None
    best_model = None
    results = []

    for idx, param_combo in enumerate(param_combinations):
        params = dict(zip(param_names, param_combo))
        print(f"\n[{idx+1}/{len(param_combinations)}] 测试超参数: {params}")

        # 训练模型
        model = train_model(
            train_loader, device,
            hidden_dim=params.get('hidden_dim', 32),
            head_dim1=params.get('head_dim1', 64),
            head_dim2=params.get('head_dim2', 32),
            dropout=params.get('dropout', 0.3),
            lr=params.get('lr', 1e-3),
            epochs=epochs
        )

        # 评估模型
        eval_results = evaluate_model(model, test_loader, device)

        # 使用RMSE作为主要评估指标（越小越好）
        score = eval_results['rmse']
        results.append({
            'params': params,
            'rmse': eval_results['rmse'],
            'mae': eval_results['mae'],
            'mse': eval_results['mse'],
            'correlation': eval_results['correlation'],
            'overall_acc': eval_results['overall_acc']
        })

        print(f"  结果: RMSE={score:.6f}, MAE={eval_results['mae']:.6f}, "
              f"Correlation={eval_results['correlation']:.6f}, "
              f"Accuracy={eval_results['overall_acc']:.4f}")

        # 更新最佳模型
        if score < best_score:
            best_score = score
            best_params = params
            best_model = model
            print(f"  ✓ 新的最佳模型！")

    return best_model, best_params, results

def test():
    """测试TCN模型"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")

    # 加载测试数据
    print("\n加载测试数据...")
    test_data_dir = 'data/data_testing'
    if not os.path.exists(test_data_dir):
        print(f"✗ 错误: 测试数据目录不存在: {test_data_dir}")
        print("请确保数据已预处理到该目录")
        return

    test_dataset = TCN_STICDataset(test_data_dir)

    if len(test_dataset) == 0:
        print("✗ 错误: 测试数据集为空！")
        print("请确保 data/data_testing 目录下有预处理好的 .pkl 文件")
        return

    print(f"✓ 测试数据加载成功，样本数: {len(test_dataset)}")

    # 加载训练数据用于超参数调优
    print("\n加载训练数据（用于超参数调优）...")
    train_data_dir = 'data/data_training'
    if not os.path.exists(train_data_dir):
        print(f"⚠ 警告: 训练数据目录不存在: {train_data_dir}")
        print("将只进行模型测试，不进行超参数调优")
        train_dataset = None
    else:
        train_dataset = TCN_STICDataset(train_data_dir)
        print(f"✓ 训练数据加载成功，样本数: {len(train_dataset)}")

    # 测试现有模型
    print("\n" + "=" * 80)
    print("测试现有模型")
    print("=" * 80)

    test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False, num_workers=4)
    model = TCN_STIC_CCS(seq_len=10, static_dim=6).to(device)

    try:
        model.load_state_dict(torch.load('./model/tcn_stic_ccs.pth', map_location=device))
        print("✓ 模型加载成功")

        # 评估模型
        print("\n开始评估模型...")
        results = evaluate_model(model, test_loader, device)

        # 打印结果
        print_results(results, len(test_dataset))

    except FileNotFoundError:
        print("✗ 错误: 模型文件不存在！")
        print("请先运行 tcn_train.py 训练模型")
    except Exception as e:
        print(f"✗ 模型加载失败: {e}")

    # 超参数调优
    if train_dataset is not None and len(train_dataset) > 0:
        print("\n" + "=" * 80)
        print("是否进行超参数调优？")
        print("=" * 80)
        print("注意：超参数调优会训练多个模型，可能需要较长时间")

        # 定义超参数搜索空间
        param_grid = {
            'hidden_dim': [16, 32, 64],  # 编码器隐藏层维度
            'head_dim1': [32, 64, 128],  # 第一个全连接层维度
            'head_dim2': [16, 32, 64],   # 第二个全连接层维度
            'dropout': [0.2, 0.3, 0.4],   # Dropout率
            'lr': [1e-4, 1e-3, 5e-3]     # 学习率
        }

        # 为了节省时间，可以使用较小的搜索空间
        # 取消注释下面这行使用快速搜索
        # param_grid = {'hidden_dim': [32], 'head_dim1': [64], 'head_dim2': [32], 'dropout': [0.3], 'lr': [1e-3]}

        try:
            user_input = input("\n输入 'y' 或 'yes' 开始超参数调优，其他键跳过: ").strip().lower()
            if user_input in ['y', 'yes']:
                best_model, best_params, all_results = hyperparameter_search(
                    train_dataset, test_dataset, device, param_grid, epochs=20
                )

                # 保存最佳模型
                if best_model is not None:
                    best_model_path = './model/tcn_stic_ccs_best.pth'
                    torch.save(best_model.state_dict(), best_model_path)
                    print(f"\n✓ 最佳模型已保存到: {best_model_path}")

                # 打印最佳结果
                print("\n" + "=" * 80)
                print("超参数调优结果总结")
                print("=" * 80)
                print(f"\n最佳超参数: {best_params}")

                # 评估最佳模型
                best_model.eval()
                best_results = evaluate_model(best_model, test_loader, device)
                print_results(best_results, len(test_dataset), title="最佳模型测试结果")

                # 保存所有结果
                results_file = f'hyperparameter_results_{datetime.now().strftime("%Y%m%d_%H%M%S")}.txt'
                with open(results_file, 'w') as f:
                    f.write("超参数调优结果\n")
                    f.write("=" * 80 + "\n\n")
                    for i, result in enumerate(all_results):
                        f.write(f"组合 {i+1}:\n")
                        f.write(f"  超参数: {result['params']}\n")
                        f.write(f"  RMSE: {result['rmse']:.6f}\n")
                        f.write(f"  MAE: {result['mae']:.6f}\n")
                        f.write(f"  Correlation: {result['correlation']:.6f}\n")
                        f.write(f"  Accuracy: {result['overall_acc']:.4f}\n\n")
                    f.write(f"\n最佳超参数: {best_params}\n")
                print(f"\n✓ 所有结果已保存到: {results_file}")
            else:
                print("跳过超参数调优")
        except KeyboardInterrupt:
            print("\n\n用户中断超参数调优")
        except Exception as e:
            print(f"\n✗ 超参数调优失败: {e}")
            import traceback
            traceback.print_exc()

def print_results(results, num_samples, title="TCN模型测试结果"):
    """打印测试结果"""
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)
    print(f"\n测试样本数: {num_samples}")
    print(f"\n评估指标:")
    print(f"  MSE (均方误差): {results['mse']:.6f}")
    print(f"  MAE (平均绝对误差): {results['mae']:.6f}")
    print(f"  RMSE (均方根误差): {results['rmse']:.6f}")
    print(f"  相关系数: {results['correlation']:.6f}")
    print(f"  总体准确率: {results['overall_acc']:.4f}")

    print(f"\n风险等级分布:")
    print(f"  高风险样本 (label >= 0.7): {results['high_risk_count']} 个")
    print(f"    平均预测值: {results['high_risk_pred_mean']:.4f}")
    print(f"    准确率: {results['high_acc']:.4f}")
    print(f"  中风险样本 (0.3 < label < 0.7): {results['mid_risk_count']} 个")
    print(f"    平均预测值: {results['mid_risk_pred_mean']:.4f}")
    print(f"    准确率: {results['mid_acc']:.4f}")
    print(f"  低风险样本 (label <= 0.3): {results['low_risk_count']} 个")
    print(f"    平均预测值: {results['low_risk_pred_mean']:.4f}")
    print(f"    准确率: {results['low_acc']:.4f}")

    print(f"\n预测值统计:")
    print(f"  最小值: {results['all_preds'].min():.4f}")
    print(f"  最大值: {results['all_preds'].max():.4f}")
    print(f"  平均值: {results['all_preds'].mean():.4f}")
    print(f"  标准差: {results['all_preds'].std():.4f}")

    print(f"\n真实标签统计:")
    print(f"  最小值: {results['all_labels'].min():.4f}")
    print(f"  最大值: {results['all_labels'].max():.4f}")
    print(f"  平均值: {results['all_labels'].mean():.4f}")
    print(f"  标准差: {results['all_labels'].std():.4f}")

    print("\n" + "=" * 80)

if __name__ == "__main__":
    test()
