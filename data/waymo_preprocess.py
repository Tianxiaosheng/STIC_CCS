import os
import tensorflow as tf
import numpy as np
# 导入 Scenario
from waymo_open_dataset.protos import scenario_pb2
Scenario = scenario_pb2.Scenario

from waymo_open_dataset.utils import range_image_utils, transform_utils
import pickle
from tqdm import tqdm
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils import (compute_conflict_point, dist_to_point, estimate_ttc,
                    has_interaction, compute_conflict_point_with_prediction,
                    find_interaction_start_time, compute_yielding_label_from_full_interaction)

tf.get_logger().setLevel('ERROR')

# 定义智能体类型映射
# waymo-open-dataset 中对象类型的枚举值
# 根据实际版本，这些值可能是：TYPE_VEHICLE=1, TYPE_PEDESTRIAN=2, TYPE_CYCLIST=4
# 或者通过 label_pb2.Label.Type 访问
def get_agent_type_mapping():
    """获取智能体类型映射"""
    from waymo_open_dataset import label_pb2
    return {
        label_pb2.Label.Type.TYPE_VEHICLE: 0,
        label_pb2.Label.Type.TYPE_PEDESTRIAN: 1,
        label_pb2.Label.Type.TYPE_CYCLIST: 2,
    }

AGENT_TYPE = get_agent_type_mapping()

def extract_intersection_scenarios(tfrecord_path, output_dir, history_sec=1.0, freq=10):
    """
    从waymo tfrecord中提取交互样本
    每个样本： {
        'obs_speed': [T],      # 障碍物速度序列
        'ego_speed': [T],      # 自车速度序列
        'ego_acc_mean': float, # 自车加速度均值
        'obs_dist_cp': float,  # 障碍物到冲突点距离
        'ego_dist_cp': float,  # 自车到冲突点距离
        'agent_type': int (0: vehicle, 1: pedestrian, 2: cyclist),
        'label': float(0~1)   # 冲突风险分数，基于"对方是否让行自车先过"判断
    }

    标签生成逻辑（基于让行行为）：
    CCS含义：CCS高 = 对方让行（配合度高），CCS低 = 对方不让行（冲突风险高）
    - label = 0.95: 障碍物让行，自车明显先通过（高CCS = 让行配合度高）
    - label = 0.8: 障碍物停止，自车先通过（高CCS = 让行配合度高）
    - label = 0.7: 障碍物让行，自车先通过但时间较紧（较高CCS = 让行但时间紧）
    - label = 0.6: 障碍物不让行，但自车明显先通过（中等CCS = 不让行但自车先过）
    - label = 0.4: 障碍物减速但自车还未先通过（较低CCS = 减速但未让行）
    - label = 0.3: 竞争通过，自车先通过但差距不大（低CCS = 竞争不让行）
    - label = 0.15: 障碍物不让行且先通过（低CCS = 不让行）
    - label = 0.1: 障碍物停止但自车还未通过（低CCS = 停止但未让行）
    - label = 0.05: 障碍物加速且先通过（极低CCS = 加速不让行）

    让行判断标准：
    1. 障碍物停止（final_speed < 0.5 m/s）
    2. 障碍物减速（avg_accel < -0.1 m/s²）且速度降低（final < current * 0.85）
    3. 障碍物到达冲突点时间晚于自车（t_obs > t_ego * 1.1）

    注意：阈值已优化，更容易识别减速让行行为
    """

    T = int(history_sec * freq)
    dataset = tf.data.TFRecordDataset(tfrecord_path, compression_type='')
    samples = []
    # 统计信息
    total_tracks = 0
    filtered_no_interaction = 0
    filtered_insufficient_data = 0
    for data in tqdm(dataset.take(500)):
        scenario = Scenario()
        # ParseFromString 需要 bytes 类型
        data_numpy = data.numpy()
        scenario.ParseFromString(data_numpy)
        sdc_idx = scenario.sdc_track_index
        sdc = scenario.tracks[sdc_idx]
        for track in scenario.tracks:
            if track.id == sdc.id:
                continue
            total_tracks += 1
            # 获取 track 的类型
            track_type = track.object_type

            if track_type not in AGENT_TYPE:
                # 调试信息：如果遇到未知类型，打印出来（仅第一次）
                if not hasattr(extract_intersection_scenarios, '_type_warning_shown'):
                    print(f"警告: 遇到未知的对象类型 {track_type}，跳过。已知类型: {list(AGENT_TYPE.keys())}")
                    print(f"提示: 如果这是有效的类型，请在代码中更新 AGENT_TYPE 映射")
                    extract_intersection_scenarios._type_warning_shown = True
                continue

            # 检查有效的时间步：center_x 和 center_y 应该是浮点数，不是数组
            # 检查状态是否存在且有效
            valid_steps = []
            for i in range(len(sdc.states)):
                if i >= len(track.states):
                    continue
                try:
                    # center_x 和 center_y 应该是浮点数
                    sdc_x = sdc.states[i].center_x
                    sdc_y = sdc.states[i].center_y
                    track_x = track.states[i].center_x
                    track_y = track.states[i].center_y
                    # 检查是否为有效数值（不是 NaN 或 None）
                    if (sdc_x is not None and track_x is not None and 
                        not np.isnan(sdc_x) and not np.isnan(track_x) and
                        not np.isnan(sdc_y) and not np.isnan(track_y)):
                        valid_steps.append(i)
                except (AttributeError, IndexError, TypeError):
                    continue
            valid_steps = np.array(valid_steps)
            # 需要足够的数据来找到交互开始时间和完整交互轨迹
            min_required_steps = max(T + 5, int(3.0 * freq))  # 至少3秒的数据
            if len(valid_steps) < min_required_steps:
                filtered_insufficient_data += 1
                continue
            
            # 提取完整的轨迹数据（用于找到交互开始时间）
            full_ego_traj = np.array([[sdc.states[i].center_x, sdc.states[i].center_y] 
                                      for i in valid_steps])
            full_obs_traj = np.array([[track.states[i].center_x, track.states[i].center_y] 
                                      for i in valid_steps])
            full_ego_velocities = np.array([[sdc.states[i].velocity_x, sdc.states[i].velocity_y] 
                                           for i in valid_steps])
            full_obs_velocities = np.array([[track.states[i].velocity_x, track.states[i].velocity_y] 
                                           for i in valid_steps])
            
            # 首先检查是否有交互（使用完整轨迹的前一部分进行初步检测）
            # 使用前2/3的数据进行初步交互检测
            check_len = len(valid_steps) * 2 // 3
            check_ego_traj = full_ego_traj[:check_len]
            check_obs_traj = full_obs_traj[:check_len]
            check_ego_velocities = full_ego_velocities[:check_len]
            check_obs_velocities = full_obs_velocities[:check_len]
            
            interaction, reason = has_interaction(
                check_ego_traj, check_obs_traj, check_ego_velocities, check_obs_velocities,
                min_distance=30.0, max_distance=150.0, min_closest_dist=15.0, time_horizon=5.0
            )
            
            # 如果没有交互，跳过这个障碍物
            if not interaction:
                filtered_no_interaction += 1
                continue
            
            # 找到交互开始的时间点（动态选择最佳起始时间）
            interaction_start_idx, interaction_end_idx = find_interaction_start_time(
                full_ego_traj, full_obs_traj, full_ego_velocities, full_obs_velocities,
                min_history_sec=history_sec, freq=freq
            )
            
            # 确保有足够的历史数据（从交互开始时间往前取history_sec秒）
            if interaction_start_idx < T:
                # 如果交互开始时间太早，使用默认的倒数T+5帧
                hist_start_idx = max(0, len(valid_steps) - (T + 5))
                hist_end_idx = len(valid_steps) - 5
                interaction_start_idx = hist_start_idx
            else:
                # 从交互开始时间往前取T帧作为历史数据
                hist_start_idx = max(0, interaction_start_idx - T)
                hist_end_idx = interaction_start_idx
            
            # 提取用于模型输入的历史数据（从交互开始时间往前取history_sec秒）
            hist_idx = valid_steps[hist_start_idx:hist_end_idx]
            if len(hist_idx) < T:
                # 如果历史数据不足，使用最后T帧
                hist_idx = valid_steps[-(T+5):-5]
            
            # 提取历史速度序列（用于模型输入）
            obs_speed = []
            ego_speed = []
            for i in hist_idx:
                obs_v = np.hypot(track.states[i].velocity_x, track.states[i].velocity_y)
                ego_v = np.hypot(sdc.states[i].velocity_x, sdc.states[i].velocity_y)
                obs_speed.append(obs_v)
                ego_speed.append(ego_v)
            
            # 确保速度序列长度为T
            if len(obs_speed) > T:
                obs_speed = obs_speed[-T:]
                ego_speed = ego_speed[-T:]
            elif len(obs_speed) < T:
                # 如果不足，用第一个值填充
                while len(obs_speed) < T:
                    obs_speed.insert(0, obs_speed[0] if len(obs_speed) > 0 else 0.0)
                    ego_speed.insert(0, ego_speed[0] if len(ego_speed) > 0 else 0.0)
            
            # 计算自车加速度序列（用于特征）
            ego_accel = []
            for i in range(1, len(ego_speed)-1):
                a = (ego_speed[i+1] - ego_speed[i-1]) / 2.0
                ego_accel.append(a)
            
            if len(ego_accel) > 0:
                ego_accel = [ego_accel[0]] + ego_accel + [ego_accel[-1]]
            else:
                ego_accel = [0.0] * len(ego_speed)
            
            # 提取历史轨迹（用于计算冲突点）
            ego_traj = np.array([[sdc.states[i].center_x, sdc.states[i].center_y] for i in hist_idx])
            obs_traj = np.array([[track.states[i].center_x, track.states[i].center_y] for i in hist_idx])
            
            # 提取速度向量序列（用于计算冲突点）
            ego_velocities = np.array([[sdc.states[i].velocity_x, sdc.states[i].velocity_y] for i in hist_idx])
            obs_velocities = np.array([[track.states[i].velocity_x, track.states[i].velocity_y] for i in hist_idx])
            
            # 使用改进的冲突点计算（考虑预测的潜在冲突点）
            cp, is_predicted = compute_conflict_point_with_prediction(
                ego_traj, obs_traj, ego_velocities, obs_velocities,
                road_graph=None, prediction_horizon=3.0
            )
            
            # 计算到冲突点的距离（使用历史轨迹的最后时刻）
            obs_dist_cp = dist_to_point(obs_traj, cp)
            ego_dist_cp = dist_to_point(ego_traj, cp)
            
            # 基于完整交互轨迹判断让行行为并生成标签
            # 使用从交互开始到交互结束的完整轨迹
            interaction_ego_traj = full_ego_traj[interaction_start_idx:interaction_end_idx]
            interaction_obs_traj = full_obs_traj[interaction_start_idx:interaction_end_idx]
            interaction_ego_velocities = full_ego_velocities[interaction_start_idx:interaction_end_idx]
            interaction_obs_velocities = full_obs_velocities[interaction_start_idx:interaction_end_idx]
            
            # 使用完整交互轨迹生成标签
            label, yielding_info = compute_yielding_label_from_full_interaction(
                interaction_ego_traj, interaction_obs_traj,
                interaction_ego_velocities, interaction_obs_velocities,
                cp, 0, len(interaction_ego_traj)  # 相对索引，从0开始
            )
            
            # 计算自车加速度均值（用于特征）
            ego_acc_mean = np.mean(ego_accel) if len(ego_accel) > 0 else 0.0
            
            sample = {
                'obs_speed': np.array(obs_speed, dtype=np.float32),
                'ego_speed': np.array(ego_speed, dtype=np.float32),
                'ego_acc_mean': np.float32(ego_acc_mean),
                'obs_dist_cp': np.float32(obs_dist_cp),
                'ego_dist_cp': np.float32(ego_dist_cp),
                'agent_type': AGENT_TYPE[track_type],
                'label': np.float32(label),
            }
            samples.append(sample)

    # 处理文件名：将 .tfrecord 或 .tfrecord-xxxxx 替换为 .pkl 或 .pkl-xxxxx
    basename = os.path.basename(tfrecord_path)
    if basename.endswith('.tfrecord'):
        basename = basename.replace('.tfrecord', '.pkl')
    elif '.tfrecord' in basename:
        # 处理 .tfrecord-xxxxx 格式
        basename = basename.replace('.tfrecord', '.pkl')
    else:
        # 如果没有 .tfrecord 后缀，直接添加 .pkl
        basename = basename + '.pkl'

    output_path = os.path.join(output_dir, basename)
    with open(output_path, 'wb') as f:
        pickle.dump(samples, f)

    # 打印统计信息
    print(f"  保存到: {output_path} (样本数: {len(samples)})")
    print(f"  统计信息:")
    print(f"    - 总tracks数: {total_tracks}")
    print(f"    - 数据不足被过滤: {filtered_insufficient_data}")
    print(f"    - 无交互被过滤: {filtered_no_interaction}")
    print(f"    - 有效交互样本: {len(samples)}")
    if total_tracks > 0:
        print(f"    - 交互样本比例: {len(samples)/total_tracks*100:.1f}%")


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    # 打印使用的映射方式（用于调试）
    print(f"使用的智能体类型映射: {AGENT_TYPE}")

    os.makedirs(args.output, exist_ok=True)
    extract_intersection_scenarios(args.input, args.output)