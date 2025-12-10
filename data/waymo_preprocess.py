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
from utils import compute_conflict_point, dist_to_point, estimate_ttc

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
            if len(valid_steps) < T + 5:
                continue
            hist_idx = valid_steps[-(T+5):-5]
            future_idx = valid_steps[-5:]

            # 提取速度序列
            obs_speed = []
            ego_speed = []
            for i in hist_idx:
                obs_v = np.hypot(track.states[i].velocity_x, track.states[i].velocity_y)
                ego_v = np.hypot(sdc.states[i].velocity_x, sdc.states[i].velocity_y)
                obs_speed.append(obs_v)
                ego_speed.append(ego_v)

            # 计算自车加速度序列（仅用于计算均值和标签生成，不保存序列）
            ego_accel = []
            for i in range(1, len(ego_speed)-1):
                a = (ego_speed[i+1] - ego_speed[i-1]) / 2.0
                ego_accel.append(a)

            if len(ego_accel) > 0:
                ego_accel = [ego_accel[0]] + ego_accel + [ego_accel[-1]]
            else:
                # 如果速度序列太短，使用零加速度
                ego_accel = [0.0] * len(ego_speed)

            # 计算障碍物加速度序列（仅用于标签生成，不保存序列）
            obs_accel = []
            for i in range(1, len(obs_speed)-1):
                a = (obs_speed[i+1] - obs_speed[i-1]) / 2.0
                obs_accel.append(a)

            if len(obs_accel) > 0:
                obs_accel = [obs_accel[0]] + obs_accel + [obs_accel[-1]]
            else:
                # 如果速度序列太短，使用零加速度
                obs_accel = [0.0] * len(obs_speed)

            ego_traj = np.array([[sdc.states[i].center_x, sdc.states[i].center_y] for i in hist_idx])
            obs_traj = np.array([[track.states[i].center_x, track.states[i].center_y] for i in hist_idx])
            cp = compute_conflict_point(ego_traj, obs_traj, None)

            obs_dist_cp = dist_to_point(obs_traj, cp)
            ego_dist_cp = dist_to_point(ego_traj, cp)

            # 提取未来速度序列用于判断让行行为
            future_obs_speed = [
                np.hypot(track.states[i].velocity_x, track.states[i].velocity_y)
                for i in future_idx
            ]
            future_ego_speed = [
                np.hypot(sdc.states[i].velocity_x, sdc.states[i].velocity_y)
                for i in future_idx
            ]

            # 计算当前速度（历史序列的最后时刻）
            current_obs_speed = obs_speed[-1]
            current_ego_speed = ego_speed[-1]
            final_obs_speed = np.mean(future_obs_speed[-2:])
            final_ego_speed = np.mean(future_ego_speed[-2:])

            # 计算平均加速度（历史序列）
            avg_obs_accel = np.mean(obs_accel)
            avg_ego_accel = np.mean(ego_accel)

            # 计算到达冲突点的时间（TTC - Time To Collision）
            # 使用当前速度估算，如果速度太小则使用一个最小值避免除零
            eps = 0.1  # 最小速度阈值，避免除零
            t_obs = obs_dist_cp / max(current_obs_speed, eps)
            t_ego = ego_dist_cp / max(current_ego_speed, eps)

            # 判断障碍物是否让行自车先过
            # 让行的标准：
            # 1. 障碍物减速（负加速度）或停止
            # 2. 障碍物到达冲突点的时间晚于自车（t_obs > t_ego）
            # 3. 障碍物速度明显降低（final_speed < initial_speed * 0.7）

            obs_yielding = False
            obs_stopped = False

            # 判断障碍物是否停止
            if final_obs_speed < 0.5:
                obs_stopped = True
                obs_yielding = True  # 停止视为让行
            # 判断障碍物是否减速让行
            # 放宽速度降低阈值：从0.7改为0.85，更容易识别减速让行
            elif (avg_obs_accel < -0.1 and  # 明显的负加速度
                  final_obs_speed < current_obs_speed * 0.85 and  # 速度降低（放宽阈值）
                  t_obs > t_ego * 1.1):  # 障碍物到达时间晚于自车（至少10%，放宽阈值）
                obs_yielding = True

            # 根据让行行为设置标签
            # CCS含义：CCS高 = 对方让行（配合度高），CCS低 = 对方不让行（冲突风险高）
            if obs_stopped:
                # 障碍物停止：可能是已经发生冲突或紧急让行
                # 如果自车已经通过或即将通过，视为让行成功（高CCS）
                # 如果自车还未通过，视为低CCS（未让行）
                if t_ego < t_obs * 0.8:  # 自车先通过
                    label = 0.8  # 让行成功，高CCS（配合度高）
                else:
                    label = 0.1  # 障碍物停止但自车还未通过，低CCS（未让行）
            elif obs_yielding:
                # 障碍物让行：根据让行程度设置标签（高CCS）
                if t_ego < t_obs * 0.9:  # 自车明显先通过
                    label = 0.95  # 让行成功，高CCS（配合度很高）
                elif t_ego < t_obs:  # 自车先通过但差距不大
                    label = 0.7  # 让行成功但时间较紧，较高CCS
                else:
                    label = 0.4  # 障碍物减速但自车还未先通过，中等CCS
            else:
                # 障碍物不让行：根据相对到达时间和加速度设置标签（低CCS）
                # 优先考虑加速度：如果障碍物加速，即使自车先通过，也应该给低CCS
                if avg_obs_accel > 0.1:  # 障碍物加速
                    if t_ego < t_obs:  # 自车先通过
                        label = 0.2  # 障碍物加速但自车先通过，低CCS（加速不让行）
                    else:
                        label = 0.05  # 障碍物加速且先通过，极低CCS（极不让行）
                elif t_ego < t_obs * 0.7:  # 自车明显先通过（即使障碍物不让行）
                    label = 0.6  # 自车先通过，中等CCS（不让行但自车先过）
                elif t_ego < t_obs:  # 自车先通过但差距不大
                    label = 0.3  # 竞争通过，低CCS（不让行）
                else:
                    # 障碍物先通过或同时到达
                    label = 0.15  # 障碍物不让行且先通过，低CCS（不让行）

            # 计算自车加速度均值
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

    print(f"  保存到: {output_path} (样本数: {len(samples)})")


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