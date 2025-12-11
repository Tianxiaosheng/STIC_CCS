#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
工具函数模块
用于计算冲突点、距离等几何计算
"""
import numpy as np


def compute_conflict_point(ego_traj, obs_traj, road_graph=None):
    """
    计算两个轨迹的冲突点（最接近点）

    Args:
        ego_traj: [T, 2] 自车轨迹，每行是 [x, y]
        obs_traj: [T, 2] 障碍物轨迹，每行是 [x, y]
        road_graph: 道路图（未使用，保持接口兼容）

    Returns:
        conflict_point: [2] 冲突点坐标 [x, y]
    """
    ego_traj = np.array(ego_traj)
    obs_traj = np.array(obs_traj)

    if len(ego_traj) == 0 or len(obs_traj) == 0:
        # 如果轨迹为空，返回自车轨迹的最后一个点
        return ego_traj[-1] if len(ego_traj) > 0 else np.array([0.0, 0.0])

    # 方法1: 找到两个轨迹上最近的点对
    min_dist = float('inf')
    conflict_point = ego_traj[-1]  # 默认使用自车轨迹最后一个点

    for ego_pt in ego_traj:
        for obs_pt in obs_traj:
            dist = np.linalg.norm(ego_pt - obs_pt)
            if dist < min_dist:
                min_dist = dist
                # 冲突点取两个点的中点
                conflict_point = (ego_pt + obs_pt) / 2.0

    # 方法2: 如果轨迹长度相同，可以计算对应点的平均位置作为冲突点
    # 这里使用更简单的方法：找到最近点对的中点
    return conflict_point


def dist_to_point(traj, point):
    """
    计算轨迹最后一个点到目标点的距离

    Args:
        traj: [T, 2] 轨迹，每行是 [x, y]
        point: [2] 或 [x, y] 目标点坐标

    Returns:
        distance: float 轨迹最后一个点到目标点的距离
    """
    traj = np.array(traj)
    point = np.array(point)

    if len(traj) == 0:
        return 0.0

    # 返回轨迹最后一个点到目标点的距离
    # 这代表当前时刻到冲突点的距离
    return np.linalg.norm(traj[-1] - point)


def find_interaction_start_time(ego_traj, obs_traj, ego_velocities, obs_velocities,
                                 min_history_sec=1.0, freq=10):
    """
    找到交互开始的时间点

    通过分析整个轨迹序列，找到交互开始的最佳时间点。交互开始的标志包括：
    1. 距离开始接近（距离开始减小）
    2. 障碍物开始减速（速度开始降低）
    3. 相对速度开始变化（开始相向而行）
    4. 距离达到某个阈值（比如进入100米范围）

    Args:
        ego_traj: [T, 2] 自车完整轨迹，每行是 [x, y]
        obs_traj: [T, 2] 障碍物完整轨迹，每行是 [x, y]
        ego_velocities: [T, 2] 自车速度序列，每行是 [vx, vy]
        obs_velocities: [T, 2] 障碍物速度序列，每行是 [vx, vy]
        min_history_sec: float 最小历史时间（秒），确保有足够的历史数据
        freq: float 采样频率（Hz）

    Returns:
        start_idx: int 交互开始的时间索引（相对于轨迹开始）
        interaction_end_idx: int 交互结束的时间索引（如果可确定）
    """
    ego_traj = np.array(ego_traj)
    obs_traj = np.array(obs_traj)
    ego_velocities = np.array(ego_velocities)
    obs_velocities = np.array(obs_velocities)

    T = len(ego_traj)
    if T < min_history_sec * freq:
        # 如果轨迹太短，返回倒数min_history_sec秒的位置
        return max(0, T - int(min_history_sec * freq)), T

    # 计算距离序列
    distances = np.array([np.linalg.norm(ego_traj[i] - obs_traj[i]) for i in range(T)])

    # 计算速度序列（标量）
    obs_speeds = np.array([np.linalg.norm(v) for v in obs_velocities])
    ego_speeds = np.array([np.linalg.norm(v) for v in ego_velocities])

    # 计算相对速度序列
    rel_velocities = ego_velocities - obs_velocities
    rel_speeds = np.array([np.linalg.norm(v) for v in rel_velocities])

    # 计算相对位置向量
    rel_positions = obs_traj - ego_traj
    rel_pos_norms = np.array([np.linalg.norm(p) for p in rel_positions])

    # 计算相对速度在相对位置方向上的投影（相向而行为正）
    rel_vel_projections = []
    for i in range(T):
        if rel_pos_norms[i] > 0.1 and rel_speeds[i] > 0.1:
            proj = np.dot(rel_velocities[i], rel_positions[i]) / rel_pos_norms[i]
            rel_vel_projections.append(proj)
        else:
            rel_vel_projections.append(0.0)
    rel_vel_projections = np.array(rel_vel_projections)

    # 策略1: 找到距离开始接近的时刻（距离开始减小）
    # 使用滑动窗口检测距离变化趋势
    window_size = max(5, int(0.5 * freq))  # 0.5秒窗口
    distance_changes = []
    for i in range(window_size, T):
        # 计算前一个窗口的平均距离
        prev_avg_dist = np.mean(distances[i-window_size:i])
        # 计算当前窗口的平均距离
        curr_avg_dist = np.mean(distances[i:i+min(window_size, T-i)])
        distance_changes.append(prev_avg_dist - curr_avg_dist)  # 正数表示距离减小

    # 策略2: 找到障碍物开始减速的时刻
    speed_changes = []
    for i in range(window_size, T):
        prev_avg_speed = np.mean(obs_speeds[i-window_size:i])
        curr_avg_speed = np.mean(obs_speeds[i:i+min(window_size, T-i)])
        speed_changes.append(prev_avg_speed - curr_avg_speed)  # 正数表示减速

    # 策略3: 找到距离进入交互范围的时刻（比如100米）
    interaction_distance_threshold = 100.0

    # 综合多个指标找到交互开始时间
    # 从后往前找，找到第一个满足以下条件之一的时间点：
    # 1. 距离开始明显减小（距离变化 > 阈值）
    # 2. 障碍物开始明显减速（速度变化 > 阈值）
    # 3. 距离进入交互范围（< 100米）
    # 4. 相对速度投影变为正（开始相向而行）

    min_start_idx = int(min_history_sec * freq)  # 确保有足够的历史数据
    
    # 候选起始时间点
    candidates = []

    # 检查距离变化
    for i in range(len(distance_changes)):
        idx = i + window_size
        if idx >= min_start_idx and distance_changes[i] > 2.0:  # 距离明显减小（>2米）
            candidates.append((idx, distance_changes[i], 'distance_decrease'))

    # 检查速度变化（减速）
    for i in range(len(speed_changes)):
        idx = i + window_size
        if idx >= min_start_idx and speed_changes[i] > 0.5:  # 明显减速（>0.5 m/s）
            candidates.append((idx, speed_changes[i], 'speed_decrease'))

    # 检查距离阈值
    for i in range(min_start_idx, T):
        if distances[i] < interaction_distance_threshold:
            # 找到距离首次进入阈值的时间点
            candidates.append((i, interaction_distance_threshold - distances[i], 'distance_threshold'))
            break

    # 检查相对速度投影（相向而行）
    for i in range(min_start_idx, T):
        if rel_vel_projections[i] > 0.5:  # 明显相向而行
            candidates.append((i, rel_vel_projections[i], 'approaching'))
            break

    # 如果没有找到候选点，使用默认策略：找到距离最小的时刻之前min_history_sec秒
    if len(candidates) == 0:
        min_dist_idx = np.argmin(distances)
        start_idx = max(0, min_dist_idx - min_start_idx)
        # 交互结束时间：找到距离开始增大的时刻，或者轨迹结束
        end_idx = T
        for i in range(min_dist_idx, T-1):
            if distances[i+1] > distances[i] + 5.0:  # 距离开始明显增大
                end_idx = i + 1
                break
        return start_idx, end_idx

    # 选择最早的候选点作为交互开始时间
    candidates.sort(key=lambda x: x[0])
    start_idx = candidates[0][0]

    # 找到交互结束时间：距离开始明显增大，或者障碍物速度稳定
    end_idx = T
    for i in range(start_idx, T-1):
        # 如果距离开始明显增大（>10米），认为交互结束
        if distances[i+1] > distances[i] + 10.0:
            end_idx = i + 1
            break
        # 如果障碍物速度稳定（变化很小），且距离较远（>80米），认为交互结束
        if i > start_idx + window_size:
            recent_speed_change = abs(np.mean(obs_speeds[i-window_size:i]) - 
                                      np.mean(obs_speeds[i:i+min(window_size, T-i)]))
            if recent_speed_change < 0.2 and distances[i] > 80.0:
                end_idx = i + 1
                break

    return start_idx, end_idx


def compute_yielding_label_from_full_interaction(ego_traj, obs_traj, ego_velocities, obs_velocities,
                                                   conflict_point, start_idx, end_idx):
    """
    基于完整交互轨迹判断让行行为并生成标签

    使用从交互开始到交互结束的完整轨迹来判断障碍物是否让行自车，
    而不是只用未来0.5秒的轨迹。

    Args:
        ego_traj: [T, 2] 自车完整轨迹
        obs_traj: [T, 2] 障碍物完整轨迹
        ego_velocities: [T, 2] 自车速度序列
        obs_velocities: [T, 2] 障碍物速度序列
        conflict_point: [2] 冲突点坐标
        start_idx: int 交互开始时间索引
        end_idx: int 交互结束时间索引

    Returns:
        label: float 标签值（0~1），CCS分数
        yielding_info: dict 让行行为详细信息
    """
    ego_traj = np.array(ego_traj)
    obs_traj = np.array(obs_traj)
    ego_velocities = np.array(ego_velocities)
    obs_velocities = np.array(obs_velocities)

    # 提取交互期间的轨迹
    interaction_ego_traj = ego_traj[start_idx:end_idx]
    interaction_obs_traj = obs_traj[start_idx:end_idx]
    interaction_ego_velocities = ego_velocities[start_idx:end_idx]
    interaction_obs_velocities = obs_velocities[start_idx:end_idx]

    if len(interaction_ego_traj) == 0:
        return 0.5, {'reason': 'no_interaction_data'}

    # 计算速度序列（标量）
    obs_speeds = np.array([np.linalg.norm(v) for v in interaction_obs_velocities])
    ego_speeds = np.array([np.linalg.norm(v) for v in interaction_ego_velocities])

    # 计算加速度序列
    obs_accels = []
    for i in range(1, len(obs_speeds)-1):
        a = (obs_speeds[i+1] - obs_speeds[i-1]) / 2.0
        obs_accels.append(a)
    if len(obs_accels) > 0:
        obs_accels = [obs_accels[0]] + obs_accels + [obs_accels[-1]]
    else:
        obs_accels = [0.0] * len(obs_speeds)

    # 计算关键指标
    initial_obs_speed = obs_speeds[0] if len(obs_speeds) > 0 else 0.0
    final_obs_speed = obs_speeds[-1] if len(obs_speeds) > 0 else 0.0
    avg_obs_accel = np.mean(obs_accels) if len(obs_accels) > 0 else 0.0
    speed_reduction = initial_obs_speed - final_obs_speed

    # 判断障碍物是否停止
    obs_stopped = final_obs_speed < 0.5

    # 判断障碍物是否明显减速
    significant_speed_reduction = speed_reduction > 1.5  # 速度降低超过1.5 m/s
    significant_deceleration = avg_obs_accel < -0.3  # 平均加速度 < -0.3 m/s²

    # 计算到达冲突点的时间（使用交互开始时的状态）
    start_ego_pos = interaction_ego_traj[0]
    start_obs_pos = interaction_obs_traj[0]
    start_ego_speed = ego_speeds[0]
    start_obs_speed = obs_speeds[0]

    start_ego_dist_cp = np.linalg.norm(start_ego_pos - conflict_point)
    start_obs_dist_cp = np.linalg.norm(start_obs_pos - conflict_point)

    eps = 0.1
    t_ego_start = start_ego_dist_cp / max(start_ego_speed, eps)
    t_obs_start = start_obs_dist_cp / max(start_obs_speed, eps)

    # 计算交互结束时的状态
    end_ego_pos = interaction_ego_traj[-1]
    end_obs_pos = interaction_obs_traj[-1]
    end_ego_dist_cp = np.linalg.norm(end_ego_pos - conflict_point)
    end_obs_dist_cp = np.linalg.norm(end_obs_pos - conflict_point)

    # 判断谁先通过冲突点（基于最终状态）
    ego_passed_first = end_ego_dist_cp < end_obs_dist_cp

    # 计算最小距离（交互期间）
    min_dist = float('inf')
    min_dist_idx = 0
    for i in range(len(interaction_ego_traj)):
        dist = np.linalg.norm(interaction_ego_traj[i] - interaction_obs_traj[i])
        if dist < min_dist:
            min_dist = dist
            min_dist_idx = i

    # 判断让行行为
    obs_yielding = False

    if obs_stopped:
        obs_yielding = True
    elif significant_speed_reduction or significant_deceleration:
        # 如果明显减速，且自车先通过，认为让行
        if ego_passed_first or t_obs_start > t_ego_start * 1.1:
            obs_yielding = True

    # 根据让行行为设置标签
    # CCS含义：CCS高 = 对方让行（配合度高），CCS低 = 对方不让行（冲突风险高）
    if obs_stopped:
        if ego_passed_first:
            label = 0.8  # 障碍物停止，自车先通过，高CCS
        else:
            label = 0.1  # 障碍物停止但自车未先通过，低CCS
    elif obs_yielding:
        if ego_passed_first and min_dist > 5.0:  # 自车先通过且保持安全距离
            label = 0.95  # 让行成功，高CCS
        elif ego_passed_first:
            label = 0.7  # 让行成功但距离较近，较高CCS
        else:
            label = 0.4  # 减速但自车未先通过，中等CCS
    else:
        # 障碍物不让行
        if avg_obs_accel > 0.1:  # 障碍物加速
            if ego_passed_first:
                label = 0.2  # 障碍物加速但自车先通过，低CCS
            else:
                label = 0.05  # 障碍物加速且先通过，极低CCS
        elif ego_passed_first:
            if min_dist > 10.0:
                label = 0.6  # 自车先通过且距离安全，中等CCS
            else:
                label = 0.3  # 自车先通过但距离较近，低CCS
        else:
            label = 0.15  # 障碍物不让行且先通过，低CCS
    
    yielding_info = {
        'obs_stopped': obs_stopped,
        'obs_yielding': obs_yielding,
        'speed_reduction': speed_reduction,
        'avg_accel': avg_obs_accel,
        'ego_passed_first': ego_passed_first,
        'min_dist': min_dist,
        't_ego_start': t_ego_start,
        't_obs_start': t_obs_start,
    }
    
    return label, yielding_info


def estimate_ttc(ego_traj, obs_traj, ego_speed, obs_speed, conflict_point):
    """
    估计到达冲突点的时间（Time To Collision）
    
    Args:
        ego_traj: [T, 2] 自车轨迹
        obs_traj: [T, 2] 障碍物轨迹
        ego_speed: float 自车速度
        obs_speed: float 障碍物速度
        conflict_point: [2] 冲突点坐标
    
    Returns:
        ttc_ego: float 自车到达冲突点的时间
        ttc_obs: float 障碍物到达冲突点的时间
    """
    ego_traj = np.array(ego_traj)
    obs_traj = np.array(obs_traj)
    conflict_point = np.array(conflict_point)
    
    # 计算自车到冲突点的距离
    ego_dist = dist_to_point(ego_traj, conflict_point)
    
    # 计算障碍物到冲突点的距离
    obs_dist = dist_to_point(obs_traj, conflict_point)
    
    # 计算时间（避免除零）
    eps = 0.1
    ttc_ego = ego_dist / max(ego_speed, eps) if ego_speed > eps else float('inf')
    ttc_obs = obs_dist / max(obs_speed, eps) if obs_speed > eps else float('inf')
    
    return ttc_ego, ttc_obs


def has_interaction(ego_traj, obs_traj, ego_velocities, obs_velocities, 
                    min_distance=30.0, max_distance=150.0, 
                    min_closest_dist=15.0, time_horizon=5.0):
    """
    检测自车和障碍物是否有交互
    
    关键改进：能够识别避让的车辆。即使障碍物已经避让了自车（距离较远、轨迹无交点），
    如果检测到避让行为（减速、停止、改变方向），或者"如果不避让"会有冲突，则认为有交互。
    
    检测策略：
    1. 空间距离：在合理范围内（放宽到150米，因为避让车辆可能距离较远）
    2. 历史最近距离：历史轨迹中曾经接近（<15米）
    3. 避让行为检测：检测障碍物是否减速/停止（可能是为了避让）
    4. "如果不避让"预测：基于障碍物之前的运动状态，预测如果不避让是否会冲突
    5. 相对运动：检查是否相向而行或交叉
    
    Args:
        ego_traj: [T, 2] 自车历史轨迹，每行是 [x, y]
        obs_traj: [T, 2] 障碍物历史轨迹，每行是 [x, y]
        ego_velocities: [T, 2] 自车速度序列，每行是 [vx, vy]
        obs_velocities: [T, 2] 障碍物速度序列，每行是 [vx, vy]
        min_distance: float 最小交互距离（米），小于此距离认为太近，可能已发生交互
        max_distance: float 最大交互距离（米），放宽到150米以包含避让车辆
        min_closest_dist: float 历史轨迹中最近距离阈值（米），放宽到15米
        time_horizon: float 预测时间范围（秒），用于预测潜在冲突点
    
    Returns:
        has_interaction: bool 是否有交互
        interaction_reason: str 交互原因说明
    """
    ego_traj = np.array(ego_traj)
    obs_traj = np.array(obs_traj)
    ego_velocities = np.array(ego_velocities)
    obs_velocities = np.array(obs_velocities)
    
    if len(ego_traj) == 0 or len(obs_traj) == 0:
        return False, "轨迹为空"
    
    # 计算速度序列（标量）
    obs_speeds = np.array([np.linalg.norm(v) for v in obs_velocities])
    ego_speeds = np.array([np.linalg.norm(v) for v in ego_velocities])
    
    # 检测障碍物是否有避让行为（减速或停止）
    if len(obs_speeds) >= 3:
        # 计算速度变化：如果速度明显降低，可能是避让
        initial_speed = np.mean(obs_speeds[:len(obs_speeds)//3])  # 前1/3的平均速度
        final_speed = np.mean(obs_speeds[-len(obs_speeds)//3:])  # 后1/3的平均速度
        speed_reduction = initial_speed - final_speed
        
        # 计算加速度
        obs_accels = []
        for i in range(1, len(obs_speeds)-1):
            a = (obs_speeds[i+1] - obs_speeds[i-1]) / 2.0
            obs_accels.append(a)
        avg_accel = np.mean(obs_accels) if len(obs_accels) > 0 else 0.0
        
        # 避让行为判断：速度明显降低（>2 m/s）或负加速度（< -0.5 m/s²）或停止（<0.5 m/s）
        is_yielding = (speed_reduction > 2.0) or (avg_accel < -0.5) or (final_speed < 0.5)
    else:
        is_yielding = False
        speed_reduction = 0.0
        avg_accel = 0.0
    
    # 1. 检查当前距离
    current_dist = np.linalg.norm(ego_traj[-1] - obs_traj[-1])
    
    # 如果当前距离太近，认为有交互（可能正在交互中）
    if current_dist < min_distance:
        return True, f"当前距离较近: {current_dist:.2f}m < {min_distance}m"
    
    # 如果当前距离太远（>150米），且没有避让行为，直接返回False
    if current_dist > max_distance and not is_yielding:
        return False, f"当前距离过远且无避让行为: {current_dist:.2f}m > {max_distance}m"
    
    # 2. 检查历史轨迹中的最近距离
    min_dist_in_history = float('inf')
    for ego_pt in ego_traj:
        for obs_pt in obs_traj:
            dist = np.linalg.norm(ego_pt - obs_pt)
            if dist < min_dist_in_history:
                min_dist_in_history = dist
    
    # 如果历史中曾经很近，认为有交互（即使现在让行了）
    if min_dist_in_history < min_closest_dist:
        return True, f"历史最近距离: {min_dist_in_history:.2f}m < {min_closest_dist}m"
    
    # 3. 如果检测到避让行为，即使距离较远也认为有交互
    if is_yielding:
        # 进一步检查：如果避让且距离在合理范围内（放宽到200米），认为有交互
        if current_dist < max_distance * 1.3:  # 放宽到195米
            return True, f"检测到避让行为(减速{speed_reduction:.2f}m/s, 加速度{avg_accel:.2f}m/s²)，距离: {current_dist:.2f}m"
    
    # 4. "如果不避让"预测：基于障碍物之前的运动状态预测
    # 获取障碍物之前的运动状态（前1/3时间段的平均速度和方向）
    if len(obs_velocities) >= 3:
        early_idx = len(obs_velocities) // 3
        early_obs_vel = np.mean(obs_velocities[:early_idx], axis=0)
        early_obs_speed = np.linalg.norm(early_obs_vel)
        early_obs_pos = obs_traj[early_idx] if early_idx < len(obs_traj) else obs_traj[0]
        
        # 获取当前自车状态
        ego_pos = ego_traj[-1]
        ego_vel = ego_velocities[-1] if len(ego_velocities) > 0 else np.array([0.0, 0.0])
        ego_speed = np.linalg.norm(ego_vel)
        
        # 如果障碍物之前有速度，预测"如果不避让"的轨迹
        if early_obs_speed > 0.5 and ego_speed > 0.1:
            # 假设障碍物保持之前的运动状态（速度和方向）
            early_obs_dir = early_obs_vel / early_obs_speed
            
            # 预测未来轨迹（假设匀速直线运动）
            dt = 0.1
            n_steps = int(time_horizon / dt)
            
            min_pred_dist = float('inf')
            for i in range(1, n_steps + 1):
                t = i * dt
                # 障碍物"如果不避让"的位置（保持之前的运动状态）
                obs_fut_pos = early_obs_pos + early_obs_dir * early_obs_speed * t
                # 自车位置（使用当前速度和方向）
                ego_dir = ego_vel / ego_speed
                ego_fut_pos = ego_pos + ego_dir * ego_speed * t
                
                dist = np.linalg.norm(ego_fut_pos - obs_fut_pos)
                if dist < min_pred_dist:
                    min_pred_dist = dist
            
            # 如果"如果不避让"会接近，认为有交互
            if min_pred_dist < min_closest_dist:
                return True, f"如果不避让预测最近距离: {min_pred_dist:.2f}m < {min_closest_dist}m"
    
    # 5. 基于当前速度和方向预测潜在冲突点
    ego_pos = ego_traj[-1]
    obs_pos = obs_traj[-1]
    ego_vel = ego_velocities[-1] if len(ego_velocities) > 0 else np.array([0.0, 0.0])
    obs_vel = obs_velocities[-1] if len(obs_velocities) > 0 else np.array([0.0, 0.0])
    
    ego_speed = np.linalg.norm(ego_vel)
    obs_speed = np.linalg.norm(obs_vel)
    
    # 如果速度太小，无法预测
    if ego_speed < 0.1 and obs_speed < 0.1:
        # 如果速度都很小但距离适中，可能是在等待或让行，认为有交互
        if current_dist < max_distance:
            return True, f"低速状态，距离适中: {current_dist:.2f}m"
        return False, "低速且距离较远"
    
    # 预测未来轨迹（简化：假设匀速直线运动）
    dt = 0.1
    n_steps = int(time_horizon / dt)
    
    ego_future = []
    obs_future = []
    for i in range(1, n_steps + 1):
        t = i * dt
        if ego_speed > 0.1:
            ego_dir = ego_vel / ego_speed
            ego_future.append(ego_pos + ego_dir * ego_speed * t)
        else:
            ego_future.append(ego_pos)
        
        if obs_speed > 0.1:
            obs_dir = obs_vel / obs_speed
            obs_future.append(obs_pos + obs_dir * obs_speed * t)
        else:
            obs_future.append(obs_pos)
    
    ego_future = np.array(ego_future)
    obs_future = np.array(obs_future)
    
    # 检查预测轨迹中的最近距离
    min_dist_in_future = float('inf')
    for ego_fut_pt in ego_future:
        for obs_fut_pt in obs_future:
            dist = np.linalg.norm(ego_fut_pt - obs_fut_pt)
            if dist < min_dist_in_future:
                min_dist_in_future = dist
    
    # 如果预测轨迹中会接近，认为有潜在交互
    if min_dist_in_future < min_closest_dist:
        return True, f"预测最近距离: {min_dist_in_future:.2f}m < {min_closest_dist}m"
    
    # 6. 检查相对速度方向（相向而行或交叉）
    rel_vel = ego_vel - obs_vel
    rel_speed = np.linalg.norm(rel_vel)
    rel_pos = obs_pos - ego_pos
    rel_pos_norm = np.linalg.norm(rel_pos)
    
    if rel_pos_norm > 0 and rel_speed > 0.1:
        rel_vel_proj = np.dot(rel_vel, rel_pos) / rel_pos_norm
        
        # 如果相向而行且距离适中，认为有交互
        if rel_vel_proj > 0 and current_dist < max_distance * 0.9:
            return True, f"相向而行，相对速度投影: {rel_vel_proj:.2f}m/s"
    
    # 如果都不满足，认为没有交互
    return False, f"未满足交互条件，当前距离: {current_dist:.2f}m"


def compute_conflict_point_with_prediction(ego_traj, obs_traj, ego_velocities, obs_velocities, 
                                           road_graph=None, prediction_horizon=3.0):
    """
    改进的冲突点计算：考虑预测的潜在冲突点
    
    即使实际轨迹没有交点（障碍物让行了），也尝试预测如果不让行可能的冲突点
    
    Args:
        ego_traj: [T, 2] 自车轨迹
        obs_traj: [T, 2] 障碍物轨迹
        ego_velocities: [T, 2] 自车速度序列
        obs_velocities: [T, 2] 障碍物速度序列
        road_graph: 道路图（未使用）
        prediction_horizon: float 预测时间范围（秒）
    
    Returns:
        conflict_point: [2] 冲突点坐标 [x, y]
        is_predicted: bool 是否为预测的冲突点（True表示实际轨迹无交点，使用预测）
    """
    ego_traj = np.array(ego_traj)
    obs_traj = np.array(obs_traj)
    ego_velocities = np.array(ego_velocities)
    obs_velocities = np.array(obs_velocities)
    
    if len(ego_traj) == 0 or len(obs_traj) == 0:
        return (ego_traj[-1] if len(ego_traj) > 0 else np.array([0.0, 0.0])), False
    
    # 首先尝试找到实际轨迹中的最近点（原有方法）
    min_dist = float('inf')
    conflict_point = ego_traj[-1]
    is_predicted = False
    
    for ego_pt in ego_traj:
        for obs_pt in obs_traj:
            dist = np.linalg.norm(ego_pt - obs_pt)
            if dist < min_dist:
                min_dist = dist
                conflict_point = (ego_pt + obs_pt) / 2.0
    
    # 如果最近距离很小（<10米），认为实际轨迹有交点，直接返回
    if min_dist < 10.0:
        return conflict_point, False
    
    # 否则，尝试预测潜在冲突点
    # 获取当前状态
    ego_pos = ego_traj[-1]
    obs_pos = obs_traj[-1]
    ego_vel = ego_velocities[-1] if len(ego_velocities) > 0 else np.array([0.0, 0.0])
    obs_vel = obs_velocities[-1] if len(obs_velocities) > 0 else np.array([0.0, 0.0])
    
    ego_speed = np.linalg.norm(ego_vel)
    obs_speed = np.linalg.norm(obs_vel)
    
    # 如果速度太小，无法预测，返回实际最近点
    if ego_speed < 0.1 and obs_speed < 0.1:
        return conflict_point, False
    
    # 预测未来轨迹（假设匀速直线运动）
    # 尝试找到两条预测轨迹的交点或最近点
    dt = 0.1
    n_steps = int(prediction_horizon / dt)
    
    min_pred_dist = float('inf')
    pred_conflict_point = conflict_point
    
    for i in range(1, n_steps + 1):
        t = i * dt
        
        if ego_speed > 0.1:
            ego_dir = ego_vel / ego_speed
            ego_fut_pos = ego_pos + ego_dir * ego_speed * t
        else:
            ego_fut_pos = ego_pos
        
        if obs_speed > 0.1:
            obs_dir = obs_vel / obs_speed
            obs_fut_pos = obs_pos + obs_dir * obs_speed * t
        else:
            obs_fut_pos = obs_pos
        
        dist = np.linalg.norm(ego_fut_pos - obs_fut_pos)
        if dist < min_pred_dist:
            min_pred_dist = dist
            pred_conflict_point = (ego_fut_pos + obs_fut_pos) / 2.0
    
    # 如果预测的最近距离比实际的更近，使用预测的冲突点
    if min_pred_dist < min_dist:
        return pred_conflict_point, True
    
    # 否则返回实际的最近点
    return conflict_point, False

