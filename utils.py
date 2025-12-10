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

