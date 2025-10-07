# learn_envs/tasks/manipulation/velocity/mdp/observations.py
from __future__ import annotations

import isaaclab.utils.math as math_utils
from isaaclab.assets import ArticulationData
from isaaclab.sensors import FrameTransformerData
    
import torch
from typing import TYPE_CHECKING
from isaaclab.envs import ManagerBasedRLEnv

def camera_image(env: ManagerBasedRLEnv, sensor_cfg: dict, data_type: str = "rgb") -> torch.Tensor:
    """
    从相机传感器获取图像观测（RGB或深度图）。
    
    Args:
        env: 环境实例
        sensor_cfg: 传感器配置（包含传感器名称）
        data_type: 图像类型，"rgb" 或 "depth"
        
    Returns:
        图像张量，形状为 (num_envs, height, width, channels)
    """
    # 获取传感器名称（从配置中提取）
    sensor_name = sensor_cfg.name
    sensor = env.scene.sensors[sensor_name].data
    return sensor.output[data_type].clone()


def rel_ee_object_distance(env: ManagerBasedRLEnv) -> torch.Tensor:
    """计算末端执行器与物体之间的位置差（向量）
    
    返回物体在世界坐标系中的位置减去末端执行器在世界坐标系中的位置，
    得到从末端执行器指向物体的向量。
    """
    # 获取末端执行器坐标系传感器数据
    ee_tf_data: FrameTransformerData = env.scene["ee_frame"].data
    # 获取物体的关节数据
    object_data: ArticulationData = env.scene["object"].data

    # 计算并返回物体与末端执行器的位置差（世界坐标系下）
    return object_data.root_pos_w - ee_tf_data.target_pos_w[..., 0, :]


'''
def rel_ee_drawer_distance(env: ManagerBasedRLEnv) -> torch.Tensor:
    """计算末端执行器与抽屉之间的位置差（向量）
    
    返回抽屉把手在世界坐标系中的位置减去末端执行器在世界坐标系中的位置，
    得到从末端执行器指向抽屉把手的向量。
    """
    # 获取末端执行器坐标系传感器数据
    ee_tf_data: FrameTransformerData = env.scene["ee_frame"].data
    # 获取柜子坐标系传感器数据
    cabinet_tf_data: FrameTransformerData = env.scene["cabinet_frame"].data

    # 计算并返回抽屉把手与末端执行器的位置差（世界坐标系下）
    return cabinet_tf_data.target_pos_w[..., 0, :] - ee_tf_data.target_pos_w[..., 0, :]
'''


def fingertips_pos(env: ManagerBasedRLEnv) -> torch.Tensor:
    """计算指尖相对于环境原点的位置
    
    将指尖在世界坐标系中的位置减去环境原点坐标，得到相对于环境的位置，
    并将结果展平为一维张量。
    """
    # 获取末端执行器坐标系传感器数据
    ee_tf_data: FrameTransformerData = env.scene["ee_frame"].data
    # 计算指尖位置（相对于环境原点）并展平
    fingertips_pos = ee_tf_data.target_pos_w[..., 1:, :] - env.scene.env_origins.unsqueeze(1)

    # 将形状调整为 [环境数量, 位置维度*指尖数量] 并返回
    return fingertips_pos.view(env.num_envs, -1)


def ee_pos(env: ManagerBasedRLEnv) -> torch.Tensor:
    """计算末端执行器相对于环境原点的位置
    
    将末端执行器在世界坐标系中的位置减去环境原点坐标，得到相对于环境的位置。
    """
    # 获取末端执行器坐标系传感器数据
    ee_tf_data: FrameTransformerData = env.scene["ee_frame"].data
    # 计算末端执行器位置（相对于环境原点）
    ee_pos = ee_tf_data.target_pos_w[..., 0, :] - env.scene.env_origins

    return ee_pos


def ee_quat(env: ManagerBasedRLEnv, make_quat_unique: bool = True) -> torch.Tensor:
    """获取末端执行器在环境坐标系中的姿态（四元数）
    
    如果参数 make_quat_unique 为 True，会通过确保四元数的实部为正来使姿态表示唯一。
    四元数格式为 [x, y, z, w]，其中 w 为实部。
    """
    # 获取末端执行器坐标系传感器数据
    ee_tf_data: FrameTransformerData = env.scene["ee_frame"].data
    # 获取末端执行器的四元数（世界坐标系下）
    ee_quat = ee_tf_data.target_quat_w[..., 0, :]
    # 确保四元数唯一性（实部为正）
    return math_utils.quat_unique(ee_quat) if make_quat_unique else ee_quat

