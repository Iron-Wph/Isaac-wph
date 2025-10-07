"""Script to keep robot in initial state with fixed action shape issue."""

"""Launch Isaac Sim Simulator first."""
import sys
import os
current_script_path = os.path.abspath(__file__)  # 获取当前脚本的绝对路径
rsl_rl_dir = os.path.dirname(current_script_path)  # 得到 scripts/rsl_rl/
scripts_dir = os.path.dirname(rsl_rl_dir)  # 得到 scripts/
project_root = os.path.dirname(scripts_dir)  # 得到项目根目录（IsaacLabWph/）

# 将项目根目录添加到 Python 搜索路径
sys.path.insert(0, project_root)

import argparse
import math

from isaaclab.app import AppLauncher

# local imports
import cli_args  # isort: skip

# add argparse arguments
parser = argparse.ArgumentParser(description="Keep robot in initial state with fixed action shape.")

# -------------------------- Isaac Sim 基础参数 --------------------------
parser.add_argument("--video", action="store_true", default=False, help="Record videos during play.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
parser.add_argument(
    "--disable_fabric", action="store_true", default=False, help="Disable fabric and use USD I/O operations."
)
parser.add_argument("--num_envs", type=int, default=64, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, required=True, help="Name of the task (e.g., Template-Isaac-Manipulation-Franka-Play-v0).")

# -------------------------- 原 Args 类参数（合并到 argparse） --------------------------
# 环境与随机种子
parser.add_argument("--seed", type=int, default=0, help="Random seed for model and environment (default: 0)")
parser.add_argument("--exp_name", type=str, default="PPO-test", help="Experiment name (default: PPO-test)")
parser.add_argument("--episode_len", type=int, default=80, help="Max steps per episode (default: 80)")
parser.add_argument("--use_same_init", action="store_true", default=False, help="Use same initial state for all envs")

# 训练参数
parser.add_argument("--steps_max", type=int, default=2000000, help="Max total training steps (default: 2e6)")
parser.add_argument("--steps_vh", type=int, default=0, help="Number of episodes for value head training (default: 0)")
parser.add_argument("--interval_eval", type=int, default=10, help="Evaluation interval (episodes, default: 10)")
parser.add_argument("--interval_save", type=int, default=40, help="Model save interval (episodes, default: 40)")

# 缓冲器参数
parser.add_argument("--buffer_inferbatch", type=int, default=32, help="Inference batch size for buffer (default: 32)")
parser.add_argument("--buffer_minibatch", type=int, default=8, help="Minibatch size for training (default: 8)")
parser.add_argument("--buffer_gamma", type=float, default=0.99, help="Discount factor for buffer (default: 0.99)")
parser.add_argument("--buffer_lambda", type=float, default=0.95, help="GAE lambda for buffer (default: 0.95)")

# OpenVLA 模型参数
parser.add_argument(
    "--vla_path", 
    type=str, 
    default="/home/wph/isaaclab/IsaacLabWph/policy/openvla/openvla/openvla-7b", 
    help="Path to OpenVLA model (HuggingFace Hub or local, default: local path)"
)
parser.add_argument("--vla_unnorm_key", type=str, default="bridge_orig", help="Key for action unnormalization (default: bridge_orig)")
parser.add_argument("--vla_load_path", type=str, default="", help="Path to pre-trained OpenVLA model (empty for none)")
parser.add_argument("--vla_lora_rank", type=int, default=32, help="LoRA rank for OpenVLA fine-tuning (default: 32)")

# 优化器参数
parser.add_argument("--vla_lr", type=float, default=1e-4, help="Learning rate for OpenVLA model (default: 1e-4)")
parser.add_argument("--vla_vhlr", type=float, default=3e-3, help="Learning rate for value head (default: 3e-3)")
parser.add_argument("--vla_optim_beta1", type=float, default=0.9, help="AdamW beta1 for OpenVLA (default: 0.9)")
parser.add_argument("--vla_optim_beta2", type=float, default=0.999, help="AdamW beta2 for OpenVLA (default: 0.999)")
parser.add_argument("--vla_temperature", type=float, default=1.0, help="Sampling temperature for training (default: 1.0)")
parser.add_argument("--vla_temperature_eval", type=float, default=0.6, help="Sampling temperature for evaluation (default: 0.6)")

# 其他参数
parser.add_argument("--use_wandb", action="store_true", default=False, help="Enable Weights & Biases tracking")
parser.add_argument("--only_render", action="store_true", default=False, help="Only render simulation (no training)")
parser.add_argument("--render_info", action="store_true", default=False, help="Show info during rendering")

# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
if args_cli.video:
    args_cli.enable_cameras = True

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""
import gymnasium as gym
import os
import torch

from isaaclab.envs import DirectMARLEnv, multi_agent_to_single_agent
from isaaclab.utils.dict import print_dict
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from isaaclab_tasks.utils import parse_env_cfg
# Import extensions to set up environment tasks
import learn_envs.tasks  # noqa: F401
from omni.kit.viewport.utility.camera_state import ViewportCameraState
from isaacsim.core.utils.viewports import set_camera_view
from learn_envs.tasks.manipulation.velocity.mdp.observations import(
    rel_ee_object_distance,  # 末端-物体相对距离
    ee_pos,                  # 末端绝对位置
    ee_quat,                 # 末端绝对姿态
    fingertips_pos           # 指尖绝对位置
)


import pprint
import random
import gc
import signal
from collections import defaultdict
import time
from pathlib import Path
from typing import Annotated
import numpy as np
import wandb  # 用于实验跟踪和可视化
from dataclasses import dataclass
import yaml
from tqdm import tqdm  # 用于显示进度条
from scipy.spatial.transform import Rotation as R

# from mani_skill.utils import visualization
# from mani_skill.utils.visualization.misc import images_to_video  # 用于生成视频

# # 导入自定义环境和缓冲器
# from simpler_env.env.simpler_wrapper import SimlerWrapper
# from simpler_env.utils.replay_buffer import SeparatedReplayBuffer

# 允许Ctrl+C中断程序
signal.signal(signal.SIGINT, signal.SIG_DFL)
# 禁用tokenizers的并行处理，避免警告
os.environ["TOKENIZERS_PARALLELISM"] = "false"

class EnvWrapper:
    def __init__(self, all_args, unnorm_state):
        self.args = all_args
        self.num_envs = self.args.num_envs
        self.unnorm_state = unnorm_state
        # 解析环境配置
        env_cfg = parse_env_cfg(
            args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs, use_fabric=not args_cli.disable_fabric
        )
        env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)

        # 修改相机位置和朝向
        self.env = env.unwrapped
        camera_prim_path = self.env.cfg.viewer.cam_prim_path  # "/OmniverseKit_Persp"
        viewport_api = self.env.sim._viewport_context
        prim = viewport_api.stage.GetPrimAtPath(camera_prim_path)
        camera_state = ViewportCameraState(camera_prim_path, viewport_api)
        # 获取当前相机位置和看向的目标位置
        # eye = camera_state.position_world
        target = camera_state.target_world
        # print(f"修改前：{eye=}, {target=}")
        eye_position = [-2.0, 0.0, 0.0] 
        set_camera_view(
            eye=eye_position, target=target, camera_prim_path=camera_prim_path
        )
        # camera_state = ViewportCameraState(camera_prim_path, viewport_api)
        # # 获取当前相机位置和看向的目标位置
        # eye = camera_state.position_world
        # target = camera_state.target_world
        # print(f"修改后：{eye=}, {target=}")
        
        # constants
        bins = np.linspace(-1, 1, 256)
        self.bin_centers = (bins[:-1] + bins[1:]) / 2.0


    def _process_action(self, raw_actions: torch.Tensor) -> torch.Tensor:
        """
        将OpenVLA输出的7维整数动作转换为Franka机械臂控制指令：
        输入: [7维整数token] -> 输出: [3维位置 + 4元数旋转 + 2维夹爪控制]
        """
        ### 获取环境中机器人的位置(pos)和姿态(quat)
        # 1. 获取末端执行器当前绝对位置（用于OpenVLA增量转绝对位姿）
        current_ee_pos = ee_pos(self.env)  # shape: [num_envs, 3]（并行环境数×3维坐标）
        # 2. 获取末端执行器当前绝对姿态（四元数）
        current_ee_quat = ee_quat(self.env)  # shape: [num_envs, 4]
        # 5. 获取指尖位置（精细操作时用）
        finger_pos = fingertips_pos(self.env)  # shape: [num_envs, 6]（假设2个指尖，每个3维坐标）
        # print(f"current_ee_pos: {current_ee_pos}_shape: {current_ee_pos.shape}, \\n \
        #       current_ee_quat: {current_ee_quat}_shape:{current_ee_quat.shape}, \\n \
        #         finger_pos: {finger_pos}_shape:{finger_pos.shape}, \\n ")
        
        
        ### 获取openVLA输出的动作令牌        
        # print("Expected action dim:", self.env.action_space.shape)
        # action = torch.rand(1, 8)
        action_scale = 1.0
        # --------------------------
        # 2. 解码OpenVLA输出的7维动作令牌（原逻辑保留，确保连续动作正确）
        # --------------------------
        # 2.1 令牌转连续动作（原逻辑不变，确保归一化/反归一化正确）
        pact_token = raw_actions.cpu().numpy()  # [B, 7]，B=批量大小（通常=1或num_envs）
        dact = 32000 - pact_token  # 令牌数值转换
        dact = np.clip(dact - 1, a_min=0, a_max=254)  # 裁剪异常值
        normalized_actions = np.asarray([self.bin_centers[da] for da in dact])  # 归一化动作 [B, 7]

        # 2.2 反归一化，得到真实物理尺度的动作（原逻辑不变）
        action_norm_stats = self.unnorm_state
        mask = action_norm_stats.get("mask", np.ones((7,), dtype=bool))  # 7维掩码，对应7个动作维度
        mask = np.asarray(mask).reshape(1, -1)  # [1, 7]
        action_high = np.array(action_norm_stats["q99"]).reshape(1, -1)  # [1, 7]，动作上限
        action_low = np.array(action_norm_stats["q01"]).reshape(1, -1)  # [1, 7]，动作下限
        raw_action_np = np.where(
            mask,
            0.5 * (normalized_actions + 1) * (action_high - action_low) + action_low,
            normalized_actions,
        )  # [B, 7]，反归一化后的7维动作

        # 2.3 拆分7维动作：3位置增量 + 3旋转增量 + 1夹爪指令
        openvla_dpos = raw_action_np[:, :3]  # [B, 3]，OpenVLA输出的位置增量（相对于当前位置）
        openvla_drot = raw_action_np[:, 3:6]  # [B, 3]，OpenVLA输出的旋转增量（需明确旋转格式！）
        openvla_gripper = raw_action_np[:, 6:7]  # [B, 1]，OpenVLA输出的夹爪指令（0~1，1=打开）

        # --------------------------
        # 3. 核心转换：7维→8维
        # --------------------------
        B = raw_action_np.shape[0]  # 批量大小（并行环境数）
        device = raw_actions.device  # 与输入动作保持设备一致（GPU/CPU）

        # 3.1 转换1：位置增量→绝对位置（当前位置 + 增量）
        # 注意：current_ee_pos是[num_envs, 3]，需与openvla_dpos的批量大小匹配（通常num_envs=B）
        target_pos = current_ee_pos.cpu().numpy() + openvla_dpos  # [B, 3]，目标绝对位置
        target_pos = torch.tensor(target_pos, device=device, dtype=torch.float32)  # 转Tensor

        # 3.2 转换2：旋转增量→绝对姿态（四元数）
        # 关键：需先明确OpenVLA输出的openvla_drot格式（轴角/欧拉角，这里假设是欧拉角"xyz"顺序，需根据实际调整！）
        target_quat_list = []
        for i in range(B):
            # a. 当前末端姿态（四元数→Rotation对象）
            current_rot = R.from_quat(current_ee_quat[i].cpu().numpy())  # 单环境的当前旋转
            # b. OpenVLA旋转增量（欧拉角→Rotation对象，顺序需与OpenVLA训练时一致，如"xyz"）
            delta_rot = R.from_euler(seq="xyz", angles=openvla_drot[i], degrees=False)  # 增量旋转
            # c. 叠加旋转：当前旋转 × 增量旋转 = 目标旋转（四元数乘法顺序！）
            target_rot = current_rot * delta_rot  # 注意顺序：先应用增量，再叠加当前
            # d. 目标旋转→四元数（格式[x,y,z,w]，与Isaac Lab一致）
            target_quat = target_rot.as_quat()  # [4,]
            target_quat_list.append(target_quat)
        # 整理为Tensor：[B, 4]
        target_quat = torch.tensor(np.stack(target_quat_list), device=device, dtype=torch.float32)

        # 3.3 转换3：夹爪指令→闭合指令（根据机械臂需求调整映射）
        # 假设：OpenVLA输出1=打开，0=闭合；目标8维中最后一维1=闭合，0=打开（可根据实际修改）
        # target_gripper = 1.0 - openvla_gripper  # [B, 1]，1=闭合，0=打开
        target_gripper = 2.0 * (openvla_gripper > 0.5) - 1.0    # 二值化为1或-1，1=闭合，-1=打开
        # 裁剪到0~1范围（避免反归一化后的微小异常值）
        target_gripper = np.clip(target_gripper, a_min=0.0, a_max=1.0)
        target_gripper = torch.tensor(target_gripper, device=device, dtype=torch.float32)  # 转Tensor

        # --------------------------
        # 4. 组装8维动作：3位置 + 4四元数 + 1夹爪
        # --------------------------
        target_action = torch.cat([
            target_pos,      # [B, 3]：绝对位置
            target_quat,     # [B, 4]：绝对姿态（四元数）
            target_gripper   # [B, 1]：夹爪闭合指令
        ], dim=1)  # 最终形状：[B, 8]

        # # （可选）打印最终动作日志，验证维度
        # print(f"目标8维动作形状: {target_action.shape}")
        # print(f"目标动作示例: {target_action[0]}")  # 打印第一个环境的动作

        return target_action
    
    '''
    def _process_action(self, raw_actions: torch.Tensor) -> torch.Tensor:
        action_scale = 1.0

        # 1. 解析原始7维动作（OpenVLA输出）
        # 格式：[3维位置(world_vector), 3维旋转(axangle), 1维夹爪控制]
        raw_actions_np = raw_actions.cpu().numpy()  # [B, 7]
        pos = raw_actions_np[:, :3]                # 位置 [B, 3]
        rot_axangle = raw_actions_np[:, 3:6]       # 旋转轴角 [B, 3]
        gripper_raw = raw_actions_np[:, 6:7]       # 夹爪原始值 [B, 1]

        # 2. 旋转转换：轴角 -> 四元数 (w, x, y, z)
        quats = []
        for axangle in rot_axangle:
            # 轴角转四元数（scipy默认输出(x, y, z, w)，需要调整为(w, x, y, z)）
            rot = R.from_rotvec(axangle)
            x, y, z, w = rot.as_quat()
            quats.append([w, x, y, z])  # 转换为(w, x, y, z)格式
        quats = np.array(quats)  # [B, 4]

        # 3. 夹爪控制：1维二值化 -> 2维同步控制
        # 逻辑：>0.5视为打开（0.04m），否则视为闭合（0.0m）
        gripper_state = np.where(gripper_raw > 0.5, 0.04, 0.0)  # [B, 1]
        gripper = np.repeat(gripper_state, 2, axis=1)  # 复制到2个夹爪关节 [B, 2]

        # 4. 位置缩放
        pos_scaled = pos * action_scale  # [B, 3]

        # 5. 合并动作：位置(3) + 四元数(4) + 夹爪(2) -> 9维
        action_np = np.concatenate([pos_scaled, quats, gripper], axis=1)  # [B, 9]

        # 6. 转换为张量并移动到设备
        action = torch.tensor(action_np, dtype=torch.float32, device=raw_actions.device)

        return action
    '''
    
    def reset(self, same_init: bool = False):
        if same_init:
            # note: 待实现，是否保持重置为一样的环境
            print()
            # options["episode_id"] = torch.randint(1000000000, (1,)).expand(self.num_envs).to(self.env.device)  # [B]
            
        obs, info = self.env.reset()
        # print("debug: \n")
        # print(f"reset obs: {obs}")
        # print(f"reset info: {info}")
        # print("观测字典的键:", obs['policy'].keys())
        # # 打印图像张量的形状
        # print("图像张量形状:", obs['policy']['rgb_image'].shape)  # 替换为实际的键名
        obs_image = obs['policy']['rgb_image'].to(torch.uint8)
        # note: 自行配置环境的任务指令，需要是一个列表
        instruction = ["Pick up the plate from the table."]

        self.reward_old = torch.zeros(self.num_envs, 1, dtype=torch.float32).to(obs_image.device)  # [B, 1]

        return obs_image, instruction, info

    def step(self, raw_action):
        action = self._process_action(raw_action)
        print(f"final action: {action}")
        obs, _ , _, truncated, info = self.env.step(action)
        obs_image = obs['policy']['rgb_image'].to(torch.uint8)
        truncated = truncated.reshape(-1, 1)  # [B, 1]

        # print(f"info : {info}, obs: {obs}")
        # calculate reward
        # reward = self.get_reward(info)

        # # process episode info
        # if truncated.any():
        #     info["episode"] = {}
        #     for k in ["is_src_obj_grasped", "consecutive_grasp", "success"]:
        #         v = [info[k][idx].item() for idx in range(self.num_envs)]
        #         info["episode"][k] = v

        # return obs_image, reward, truncated, info
        return obs_image, truncated, info
        
class Runner:
    def __init__(self, all_args):
        self.args = all_args  # 保存参数

        # 设置随机种子
        np.random.seed(self.args.seed)
        random.seed(self.args.seed)
        torch.manual_seed(self.args.seed)

        # # 初始化wandb（实验跟踪）
        # wandb.init(
        #     config=all_args.__dict__,
        #     project="RLVLA",
        #     name=self.args.name,
        #     mode="online" if self.args.wandb else "offline",
        # )
        
        # # 设置保存目录
        # self.save_dir = Path(wandb.run.dir)
        # self.glob_dir = Path(wandb.run.dir) / ".." / "glob"
        # self.glob_dir.mkdir(parents=True, exist_ok=True)

        # # 保存配置文件
        # yaml.dump(all_args.__dict__, open(self.glob_dir / "config.yaml", "w"))

        # 初始化OpenVLA策略
        from policy.openvla.openvla_inference import OpenVLAPolicy
        device_id = 0  # 主设备ID
        # 如果有多个GPU，使用第二个GPU作为其他设备
        device_id_other = 1 if torch.cuda.device_count() > 1 else 0
        self.device = torch.device("cuda:" + str(device_id))
        # 初始化OpenVLA策略（重点关注这一行，创建了OpenVLA策略实例）
        self.policy = OpenVLAPolicy(all_args, device_id_other)

        # 初始化环境
        # 获取动作的归一化状态（用于环境中动作的反归一化）
        unnorm_state = self.policy.vla.get_action_stats(self.args.vla_unnorm_key)
        self.env = EnvWrapper(self.args, unnorm_state)
    
    @torch.no_grad()  # 禁用梯度计算，加速推理
    def _get_action(self, obs, deterministic=False):
        """
        使用OpenVLA模型进行推理，生成动作
        obs: 观测数据，包含图像和任务描述
        deterministic: 是否使用确定性采样（评估时用）
        """
        total_batch = obs["image"].shape[0]  # 总批次大小

        # 初始化存储列表
        values = []
        actions = []
        logprobs = []

        # 分批处理（避免显存溢出）
        for i in range(0, total_batch, self.args.buffer_inferbatch):
            # 提取当前批次的观测
            obs_batch = {k: v[i:i + self.args.buffer_inferbatch] for k, v in obs.items()}
            # 调用OpenVLA策略的get_action方法生成动作（核心推理步骤）
            value, action, logprob = self.policy.get_action(obs_batch, deterministic)
            # 收集结果
            values.append(value)
            actions.append(action)
            logprobs.append(logprob)

        # 拼接所有批次的结果，并转移到主设备
        values = torch.cat(values, dim=0).to(device=self.device)
        actions = torch.cat(actions, dim=0).to(device=self.device)
        logprobs = torch.cat(logprobs, dim=0).to(device=self.device)

        return values, actions, logprobs
     
    @torch.no_grad()
    def eval(self) -> dict:
        """评估模型性能，使用确定性推理"""
        self.policy.prep_rollout()  # 设置为推理模式
        env_infos = defaultdict(lambda: [])  # 存储评估指标

        # 重置环境
        obs_img, instruction, info = self.env.reset()

        # 运行一个episode
        for _ in range(self.args.episode_len):
            # 构建观测字典
            obs = dict(image=obs_img, task_description=instruction)
            # 调用推理方法，使用确定性采样（deterministic=True）
            value, action, logprob = self._get_action(obs, deterministic=True)

            # 在环境中执行动作
            obs_img, reward, done, env_info = self.env.step(action)

            # 记录评估指标
            print({k: round(v.to(torch.float32).mean().tolist(), 4) for k, v in env_info.items() if k != "episode"})
            if "episode" in env_info.keys():
                for k, v in env_info["episode"].items():
                    env_infos[f"{k}"] += v

        # 计算平均指标
        env_stats = {k: np.mean(v) for k, v in env_infos.items()}
        env_stats = env_stats.copy()

        print(pprint.pformat({k: round(v, 4) for k, v in env_stats.items()}))
        print(f"")

        return env_stats
    
    def run(self):
        # 直接推理，不要训练部分
        val_stats = self.eval()  # 评估时使用OpenVLA推理
      
def main():
    """Keep robot in initial state with fixed action shape handling."""
    runner = Runner(args_cli)  # 创建Runner实例
    runner.policy.prep_rollout()         # 设置为推理模式
    
    # 重置环境
    obs_img, instruction, info = runner.env.reset()
    # obs, _ = env.get_observations()
    timestep = 0
    
    # 运行仿真
    while simulation_app.is_running():
        with torch.inference_mode():
            obs = dict(image=obs_img, task_description=instruction)
            # 调用推理方法，使用确定性采样（deterministic=True）
            value, action, logprob = runner._get_action(obs, deterministic=True)
            # print(f"obs: {obs} \n; value: {value} \n; action: {action}")
            
            # 在环境中执行动作
            obs_img,  done, env_info = runner.env.step(action)
        
    # 关闭仿真器
    runner.env.close()

if __name__ == "__main__":
    main()
    simulation_app.close()
