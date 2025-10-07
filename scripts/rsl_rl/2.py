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
        处理OpenVLA 7D动作，转换为Franka机械臂9D动作
        
        根据Isaac Sim 5.0和Isaac Lab的标准，Franka机械臂的9D动作空间为：
        - 前7维：7个关节角度控制（joint control）
        - 后2维：2个夹爪手指控制（gripper control）
        
        Args:
            raw_actions: OpenVLA原始动作token，形状 [batch_size, 7]
            
        Returns:
            franka_actions: Franka 9维动作，形状 [batch_size, 9]
        """
        action_scale = 1.0  # 动作缩放因子，可根据实际需求调整

        # 1. 原始动作解码：离散token → 归一化连续动作（7维）
        pact_token = raw_actions.cpu().numpy()  # [B, 7]，B为环境数量
        dact = 32000 - pact_token  # 转换为动作bin索引（OpenVLA标准逻辑）
        dact = np.clip(dact - 1, a_min=0, a_max=254)  # 确保索引在[0,254]（匹配255个bin中心）
        normalized_actions = np.asarray([self.bin_centers[da] for da in dact])  # [B, 7]，归一化到[-1,1]

        # 2. 动作反归一化：从[-1,1]映射到实际物理范围
        action_norm_stats = self.unnorm_state
        mask = action_norm_stats.get("mask", np.ones_like(action_norm_stats["q01"], dtype=bool))  # 标识需反归一化的维度
        mask = np.asarray(mask).reshape(1, -1)  # [1,7]，用于广播
        action_high = np.array(action_norm_stats["q99"]).reshape(1, -1)  # [1,7]，动作最大值（q99分位数）
        action_low = np.array(action_norm_stats["q01"]).reshape(1, -1)  # [1,7]，动作最小值（q01分位数）

        raw_action_np = np.where(
            mask,
            0.5 * (normalized_actions + 1) * (action_high - action_low) + action_low,  # 反归一化公式
            normalized_actions,
        )  # [B,7]，反归一化后的原始动作

        # 3. 核心修改：7维 → 9维（适配Franka机械臂）
        # 根据Isaac Lab标准，Franka机械臂使用关节控制模式
        # 动作格式：[关节1, 关节2, 关节3, 关节4, 关节5, 关节6, 关节7, 夹爪1, 夹爪2]
        
        # 3.1 提取关节控制（前7维）
        joint_actions = raw_action_np[:, :7]  # [B, 7]：7个关节角度控制
        
        # 3.2 提取夹爪控制（第7维）并扩展为2维
        gripper_1d = raw_action_np[:, 6:7]  # [B, 1]：夹爪开合控制（原始1维）
        
        # 3.3 扩展夹爪维度：1维 → 2维（Franka需要左右手指独立控制）
        # 注意：Franka夹爪的2个手指通常需要同步控制，但保持2维格式以符合Isaac Lab标准
        gripper_2d = np.tile(gripper_1d, (1, 2))  # [B, 2]，复制为2维夹爪动作
        
        # 3.4 夹爪范围映射：从[0,1]映射到实际物理范围[0, 0.08]（米）
        # 0.08米是Franka夹爪的最大开合距离
        gripper_2d = gripper_2d * 0.08  # 映射到实际物理距离

        # 3.5 拼接为9维动作（Isaac Lab标准格式）
        franka_action_np = np.concatenate([
            joint_actions,  # [B, 7]：7个关节角度控制
            gripper_2d      # [B, 2]：2个夹爪手指控制
        ], axis=1)  # 最终形状：[B, 9]

        # 4. 应用安全限制（防止动作过大）
        # 4.1 关节角度限制（Franka关节限制）
        joint_limits = np.array([
            [-2.8973, 2.8973],   # 关节1
            [-1.7628, 1.7628],   # 关节2
            [-2.8973, 2.8973],   # 关节3
            [-3.0718, -0.0698],  # 关节4
            [-2.8973, 2.8973],   # 关节5
            [-0.0175, 3.7525],   # 关节6
            [-2.8973, 2.8973]    # 关节7
        ])
        
        # 限制关节角度在安全范围内
        for i in range(7):
            franka_action_np[:, i] = np.clip(
                franka_action_np[:, i], 
                joint_limits[i, 0], 
                joint_limits[i, 1]
            )
        
        # 4.2 夹爪范围限制
        franka_action_np[:, 7:9] = np.clip(franka_action_np[:, 7:9], 0.0, 0.08)

        # 5. 格式转换：NumPy数组 → PyTorch张量（适配环境输入）
        franka_action = torch.tensor(franka_action_np, dtype=torch.float32, device=raw_actions.device)
        
        # 6. 应用动作缩放（若需调整动作幅度，可修改action_scale）
        franka_action = franka_action * action_scale

        return franka_action  # 返回9维动作，适配Franka环境

    def reset(self, same_init: bool = False):
        if same_init:
            # note: 待实现，是否保持重置为一样的环境
            print()
            # options["episode_id"] = torch.randint(1000000000, (1,)).expand(self.num_envs).to(self.env.device)  # [B]

        obs, info = self.env.reset()
        # print("debug: \n")
        # print(f"reset obs: {obs}")
        # print(f"reset info: {info}")
        obs_image = obs['policy']['rgb_image'].to(torch.uint8)
        # note: 自行配置环境的任务指令，需要是一个列表
        instruction = ["Put the plate into the microwave."]

        self.reward_old = torch.zeros(self.num_envs, 1, dtype=torch.float32).to(obs_image.device)  # [B, 1]

        return obs_image, instruction, info

    def step(self, raw_action):
        action = self._process_action(raw_action)

        obs, _ , _, truncated, info = self.env.step(action)
        obs_image = obs['policy']['rgb_image'].to(torch.uint8)
        truncated = truncated.reshape(-1, 1)  # [B, 1]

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
            # 在环境中执行动作
            obs_img,  done, env_info = runner.env.step(action)
            print(f"obs: {obs} \n; value: {value} \n; action: {action}")

    # 关闭仿真器
    runner.env.close()

if __name__ == "__main__":
    main()
    simulation_app.close()
