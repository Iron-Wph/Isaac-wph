"""Script to keep robot in initial state with fixed action shape issue."""

"""Launch Isaac Sim Simulator first."""

import argparse
import math

from isaaclab.app import AppLauncher

# local imports
import cli_args  # isort: skip

# add argparse arguments
parser = argparse.ArgumentParser(description="Keep robot in initial state with fixed action shape.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during play.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
parser.add_argument(
    "--disable_fabric", action="store_true", default=False, help="Disable fabric and use USD I/O operations."
)
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
# 相机参数
parser.add_argument("--cam_pos", type=float, nargs=3, default=None, help="Camera position (x, y, z)")
parser.add_argument("--cam_rot", type=float, nargs=3, default=None, help="Camera rotation (roll, pitch, yaw) in degrees")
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

def degrees_to_radians(degrees):
    """将角度转换为弧度"""
    return [d * math.pi / 180.0 for d in degrees]


def main():
    """Keep robot in initial state with fixed action shape handling."""
    # 解析环境配置
    env_cfg = parse_env_cfg(
        args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs, use_fabric=not args_cli.disable_fabric
    )

    # 创建环境
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)

    env = env.unwrapped
    camera_prim_path = env.cfg.viewer.cam_prim_path  # "/OmniverseKit_Persp"
    viewport_api = env.sim._viewport_context
    prim = viewport_api.stage.GetPrimAtPath(camera_prim_path)

    camera_state = ViewportCameraState(camera_prim_path, viewport_api)
    # 获取当前相机位置和看向的目标位置
    eye = camera_state.position_world
    target = camera_state.target_world

    print(f"修改前：{eye=}, {target=}")
    eye_position = [-2.0, 0.0, 0.0] 
    set_camera_view(
        eye=eye_position, target=target, camera_prim_path=camera_prim_path
    )
    # camera_state = ViewportCameraState(camera_prim_path, viewport_api)
    # # 获取当前相机位置和看向的目标位置
    # eye = camera_state.position_world
    # target = camera_state.target_world
    # print(f"修改后：{eye=}, {target=}")
       
    
    
    # 视频录制设置
    if args_cli.video:
        log_dir = os.path.join("logs", "initial_state", args_cli.task)
        os.makedirs(log_dir, exist_ok=True)
        video_kwargs = {
            "video_folder": os.path.join(log_dir, "videos", "initial_state"),
            "step_trigger": lambda step: step == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        print("[INFO] Recording videos during initial state.")
        print_dict(video_kwargs, nesting=4)
        env = gym.wrappers.RecordVideo(env,** video_kwargs)

    # 转换为单代理环境（如果需要）
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    # 包装环境以兼容
    env = RslRlVecEnvWrapper(env)

    # 获取动作空间信息并打印详细信息
    action_space = env.unwrapped.action_space
    print(f"[INFO] Action space: {action_space}")
    print(f"[INFO] Action space shape: {action_space.shape}")
    print(f"[INFO] Number of environments: {env.unwrapped.num_envs}")

    # 重置环境
    obs, _ = env.get_observations()
    timestep = 0
    
    # 运行仿真
    while simulation_app.is_running():
        with torch.inference_mode():
            # 核心修复：正确生成与动作空间匹配的零动作
            # 确定正确的动作维度
            if hasattr(action_space, 'sample'):
                # 对于 gym 标准动作空间，直接使用 sample() 方法
                actions = action_space.sample() 
                actions = torch.tensor(actions, device=env.unwrapped.device, dtype=torch.float32)
                actions = 2 * actions - 1
                # print(f"sample action: {actions.shape}")
            else:
                # 直接在动作范围内生成随机值 (假设是连续空间)
                actions = torch.rand(env.unwrapped.num_envs, *action_space.shape, 
                                device=env.unwrapped.device)
                # 将随机值缩放到动作空间范围 [-1, 1] 或其他范围
                actions = 2 * actions - 1  # 假设动作范围是 [-1, 1]
                print(f"unsample action: {actions.shape}")
                
            # 环境步进（发送零动作）
            obs, _, _, _ = env.step(actions)
            print(f"obs: {obs}")
        
        if args_cli.video:
            timestep += 1
            if timestep == args_cli.video_length:
                break

    # 关闭仿真器
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
