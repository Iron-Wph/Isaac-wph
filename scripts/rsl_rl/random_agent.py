"""Script to play with a random policy (modified from RSL-RL agent play script)."""

"""Launch Isaac Sim Simulator first."""

import argparse
import random

from isaaclab.app import AppLauncher

# local imports
import cli_args  # isort: skip

# add argparse arguments
parser = argparse.ArgumentParser(description="Play with a random policy.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during play.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
parser.add_argument(
    "--disable_fabric", action="store_true", default=False, help="Disable fabric and use USD I/O operations."
)
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
# always enable cameras to record video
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


def main():
    """Play with random policy."""
    # parse configuration
    env_cfg = parse_env_cfg(
        args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs, use_fabric=not args_cli.disable_fabric
    )

    # create isaac environment
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)
    
    # wrap for video recording
    if args_cli.video:
        log_dir = os.path.join("logs", "random_policy", args_cli.task)
        os.makedirs(log_dir, exist_ok=True)
        video_kwargs = {
            "video_folder": os.path.join(log_dir, "videos", "play"),
            "step_trigger": lambda step: step == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        print("[INFO] Recording videos during play.")
        print_dict(video_kwargs, nesting=4)
        env = gym.wrappers.RecordVideo(env,** video_kwargs)

    # convert to single-agent instance if needed
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    # wrap environment for compatibility
    env = RslRlVecEnvWrapper(env)

    # 获取动作空间信息，用于生成随机动作
    action_space = env.unwrapped.action_space
    print(f"[INFO] Using random policy with action space: {action_space}")

    # 重置环境
    obs, _ = env.get_observations()
    timestep = 0
    
    # 运行仿真
    while simulation_app.is_running():
        
        # run everything in inference mode
        with torch.inference_mode():
            # 生成随机动作 - 核心修改部分
            # 根据动作空间类型生成合适的随机动作
            if hasattr(action_space, 'sample'):
                # 对于 gym 标准动作空间，直接使用 sample() 方法
                actions = action_space.sample() 
                actions = torch.tensor(actions, device=env.unwrapped.device, dtype=torch.float32)
                actions = 2 * actions - 1
                print(f"sample action: {actions.shape}")
            else:
                # 直接在动作范围内生成随机值 (假设是连续空间)
                actions = torch.rand(env.unwrapped.num_envs, *action_space.shape, 
                                device=env.unwrapped.device)
                # 将随机值缩放到动作空间范围 [-1, 1] 或其他范围
                actions = 2 * actions - 1  # 假设动作范围是 [-1, 1]
                print(f"unsample action: {actions.shape}")
            
            print("running")

            # 环境步进
            obs, _, _, _ = env.step(actions)
        
        if args_cli.video:
            timestep += 1
            # 录制指定长度的视频后退出
            if timestep == args_cli.video_length:
                break

    # 关闭仿真器
    env.close()


if __name__ == "__main__":
    # 运行主函数
    main()
    # 关闭仿真应用
    simulation_app.close()
