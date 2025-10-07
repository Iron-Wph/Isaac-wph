import os
import pprint
import random
import gc
import signal
from collections import defaultdict
import time
from pathlib import Path
from typing import Annotated
import torch
import numpy as np
import tyro
import wandb  # 用于实验跟踪和可视化
from dataclasses import dataclass
import yaml
from tqdm import tqdm  # 用于显示进度条
# from mani_skill.utils import visualization
# from mani_skill.utils.visualization.misc import images_to_video  # 用于生成视频

# 导入自定义环境和缓冲器
from simpler_env.env.simpler_wrapper import SimlerWrapper
from simpler_env.utils.replay_buffer import SeparatedReplayBuffer

# 允许Ctrl+C中断程序
signal.signal(signal.SIGINT, signal.SIG_DFL)
# 禁用tokenizers的并行处理，避免警告
os.environ["TOKENIZERS_PARALLELISM"] = "false"

@dataclass
class Args:
    # 环境ID，指定要模拟的任务
    env_id: Annotated[str, tyro.conf.arg(aliases=["-e"])] = "PutCarrotOnPlateInScene-v1"
    """环境ID，可以是多种任务之一"""

    # 随机种子
    seed: Annotated[int, tyro.conf.arg(aliases=["-s"])] = 0
    """模型和环境的随机种子，默认0"""

    # 实验名称
    name: str = "PPO-test"

    # 环境参数
    num_envs: int = 64  # 并行环境数量
    episode_len: int = 80  # 每个episode的长度
    use_same_init: bool = False  # 是否使用相同的初始状态

    # 训练参数
    steps_max: int = 2000000  # 最大训练步数
    steps_vh: int = 0  # 价值头训练的episode数
    interval_eval: int = 10  # 评估间隔
    interval_save: int = 40  # 保存模型间隔

    # 缓冲器参数
    buffer_inferbatch: int = 32  # 推理时的批次大小
    buffer_minibatch: int = 8  # 训练时的小批次大小
    buffer_gamma: float = 0.99  # 折扣因子
    buffer_lambda: float = 0.95  # GAE参数

    # OpenVLA模型参数
    vla_path: str = "/home/wph/isaaclab/IsaacLabWph/policy/openvla/openvla/openvla-7b"  # 模型路径（HuggingFace Hub或本地）
    vla_unnorm_key: str = "bridge_orig"  # 动作反归一化的键
    vla_load_path: str = ""  # 预训练模型加载路径
    vla_lora_rank: int = 32  # LoRA的秩

    # 优化器参数
    vla_lr: float = 1e-4  # VLA模型学习率
    vla_vhlr: float = 3e-3  # 价值头学习率
    vla_optim_beta1: float = 0.9  # AdamW的beta1参数
    vla_optim_beta2: float = 0.999  # AdamW的beta2参数
    vla_temperature: float = 1.0  # 训练时的采样温度
    vla_temperature_eval: float = 0.6  # 评估时的采样温度

    # 其他参数
    wandb: bool = False  # 是否使用wandb
    only_render: bool = False  # 是否只进行渲染
    render_info: bool = False  # 是否在渲染时显示信息

class Runner:
    def __init__(self, all_args: Args):
        self.args = all_args  # 保存参数

        # 设置随机种子
        np.random.seed(self.args.seed)
        random.seed(self.args.seed)
        torch.manual_seed(self.args.seed)

        # 初始化wandb（实验跟踪）
        wandb.init(
            config=all_args.__dict__,
            project="RLVLA",
            name=self.args.name,
            mode="online" if self.args.wandb else "offline",
        )
        
        # 设置保存目录
        self.save_dir = Path(wandb.run.dir)
        self.glob_dir = Path(wandb.run.dir) / ".." / "glob"
        self.glob_dir.mkdir(parents=True, exist_ok=True)

        # 保存配置文件
        yaml.dump(all_args.__dict__, open(self.glob_dir / "config.yaml", "w"))

        # 初始化OpenVLA策略
        from simpler_env.policies.openvla.openvla_train import OpenVLAPolicy, OpenVLAPPO
        device_id = 0  # 主设备ID
        # 如果有多个GPU，使用第二个GPU作为其他设备
        device_id_other = 1 if torch.cuda.device_count() > 1 else 0
        self.device = torch.device("cuda:" + str(device_id))
        # 初始化OpenVLA策略（重点关注这一行，创建了OpenVLA策略实例）
        self.policy = OpenVLAPolicy(all_args, device_id_other)

        # 初始化环境
        # 获取动作的归一化状态（用于环境中动作的反归一化）
        unnorm_state = self.policy.vla.get_action_stats(self.args.vla_unnorm_key)
        self.env = SimlerWrapper(self.args, unnorm_state)

        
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
    def eval(self, obj_set: str) -> dict:
        """评估模型性能，使用确定性推理"""
        self.policy.prep_rollout()  # 设置为推理模式
        env_infos = defaultdict(lambda: [])  # 存储评估指标

        # 重置环境
        obs_img, instruction, info = self.env.reset(obj_set=obj_set)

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
        val_stats = self.eval(obj_set="train")  # 评估时使用OpenVLA推理
                

def main():
    args = tyro.cli(Args)  # 解析命令行参数
    runner = Runner(args)  # 创建Runner实例

    # 如果只需要渲染，则直接调用渲染方法
    if args.only_render:
        ll = [
            "PutOnPlateInScene25VisionImage-v1",
            # ...（其他环境）
        ]
        if args.env_id not in ll:
            runner.render(epoch=0, obj_set="train")
        runner.render(epoch=0, obj_set="test")
    else:
        runner.run()  # 运行训练流程


if __name__ == "__main__":
    main()