from isaaclab.utils import configclass

from learn_envs.tasks.manipulation.velocity.manipulation_env_cfg import ManipulationEnvCfg

##
# Pre-defined configs
##

# 更换机器人
from isaaclab_assets.robots.franka import FRANKA_PANDA_CFG, FRANKA_PANDA_HIGH_PD_CFG  # isort: skip


@configclass
class FrankaEnvCfg(ManipulationEnvCfg):
    def __post_init__(self):
        # post init of parent
        super().__post_init__()
        # switch robot to franka
        self.scene.robot = FRANKA_PANDA_HIGH_PD_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")


@configclass
class FrankaEnvCfg_PLAY(FrankaEnvCfg):
    def __post_init__(self):
        # 调用父类的post_init方法，确保父类的初始化逻辑执行
        super().__post_init__()

        # 为演示模式创建更小的场景
        self.scene.num_envs = 50  # 环境中并行运行的机器人数量减少到50个（降低计算负载）
        self.scene.env_spacing = 2.5  # 每个环境之间的间距设为2.5单位（避免机器人交互）
        # 让机器人在网格中随机生成（而非根据地形等级分布）
        self.scene.terrain.max_init_terrain_level = None
        # 减少地形数量以节省内存
        if self.scene.terrain.terrain_generator is not None:
            self.scene.terrain.terrain_generator.num_rows = 5  # 地形生成器的行数设为5
            self.scene.terrain.terrain_generator.num_cols = 5  # 地形生成器的列数设为5
            self.scene.terrain.terrain_generator.curriculum = False  # 禁用地形难度随训练进度提升的机制

        # 演示模式下禁用观测值的干扰（如噪声）
        self.observations.policy.enable_corruption = False
        # 移除随机外力干扰
        self.events.base_external_force_torque = None
        # 移除随机推机器人的干扰事件
        self.events.push_robot = None
