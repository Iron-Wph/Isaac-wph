# 该程序定义了Anymal-D四足机器人在平坦地形环境下的配置类
# 主要功能是继承粗糙地形环境的基础配置，并通过覆盖参数将场景修改为平坦地形
# 同时提供了用于演示的Play版本配置（简化场景、关闭随机干扰）

from isaaclab.utils import configclass

from .rough_env_cfg import AnymalDRoughEnvCfg


@configclass
class AnymalDFlatEnvCfg(AnymalDRoughEnvCfg):
    def __post_init__(self):
        # 调用父类的post_init方法
        super().__post_init__()

        # 重写奖励函数参数
        self.rewards.flat_orientation_l2.weight = -5.0  # 平坦地形下的姿态惩罚权重
        self.rewards.dof_torques_l2.weight = -2.5e-5    # 关节扭矩惩罚权重
        self.rewards.feet_air_time.weight = 0.5         # 足部空中时间奖励权重
        # 将地形类型改为平面
        self.scene.terrain.terrain_type = "plane"
        self.scene.terrain.terrain_generator = None     # 禁用地形生成器
        # 禁用高度扫描传感器
        self.scene.height_scanner = None
        self.observations.policy.height_scan = None
        # 禁用地形难度课程学习
        self.curriculum.terrain_levels = None


class AnymalDFlatEnvCfg_PLAY(AnymalDFlatEnvCfg):
    def __post_init__(self) -> None:
        # 调用父类的post_init方法
        super().__post_init__()

        # 减小演示场景的环境数量
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5  # 环境间的间距
        # 禁用演示模式下的观测噪声
        self.observations.policy.enable_corruption = False
        # 移除随机推力干扰
        self.events.base_external_force_torque = None
        self.events.push_robot = None
    