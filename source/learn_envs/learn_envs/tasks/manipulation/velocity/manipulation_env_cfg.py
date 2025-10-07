# =============================================================================
# 文件说明（中文）
# =============================================================================
# 文件名：velocity_env_cfg.py
# 作用：
#   本文件用于配置“粗糙地形下腿式机器人速度跟踪”任务的环境参数，适用于 IsaacLab RL 仿真平台。
#   包含场景、机器人、传感器、MDP（状态、动作、奖励、终止）、课程学习等配置。
#
# 二次开发建议：
#   1. 修改/扩展场景配置（如地形、光照、机器人模型等），可在 MySceneCfg 类中调整或添加字段。
#   2. 自定义 MDP（状态、动作、奖励、终止）相关内容，可在 ObservationsCfg、ActionsCfg、RewardsCfg、TerminationsCfg 等类中修改。
#   3. 增加或调整事件（如重置、扰动等），可在 EventCfg 类中添加新的 EventTerm。
#   4. 调整课程学习策略，可在 CurriculumCfg 类中自定义难度变化逻辑。
#   5. 若需支持新机器人或传感器，需在 assets/、sensors/ 等相关配置中补充。
#   6. 推荐每次修改后配合仿真脚本进行测试，确保配置项生效。
#
# 典型入口点：
#   - LocomotionVelocityRoughEnvCfg 类是环境的总配置入口，RL 环境初始化时会读取此类。
# =============================================================================
from __future__ import annotations

import math
from dataclasses import MISSING

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg, RayCasterCfg, patterns
# 添加相机
from isaaclab.sensors import CameraCfg

from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

import learn_envs.tasks.manipulation.velocity.mdp as mdp

##
# Pre-defined configs
##
from isaaclab.terrains.config.rough import ROUGH_TERRAINS_CFG  # isort: skip
from isaaclab.markers.config import FRAME_MARKER_CFG  # isort: skip

FRAME_MARKER_SMALL_CFG = FRAME_MARKER_CFG.copy()
FRAME_MARKER_SMALL_CFG.markers["frame"].scale = (0.10, 0.10, 0.10)

##
# Scene definition
##


@configclass
class MySceneCfg(InteractiveSceneCfg):
    """
    地形场景配置，包含地形、机器人、传感器、光照等。
    可在此类中扩展地形类型、机器人模型、传感器等。
    """

    # 地形配置，使用粗糙地形生成器
    terrain = TerrainImporterCfg(
        prim_path="/World/scene",
        terrain_type="usd",
        usd_path= "/data1/hsr/Isaac/wph.usd"
    )
    
    # 机器人配置（需在外部指定）
    robot: ArticulationCfg = MISSING
    
    # lights
    # 远光源配置
    light = AssetBaseCfg(
        prim_path="/World/light",
        spawn=sim_utils.DistantLightCfg(color=(0.75, 0.75, 0.75), intensity=3000.0),
    )
    # 天空光源配置
    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(color=(0.13, 0.13, 0.13), intensity=1000.0),
    )

    camera = CameraCfg(
        prim_path="/World/Camera",
        offset=CameraCfg.OffsetCfg(pos=(2.0, 1.0, 1.0),
                                   rot=(0.0, -0.0, -0.98481, 0.17365)  # 四元数 (w, x, y, z)，此处为单位四元数，对应xyz轴旋转均为0
                                   ),
        spawn=sim_utils.PinholeCameraCfg(horizontal_aperture=54.0),
        width=512,
        height=512,
        data_types=["rgb"],
    )
        

##
# MDP settings
##


@configclass
class CommandsCfg:
    """
    MDP 指令配置，定义机器人的速度指令范围和采样方式。
    """

    base_velocity = mdp.UniformVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(10.0, 10.0),
        rel_standing_envs=0.02,
        rel_heading_envs=1.0,
        heading_command=True,
        heading_control_stiffness=0.5,
        debug_vis=True,
        ranges=mdp.UniformVelocityCommandCfg.Ranges(
            lin_vel_x=(-1.0, 1.0), lin_vel_y=(-1.0, 1.0), ang_vel_z=(-1.0, 1.0), heading=(-math.pi, math.pi)
        ),
    )


@configclass
class ActionsCfg:
    """
    MDP 动作配置，定义机器人的关节动作空间。
    """
    arm_action: mdp.JointPositionActionCfg = MISSING
    gripper_action: mdp.BinaryJointPositionActionCfg = MISSING
    # joint_pos = mdp.JointPositionActionCfg(asset_name="robot", joint_names=[".*"], scale=0.5, use_default_offset=True)


@configclass
class ObservationsCfg:
    """
    MDP 状态（观测）配置，定义 RL agent 可见的观测项。
    note: 实际上就是env.step()返回的info输出内容
    """

    @configclass
    class PolicyCfg(ObsGroup):
        """
        policy 观测组，RL agent 主要用到的观测项。
        note: 这个才是env.step()返回的obs输出内容，即参与决策的数据
        """
        # 观测项定义（顺序保留）
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel, noise=Unoise(n_min=-0.1, n_max=0.1))
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, noise=Unoise(n_min=-0.2, n_max=0.2))
        projected_gravity = ObsTerm(
            func=mdp.projected_gravity,
            noise=Unoise(n_min=-0.05, n_max=0.05),
        )
        velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})
        joint_pos = ObsTerm(func=mdp.joint_pos_rel, noise=Unoise(n_min=-0.01, n_max=0.01))
        joint_vel = ObsTerm(func=mdp.joint_vel_rel, noise=Unoise(n_min=-1.5, n_max=1.5))
        # 
        # ---------------------- 关键：添加 Franka 关节角度观测 ----------------------
        # joint_pos：获取 Franka 所有关节的绝对角度（单位：弧度）
        # 修正：臂关节绝对角度（7个）
        franka_arm_joint_pos = ObsTerm(
            func=mdp.joint_pos,
            params={
                # 将 joint_names 放入 SceneEntityCfg 中
                "asset_cfg": SceneEntityCfg(
                    "robot", 
                    joint_names=["panda_joint.*"]  # 在这里指定关节名称筛选
                )
            },
            noise=Unoise(n_min=-0.001, n_max=0.001),
        )

        # 修正：夹爪关节绝对角度（2个）
        franka_gripper_joint_pos = ObsTerm(
            func=mdp.joint_pos,
            params={
                "asset_cfg": SceneEntityCfg(
                    "robot",
                    joint_names=["panda_finger_joint.*"]  # 夹爪关节筛选
                )
            },
        )

        # 可选：添加关节相对角度（相对于初始位置的偏差）
        franka_joint_pos_rel = ObsTerm(
            func=mdp.joint_pos_rel,
            params={
                # 将 joint_names 放入 SceneEntityCfg 中
                "asset_cfg": SceneEntityCfg(
                    "robot",
                    joint_names=[".*"]  # 只筛选臂关节（可选，根据需求调整）
                )
            },
            noise=Unoise(n_min=-0.01, n_max=0.01),
        )

        franka_joint_vel = ObsTerm(
            func=mdp.joint_vel,  # 获取关节角速度（单位：弧度/秒）
            params={
                "asset_cfg": SceneEntityCfg(
                    "robot",
                    joint_names=[".*"]  # 这里将冒号改为等号
                )
            },
            noise=Unoise(n_min=-0.1, n_max=0.1),
        )
        
        actions = ObsTerm(func=mdp.last_action)
        rgb_image = ObsTerm(
                    func=mdp.camera_image,
                    params={"sensor_cfg": SceneEntityCfg("camera"), "data_type": "rgb"},
        )

        # # 添加相机的观测数据
        # camera_rgb = ObsTerm(
        #     func = mdp.camera_image,
        #     # SceneEntityCfg的传感器名称要和前面定义的相同
        #     params = {'sensor_cfg': SceneEntityCfg("camera"), "data_type":"rgb"},
        #     # 可选：深度图噪声（根据需求调整）
        #     # noise=Unoise(n_min=-0.05, n_max=0.05),
        #     # 深度图裁剪（根据相机近远平面设置，例如0.1m到100m）
        #     # clip=(0.1, 100.0),
        #     clip=(0.0, 255.0),  # RGB值范围（0-255）
        # )

        
        # camera_depth = ObsTerm(
        #     func = mdp.camera_image,
        #     # SceneEntityCfg的传感器名称要和前面定义的相同
        #     params = {'sensor_cfg': SceneEntityCfg("camera"), "data_type":"depth"},
        #     clip=(0.1, 100.0),            
        # )
        

        def __post_init__(self):
            self.enable_corruption = False
            # self.concatenate_terms = True
            self.concatenate_terms = False  # 关键：图像是高维数据，禁止拼接低维观测

    @configclass
    class CameraObsCfg(ObsGroup):
        """Observations for camera group."""
        rgb_image = ObsTerm(
            func=mdp.camera_image,
            params={"sensor_cfg": SceneEntityCfg("camera"), "data_type": "rgb"},
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = False
            
    # observation groups
    policy: PolicyCfg = PolicyCfg()
    camera_obs: CameraObsCfg = CameraObsCfg()

@configclass
class EventCfg:
    """
    事件配置，定义环境初始化、重置、周期性扰动等事件。
    这些事件用于模拟环境中的各种动态变化，增强智能体的鲁棒性和适应能力。
    """

    # startup：启动阶段事件（环境初始化时执行一次）
    physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material,  # 函数：随机化刚体物理材质
        mode="startup",  # 执行时机：环境启动时
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),  # 作用对象：机器人所有部件（正则匹配）
            "static_friction_range": (0.8, 0.8),  # 静摩擦系数范围（固定值0.8）
            "dynamic_friction_range": (0.6, 0.6),  # 动摩擦系数范围（固定值0.6）
            "restitution_range": (0.0, 0.0),  # 恢复系数范围（固定值0.0，无弹性）
            "num_buckets": 64,  # 采样桶数量，用于离散化参数分布
        },
    )

    # add_base_mass = EventTerm(
    #     func=mdp.randomize_rigid_body_mass,  # 函数：随机化刚体质量
    #     mode="startup",  # 执行时机：环境启动时
    #     params={
    #         "asset_cfg": SceneEntityCfg("robot", body_names=".*"),  # 作用对象：机器人基座
    #         "mass_distribution_params": (-5.0, 5.0),  # 质量调整范围（在基础质量上增减5kg）
    #         "operation": "add",  # 操作类型：加法（在原质量基础上增减）
    #     },
    # )

    # reset：重置阶段事件（每次智能体失败/完成任务后执行）
    base_external_force_torque = EventTerm(
        func=mdp.apply_external_force_torque,  # 函数：施加外力/力矩
        mode="reset",  # 执行时机：环境重置时
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="panda_link0"),  # 作用对象：机器人基座
            "force_range": (0.0, 0.0),  # 外力范围（固定0，不施加力）
            "torque_range": (-0.0, 0.0),  # 力矩范围（固定0，不施加力矩）
        },
    )

    # 重置机器人的位置和速度
    reset_base = EventTerm(
        func=mdp.reset_root_state_uniform,  # 函数：随机重置根节点状态
        mode="reset",  # 执行时机：环境重置时
        params={
            "pose_range": {  # 位置姿态范围
                "x": (1.6, 2.4),
                "y": (0.3, 0.3),
                "z": (-0.15, -0.15), 
                "yaw": (-3.14, 3.14)  # 偏航角范围（±π弧度，即360度随机）
            },
            "velocity_range": {  # 速度范围
                "x": (-0.5, 0.5),  # x方向线速度
                "y": (-0.5, 0.5),  # y方向线速度
                "z": (-0.5, 0.5),  # z方向线速度
                "roll": (-0.5, 0.5),  # 横滚角速度
                "pitch": (-0.5, 0.5),  # 俯仰角速度
                "yaw": (-0.5, 0.5),  # 偏航角速度
            },
        },
    )

    reset_robot_joints = EventTerm(
        func=mdp.reset_joints_by_scale,  # 函数：按比例重置关节状态
        mode="reset",  # 执行时机：环境重置时
        params={
            "position_range": (0.5, 1.5),  # 关节位置范围（基础位置的0.5-1.5倍）
            "velocity_range": (0.0, 0.0),  # 关节速度范围（固定0，重置时静止）
        },
    )

    # interval：周期性事件（按时间间隔随机触发）
    push_robot = EventTerm(
        func=mdp.push_by_setting_velocity,  # 函数：通过设置速度来"推"机器人
        mode="interval",  # 执行时机：周期性触发
        interval_range_s=(10.0, 15.0),  # 触发间隔范围（每10-15秒随机一次）
        params={"velocity_range": {  # 施加的速度范围
            "x": (-0.5, 0.5),  # x方向速度扰动
            "y": (-0.5, 0.5)   # y方向速度扰动
        }},
    )


@configclass
class RewardsCfg:
    """
    奖励项配置，定义 RL 训练的奖励函数。
    """

    # -- task
    track_lin_vel_xy_exp = RewTerm(
        func=mdp.track_lin_vel_xy_exp, weight=1.0, params={"command_name": "base_velocity", "std": math.sqrt(0.25)}
    )
    track_ang_vel_z_exp = RewTerm(
        func=mdp.track_ang_vel_z_exp, weight=0.5, params={"command_name": "base_velocity", "std": math.sqrt(0.25)}
    )
    # -- penalties
    lin_vel_z_l2 = RewTerm(func=mdp.lin_vel_z_l2, weight=-2.0)
    ang_vel_xy_l2 = RewTerm(func=mdp.ang_vel_xy_l2, weight=-0.05)
    dof_torques_l2 = RewTerm(func=mdp.joint_torques_l2, weight=-1.0e-5)
    dof_acc_l2 = RewTerm(func=mdp.joint_acc_l2, weight=-2.5e-7)
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-0.01)

    # -- optional penalties
    flat_orientation_l2 = RewTerm(func=mdp.flat_orientation_l2, weight=0.0)
    dof_pos_limits = RewTerm(func=mdp.joint_pos_limits, weight=0.0)


@configclass
class TerminationsCfg:
    """
    终止项配置，定义 episode 结束的条件。
    """
    # 超时终止
    time_out = DoneTerm(func=mdp.time_out, time_out=True)


@configclass
class CurriculumCfg:
    """
    课程学习配置，定义环境难度随训练进展的变化。
    """

    terrain_levels = CurrTerm(func=mdp.terrain_levels_vel)


##
# Environment configuration
##


@configclass
class ManipulationEnvCfg(ManagerBasedRLEnvCfg):
    """
    粗糙地形下腿式机器人速度跟踪环境的总配置入口。
    RL 环境初始化时会读取此类。
    """

    # Scene settings
    scene: MySceneCfg = MySceneCfg(num_envs=4096, env_spacing=2.5)
    # Basic settings
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    # MDP settings
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()
    curriculum: CurriculumCfg = CurriculumCfg()

    def __post_init__(self):
        """
        初始化后设置仿真参数、传感器更新周期、课程学习开关等。
        可在此方法中进一步自定义环境行为。
        """
        # general settings
        self.decimation = 4
        self.episode_length_s = 20.0
        # simulation settings
        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        # 强制相机更新周期 = 渲染周期（单位：秒）
        # self.scene.camera.update_period = self.sim.dt * self.sim.render_interval  # 0.005 * 4 = 0.02
        self.sim.disable_contact_processing = True
        self.sim.physics_material = self.scene.terrain.physics_material
        self.sim.physx.gpu_max_rigid_patch_count = 10 * 2**15

        # check if terrain levels curriculum is enabled - if so, enable curriculum for terrain generator
        # this generates terrains with increasing difficulty and is useful for training
        if getattr(self.curriculum, "terrain_levels", None) is not None:
            if self.scene.terrain.terrain_generator is not None:
                self.scene.terrain.terrain_generator.curriculum = False
        else:
            if self.scene.terrain.terrain_generator is not None:
                self.scene.terrain.terrain_generator.curriculum = False
