from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg



# 使用configclass装饰器，表明这是一个配置类
@configclass
class FrankaPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    # 每个环境的采样步数，即每个环境在每次更新前收集24步数据
    num_steps_per_env = 24
    # 最大迭代次数，训练将在完成1500次迭代后停止
    max_iterations = 1500
    # 模型保存间隔，每50次迭代保存一次模型
    save_interval = 50
    # 实验名称，用于标识和区分不同的实验
    experiment_name = "franka_manipulation"
    # 是否使用经验归一化，这里设置为False表示不使用
    empirical_normalization = False
    
    # PPO算法的Actor-Critic策略配置
    policy = RslRlPpoActorCriticCfg(
        # 初始化噪声标准差，用于探索策略空间
        init_noise_std=1.0,
        # 演员网络（Actor）的隐藏层维度，包含3层，分别为512、256和128个神经元
        actor_hidden_dims=[512, 256, 128],
        # 评论家网络（Critic）的隐藏层维度，结构与演员网络相同
        critic_hidden_dims=[512, 256, 128],
        # 激活函数类型，这里使用elu激活函数
        activation="elu",
    )
    
    # PPO算法的核心参数配置
    algorithm = RslRlPpoAlgorithmCfg(
        # 价值损失的系数，控制价值函数损失在总损失中的权重
        value_loss_coef=1.0,
        # 是否使用裁剪的价值损失，防止价值函数更新过大
        use_clipped_value_loss=True,
        # PPO中的裁剪参数，控制策略更新的幅度，通常在0.1-0.3之间
        clip_param=0.2,
        # 熵系数，鼓励策略探索，值越大探索性越强
        entropy_coef=0.005,
        # 每个迭代中的学习轮次，即对收集的数据进行5次训练
        num_learning_epochs=5,
        # 每次学习轮次中的小批量数量，将数据分成4个小批量进行训练
        num_mini_batches=4,
        # 学习率，控制参数更新的步长
        learning_rate=1.0e-3,
        # 学习率调度策略，"adaptive"表示根据KL散度自适应调整
        schedule="adaptive",
        # 折扣因子，用于计算未来奖励的现值，通常接近1
        gamma=0.99,
        # 广义优势估计（GAE）中的lambda参数，平衡偏差和方差
        lam=0.95,
        # 期望的KL散度，用于自适应调整学习率
        desired_kl=0.01,
        # 梯度裁剪的最大范数，防止梯度爆炸
        max_grad_norm=1.0,
    )
