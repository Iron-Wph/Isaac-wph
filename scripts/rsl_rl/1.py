# 在文件最顶部添加（所有导入语句之前）
import sys
import os

# 计算从 test.py 到项目根目录的绝对路径
# test.py 路径：scripts/rsl_rl/test.py
# 项目根目录 = 向上回溯 2 级目录（从 rsl_rl 到 scripts，再到根目录）
current_script_path = os.path.abspath(__file__)  # 获取当前脚本的绝对路径
rsl_rl_dir = os.path.dirname(current_script_path)  # 得到 scripts/rsl_rl/
scripts_dir = os.path.dirname(rsl_rl_dir)  # 得到 scripts/
project_root = os.path.dirname(scripts_dir)  # 得到项目根目录（IsaacLabWph/）

# 将项目根目录添加到 Python 搜索路径
sys.path.insert(0, project_root)

# 验证路径是否正确（可选，用于调试）
print(f"添加到 sys.path 的项目根目录：{project_root}")
print(f"检查 policy 目录是否存在：{os.path.exists(os.path.join(project_root, 'policy'))}")

# 现在可以正确导入 policy 模块
from policy.openvla.openvla_inference import OpenVLAPolicy
