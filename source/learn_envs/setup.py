"""
learn_envs  Python 包的安装脚本。
该脚本用于配置和安装名为 'learn_envs' 的扩展包，
通过读取 extension.toml 配置文件获取包信息，并定义安装依赖和相关元数据。
"""

import os
import toml

from setuptools import setup

# 获取扩展数据从 extension.toml 文件
EXTENSION_PATH = os.path.dirname(os.path.realpath(__file__))
# 读取 extension.toml 文件
EXTENSION_TOML_DATA = toml.load(os.path.join(EXTENSION_PATH, "config", "extension.toml"))

# 安装前所需的最小依赖项
INSTALL_REQUIRES = [
    # 注意：添加依赖项
    "psutil",
]

# 安装操作
setup(
    name="learn_envs",
    packages=["learn_envs"],
    author=EXTENSION_TOML_DATA["package"]["author"],
    maintainer=EXTENSION_TOML_DATA["package"]["maintainer"],
    url=EXTENSION_TOML_DATA["package"]["repository"],
    version=EXTENSION_TOML_DATA["package"]["version"],
    description=EXTENSION_TOML_DATA["package"]["description"],
    keywords=EXTENSION_TOML_DATA["package"]["keywords"],
    install_requires=INSTALL_REQUIRES,
    license="Apache 2.0",
    include_package_data=True,
    python_requires=">=3.10",
    classifiers=[
        "Natural Language :: English",
        "Programming Language :: Python :: 3.10",
        "Isaac Sim :: 4.5.0",
    ],
    zip_safe=False,
)