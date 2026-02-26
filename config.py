
from dataclasses import dataclass


@dataclass
class Config:
    """全局配置"""
    # 模型配置
    analyzer_model: str = "Qwen/Qwen2.5-7B-Instruct"
    reasoner_model: str = "stepfun-ai/Step3-VL-10B"
    generator_model: str = "zai-org/codegeex4-all-9b"


    # 生成参数
    analyzer_temperature: float = 0.1
    reasoner_temperature: float = 0.6
    generator_temperature: float = 0.2

    # 本地部署配置
    device: str = "cuda"  # 或 "cpu"
    torch_dtype: str = "bfloat16"  # 节省显存


# 全局配置实例
config = Config()