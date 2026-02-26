
from dataclasses import dataclass
from typing import Optional

@dataclass
class GenerationResult:
    """生成结果的数据结构"""
    requirements: str      # 阶段1输出
    reasoning: str         # 阶段2输出
    code: str             # 阶段3输出
    error: Optional[str] = None  # 错误信息