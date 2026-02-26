#对外统一接口
from .analyzer import Analyzer
from .reasoner import Reasoner
from .generator import Generator
from .schemas import GenerationResult
import logging

logging.basicConfig(level=logging.INFO)


class CodeGenerator:
    """
    三阶段代码生成器的主类
    这是对外的唯一接口
    """
    def __init__(self):
        """初始化三个模块（只执行一次）"""
        logging.info("Initializing CodeGenerator with 3 modules...")
        self.analyzer = Analyzer()
        self.reasoner = Reasoner()
        self.generator = Generator()
        logging.info("CodeGenerator ready!")

    def generate(self, prompt: str) -> str:
        """
        生成代码（只返回最终代码）
        参数:
            prompt: 用户的自然语言需求
        返回:
            生成的代码字符串
        """
        result = self.generate_with_details(prompt)
        return result.code

    def generate_with_details(self, prompt: str) -> GenerationResult:
        """
        生成代码（返回所有中间结果）

        参数:
            prompt: 用户的自然语言需求

        返回:
            GenerationResult对象，包含三个阶段的输出
        """
        try:
            # 阶段1：需求分析
            logging.info("Stage 1: Analyzing requirements...")
            requirements = self.analyzer.analyze(prompt)

            # 阶段2：推理规划
            logging.info("Stage 2: Reasoning about solution...")
            reasoning = self.reasoner.reason(requirements)

            # 阶段3：代码生成
            logging.info("Stage 3: Generating code...")
            code = self.generator.generate(requirements, reasoning)

            return GenerationResult(
                requirements=requirements,
                reasoning=reasoning,
                code=code
            )

        except Exception as e:
            logging.error(f"Generation failed: {str(e)}")
            return GenerationResult(
                requirements="",
                reasoning="",
                code="",
                error=str(e)
            )

    def clear_cache(self):
        """清理模型缓存，释放显存"""
        from .models import ModelManager
        ModelManager().clear()