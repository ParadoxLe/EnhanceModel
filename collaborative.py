# collaborative.py
import torch
from core.artifact import Artifact
from core.validator import SimpleValidator

from models.falcon_analyzer import FalconAnalyzer
from models.qwen_reasoner import QwenReasoner
from models.codegeex_generator import CodeGeeX4Generator


# 协作代码
# class CollaborativeCodeGenerator:
#     """多模型协作代码生成器主类"""
#
#     def __init__(self):
#         print("Initializing collaborative code generator...")
#         self.analyzer = FalconAnalyzer()
#         self.reasoner = QwenReasoner()
#         self.generator = CodeGeeX4Generator()
#         self.validator = SimpleValidator()
#         print("All models ready!")
#
#     def generate(self, prompt: str, max_iterations: int = 2) -> Artifact:
#         """生成代码（协作模式）"""
#         artifact = Artifact(prompt=prompt)
#
#         for iteration in range(max_iterations):
#             print(f"\n=== Iteration {iteration + 1} ===")
#             artifact.iteration = iteration
#
#             # 阶段1：需求分析（可接受反馈）
#             print("🔍 Analyzing requirements...")
#             artifact.requirements = self.analyzer.analyze(
#                 prompt,
#                 feedback=artifact.feedback
#             )
#             print(f"Requirements: {artifact.requirements[:100]}...")
#
#             # 阶段2：多方案推理
#             print("🧠 Generating multiple reasoning approaches...")
#             n_candidates = 2 if iteration == 0 else 3
#             artifact.reasoning_candidates = self.reasoner.reason(
#                 artifact.requirements,
#                 feedback=artifact.feedback,
#                 n_candidates=n_candidates
#             )
#
#             # 选择最佳推理方案
#             best_reasoning, best_score = self.reasoner.select_best_reasoning(
#                 artifact.reasoning_candidates,
#                 artifact.requirements
#             )
#             artifact.selected_reasoning = best_reasoning
#             artifact.reasoning_scores = [best_score] * len(artifact.reasoning_candidates)
#             print(f"Selected best approach (score: {best_score})")
#
#             # 阶段3：多方案代码生成
#             print("💻 Generating code variants...")
#             if iteration == 0:
#                 # 第一次迭代：基于最佳推理生成一个代码
#                 code = self.generator.generate(
#                     artifact.requirements,
#                     artifact.selected_reasoning
#                 )
#                 artifact.code_candidates = [code]
#             else:
#                 # 后续迭代：生成多个变体
#                 codes = self.generator.generate_multiple(
#                     artifact.requirements,
#                     artifact.selected_reasoning,
#                     n=2
#                 )
#                 artifact.code_candidates.extend(codes)
#
#             # 阶段4：验证和评分
#             print("✅ Validating code...")
#             artifact.code_scores = self.validator.compare_codes(artifact.code_candidates)
#
#             # 选择最佳代码
#             best_idx = artifact.code_scores.index(max(artifact.code_scores))
#             artifact.final_code = artifact.code_candidates[best_idx]
#
#             print(f"Best code score: {max(artifact.code_scores)}")
#
#             # 生成反馈信息
#             validation = self.validator.validate(artifact.final_code)
#             if validation["score"] < 7:
#                 artifact.feedback = " | ".join(validation["feedback"][:3])
#                 print(f"Need improvement: {artifact.feedback}")
#             else:
#                 print("Code quality is good!")
#                 break
#
#         return artifact

# 顺序执行
class CollaborativeCodeGenerator:
    """多模型协作代码生成器 - 显存优化版"""

    def __init__(self):
        print("Initializing collaborative code generator (memory-optimized)...")
        # 不预先加载模型，只在需要时加载
        self.validator = SimpleValidator()  # 验证器是轻量级的，可以常驻
        self._clear_cache()
        print("Ready! Models will be loaded on demand.")

    def _load_analyzer(self):
        """按需加载分析器"""
        from models.falcon_analyzer import FalconAnalyzer
        print("Loading Falcon analyzer...")
        return FalconAnalyzer()

    def _load_reasoner(self):
        """按需加载推理器"""
        from models.qwen_reasoner import QwenReasoner
        print("Loading Qwen reasoner...")
        return QwenReasoner()

    def _load_generator(self):
        """按需加载生成器"""
        from models.codegeex_generator import CodeGeeX4Generator
        print("Loading CodeGeeX4 generator...")
        return CodeGeeX4Generator()

    def _clear_cache(self):
        """清理显存"""
        import gc
        gc.collect()
        torch.cuda.empty_cache()
        print("GPU cache cleared")

    def generate(self, prompt: str, max_iterations: int = 2) -> Artifact:
        """生成代码（协作模式）- 显存优化版"""
        artifact = Artifact(prompt=prompt)

        for iteration in range(max_iterations):
            print(f"\n=== Iteration {iteration + 1} ===")
            artifact.iteration = iteration

            # 阶段1：需求分析
            print("Loading analyzer...")
            analyzer = self._load_analyzer()
            artifact.requirements = analyzer.analyze(prompt, feedback=artifact.feedback)
            print(f"Requirements: {artifact.requirements[:100]}...")
            del analyzer
            self._clear_cache()

            # 阶段2：多方案推理
            print("Loading reasoner...")
            reasoner = self._load_reasoner()
            n_candidates = 2 if iteration == 0 else 3
            artifact.reasoning_candidates = reasoner.reason(
                artifact.requirements,
                feedback=artifact.feedback,
                n_candidates=n_candidates
            )

            # 选择最佳推理方案
            best_reasoning, best_score = reasoner.select_best_reasoning(
                artifact.reasoning_candidates,
                artifact.requirements
            )
            artifact.selected_reasoning = best_reasoning
            artifact.reasoning_scores = [best_score] * len(artifact.reasoning_candidates)
            print(f"Selected best approach (score: {best_score})")
            del reasoner
            self._clear_cache()

            # 阶段3：多方案代码生成
            print("Loading generator...")
            generator = self._load_generator()
            if iteration == 0:
                code = generator.generate(
                    artifact.requirements,
                    artifact.selected_reasoning
                )
                artifact.code_candidates = [code]
            else:
                codes = generator.generate_multiple(
                    artifact.requirements,
                    artifact.selected_reasoning,
                    n=2
                )
                artifact.code_candidates.extend(codes)

            # 验证和评分
            artifact.code_scores = self.validator.compare_codes(artifact.code_candidates)
            best_idx = artifact.code_scores.index(max(artifact.code_scores))
            artifact.final_code = artifact.code_candidates[best_idx]
            print(f"Best code score: {max(artifact.code_scores)}")

            del generator
            self._clear_cache()

            # 生成反馈信息
            validation = self.validator.validate(artifact.final_code)
            if validation["score"] < 7:
                artifact.feedback = " | ".join(validation["feedback"][:3])
                print(f"Need improvement: {artifact.feedback}")
            else:
                print("Code quality is good!")
                break

        return artifact


def generate_simple(self, prompt: str) -> str:
    """简化接口：只返回最终代码"""
    artifact = self.generate(prompt)
    return artifact.final_code


def clear_cache(self):
    """清理显存"""
    import torch
    torch.cuda.empty_cache()
