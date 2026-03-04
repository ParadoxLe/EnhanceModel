from sympy.core.cache import USE_CACHE

from collaborative import CollaborativeCodeGenerator

# 初始化
gen = CollaborativeCodeGenerator()

# 获取完整中间结果（用于论文）
result = gen.generate("写一个快速排序")
print("开始进行结果分析：")
print(result.requirements)  # 分析结果
print("开始进行推理")
print(result.selected_reasoning)  # 推理方案
print(result.final_code)  # 最终代码
