from .__init__ import CodeGenerator

# 初始化（加载三个模型，耗时较长）
generator = CodeGenerator()

# 简单生成（只拿代码）
code = generator.generate("写一个Python函数，计算圆的面积")
print(code)

# 批量生成
prompts = [
    "写一个快速排序",
]

for prompt in prompts:
    code = generator.generate(prompt)
    print(f"需求: {prompt}")
    print(f"代码: {code}\n")