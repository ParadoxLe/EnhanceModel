
class SimpleValidator:
    """阶段4：验证器 - 轻量级代码检查"""

    def validate(self, code: str, language: str = "python") -> dict:
        """验证代码，返回评分和反馈"""
        result = {
            "score": 0.0,
            "feedback": [],
            "syntax_ok": False,
            "has_imports": False,
            "has_comments": False,
            "has_error_handling": False,
            "execution_notes": ""
        }

        # 语法检查
        if language == "python":
            try:
                compile(code, "<string>", "exec")
                result["syntax_ok"] = True
                result["score"] += 3
            except SyntaxError as e:
                result["feedback"].append(f"Syntax error: {str(e)}")

        # 检查是否包含import
        if "import " in code or "from " in code:
            result["has_imports"] = True
            result["score"] += 1

        # 检查注释
        if "#" in code:
            result["has_comments"] = True
            result["score"] += 1

        # 检查错误处理
        if "try:" in code and "except" in code:
            result["has_error_handling"] = True
            result["score"] += 2

        # 简单执行测试（只运行不危险的代码）
        if result["syntax_ok"] and "input(" not in code and "open(" not in code:
            try:
                exec_globals = {}
                exec(code, exec_globals)
                # 检查是否定义了函数
                functions = [name for name, item in exec_globals.items()
                             if callable(item) and not name.startswith("_")]
                if functions:
                    result["execution_notes"] = f"Defined functions: {', '.join(functions)}"
                    result["score"] += 2
            except Exception as e:
                result["feedback"].append(f"Runtime error: {str(e)}")

        return result

    def compare_codes(self, codes: list) -> list:
        """比较多个代码的质量，返回分数"""
        scores = []
        for code in codes:
            result = self.validate(code)
            scores.append(result["score"])
        return scores