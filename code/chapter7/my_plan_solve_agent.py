"""7.4.4：自定义 Plan-and-Solve Agent。

Plan-and-Solve 把复杂任务拆成两个职责明确的组件：

* Planner：只负责生成结构化的步骤列表；
* Executor：读取完整计划和历史结果，逐步执行计划。

规划和执行分离后，每次 LLM 调用的目标更单一，也更容易定位失败发生在“计划
解析”还是“步骤执行”。
"""

import ast
import re
from typing import Any, Dict, List, Optional

from hello_agents import Config, HelloAgentsLLM, Message, PlanAndSolveAgent


DEFAULT_PLANNER_PROMPT = """
你是一个顶级的 AI 规划专家。你的任务是将用户提出的复杂问题分解成多个简单步骤。
请确保每个步骤都是独立、可执行的子任务，并严格按照逻辑顺序排列。
你的输出必须是一个 Python 列表，其中每个元素都是描述子任务的字符串。

问题：{question}

请严格按照以下格式输出计划，不要在代码块外补充解释：
```python
["步骤1", "步骤2", "步骤3"]
```
"""


DEFAULT_EXECUTOR_PROMPT = """
你是一位顶级的 AI 执行专家。你的任务是严格按照给定计划逐步解决问题。
你将收到原始问题、完整计划、已经完成的步骤及其结果。
请专注于解决“当前步骤”，并只输出该步骤的结果，不要输出额外对话。

# 原始问题：
{question}

# 完整计划：
{plan}

# 历史步骤与结果：
{history}

# 当前步骤：
{current_step}

请仅输出当前步骤的回答：
"""


class MyPlanner:
    """负责调用 LLM 生成计划，并把文本安全解析为 ``list[str]``。"""

    def __init__(
        self,
        llm: HelloAgentsLLM,
        prompt_template: str = DEFAULT_PLANNER_PROMPT,
        system_prompt: Optional[str] = None,
    ):
        self.llm = llm
        self.prompt_template = prompt_template
        self.system_prompt = system_prompt
        self.last_raw_response = ""
        self.last_error: Optional[str] = None

    def plan(self, question: str, **kwargs: Any) -> List[str]:
        """生成并解析计划；失败时返回空列表，让上层 Agent 统一终止任务。"""
        print("\n--- 正在生成计划 ---")
        self.last_error = None

        try:
            prompt = self.prompt_template.format(question=question)
            self.last_raw_response = self._invoke(prompt, **kwargs)
            plan = self.parse_plan(self.last_raw_response)
        except Exception as exc:  # LLM、模板格式化等运行时错误
            self.last_error = f"生成计划失败：{exc}"
            print(f"❌ {self.last_error}")
            return []

        if not plan:
            self.last_error = "模型输出中没有可解析的非空 Python 字符串列表"
            print(f"❌ 计划解析失败：{self.last_error}")
            print(f"原始响应：{self.last_raw_response}")
            return []

        print("✅ 计划生成成功：")
        for index, step in enumerate(plan, 1):
            print(f"  {index}. {step}")
        return plan

    def _invoke(self, prompt: str, **kwargs: Any) -> str:
        """调用 LLM，并在配置时附加系统提示词。"""
        messages: List[Dict[str, str]] = []
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})
        messages.append({"role": "user", "content": prompt})
        return self.llm.invoke(messages, **kwargs) or ""

    @staticmethod
    def parse_plan(response_text: str) -> List[str]:
        """从 LLM 输出中安全提取 Python 列表。

        优先解析文档要求的 `````python`` 代码块；为了容忍模型偶尔省略代码块，
        还会依次尝试完整响应和其中第一个方括号片段。这里使用
        ``ast.literal_eval`` 而不是危险的 ``eval``，因此不会执行模型生成的代码。
        """
        text = response_text.strip()
        if not text:
            return []

        candidates: List[str] = []

        # 匹配 ```python [...] ```，并兼容模型只输出 ``` [...] ``` 的情况。
        fenced_blocks = re.findall(
            r"```(?:python)?\s*(.*?)```",
            text,
            flags=re.IGNORECASE | re.DOTALL,
        )
        candidates.extend(block.strip() for block in fenced_blocks)

        # 模型严格遵守要求、只输出列表时，完整文本本身就是候选值。
        candidates.append(text)

        # 模型在列表前后补充说明时，提取最外层的方括号内容作为兜底。
        bracket_match = re.search(r"\[.*\]", text, flags=re.DOTALL)
        if bracket_match:
            candidates.append(bracket_match.group(0))

        # 去重可以避免同一个候选被 literal_eval 重复解析。
        seen = set()
        for candidate in candidates:
            if not candidate or candidate in seen:
                continue
            seen.add(candidate)

            try:
                value = ast.literal_eval(candidate)
            except (ValueError, SyntaxError):
                continue

            # 计划必须是非空字符串列表；数字、字典或空步骤都会被拒绝。
            if (
                isinstance(value, list)
                and value
                and all(isinstance(step, str) and step.strip() for step in value)
            ):
                return [step.strip() for step in value]

        return []


class MyExecutor:
    """按照 Planner 给出的顺序执行步骤，并维护步骤级历史。"""

    def __init__(
        self,
        llm: HelloAgentsLLM,
        prompt_template: str = DEFAULT_EXECUTOR_PROMPT,
        system_prompt: Optional[str] = None,
    ):
        self.llm = llm
        self.prompt_template = prompt_template
        self.system_prompt = system_prompt
        self.execution_history: List[Dict[str, Any]] = []

    def execute(self, question: str, plan: List[str], **kwargs: Any) -> str:
        """逐项执行计划，返回最后一个步骤的结果作为最终答案。"""
        self.execution_history = []
        final_answer = ""

        print("\n--- 正在执行计划 ---")
        for index, current_step in enumerate(plan, 1):
            print(f"\n-> 执行步骤 {index}/{len(plan)}：{current_step}")

            # 每一步都会看到此前所有步骤的结果，后面的步骤因而可以复用中间结论。
            history_text = self._format_history()
            try:
                prompt = self.prompt_template.format(
                    question=question,
                    plan=plan,
                    history=history_text,
                    current_step=current_step,
                )
                result = self._invoke(prompt, **kwargs)
            except Exception as exc:
                # 出错后停止后续执行，因为后续步骤往往依赖当前步骤的结果。
                result = f"执行步骤 {index} 失败：{exc}"
                self._record(index, current_step, result, status="failed")
                print(f"❌ {result}")
                return result

            self._record(index, current_step, result, status="completed")
            final_answer = result
            print(f"✅ 步骤 {index} 完成：{result}")

        return final_answer

    def _invoke(self, prompt: str, **kwargs: Any) -> str:
        """构造标准消息并调用 LLM。"""
        messages: List[Dict[str, str]] = []
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})
        messages.append({"role": "user", "content": prompt})
        return self.llm.invoke(messages, **kwargs) or ""

    def _format_history(self) -> str:
        """把结构化执行记录转换成适合放入提示词的文本。"""
        if not self.execution_history:
            return "无"

        sections = []
        for record in self.execution_history:
            sections.append(
                f"步骤 {record['index']}：{record['step']}\n"
                f"结果：{record['result']}"
            )
        return "\n\n".join(sections)

    def _record(
        self,
        index: int,
        step: str,
        result: str,
        status: str,
    ) -> None:
        """保存单步执行结果。"""
        self.execution_history.append(
            {
                "index": index,
                "step": step,
                "result": result,
                "status": status,
            }
        )


class MyPlanAndSolveAgent(PlanAndSolveAgent):
    """先生成结构化计划，再逐步执行的自定义 Agent。"""

    def __init__(
        self,
        name: str,
        llm: HelloAgentsLLM,
        system_prompt: Optional[str] = None,
        config: Optional[Config] = None,
        custom_prompts: Optional[Dict[str, str]] = None,
    ):
        """初始化 Plan-and-Solve Agent。

        ``custom_prompts`` 可以只提供 ``planner`` 或 ``executor``，另一项自动使用
        默认模板，避免部分定制时出现 KeyError。
        """
        custom_prompts = custom_prompts or {}
        unknown_keys = set(custom_prompts) - {"planner", "executor"}
        if unknown_keys:
            unknown = ", ".join(sorted(unknown_keys))
            raise ValueError(f"custom_prompts 包含未知阶段：{unknown}")

        planner_prompt = custom_prompts.get("planner", DEFAULT_PLANNER_PROMPT)
        executor_prompt = custom_prompts.get("executor", DEFAULT_EXECUTOR_PROMPT)

        # 先完成框架父类初始化以复用标准 Agent 状态，再用本文件中更健壮、注释更
        # 完整的 Planner 和 Executor 替换父类默认组件。
        super().__init__(
            name=name,
            llm=llm,
            system_prompt=system_prompt,
            config=config,
            custom_prompts={
                "planner": planner_prompt,
                "executor": executor_prompt,
            },
        )
        self.planner = MyPlanner(llm, planner_prompt, system_prompt)
        self.executor = MyExecutor(llm, executor_prompt, system_prompt)
        self.last_plan: List[str] = []

    def run(self, input_text: str, **kwargs: Any) -> str:
        """生成计划、执行计划，并把最终结果写入 Agent 对话历史。"""
        print(f"\n🤖 {self.name} 开始处理问题：{input_text}")

        self.last_plan = self.planner.plan(input_text, **kwargs)
        if not self.last_plan:
            final_answer = "无法生成有效的行动计划，任务终止。"
            self._save_history(input_text, final_answer)
            print(f"\n❌ {final_answer}")
            return final_answer

        final_answer = self.executor.execute(input_text, self.last_plan, **kwargs)
        self._save_history(input_text, final_answer)
        print(f"\n✅ {self.name} 任务完成，最终答案：{final_answer}")
        return final_answer

    def _save_history(self, input_text: str, final_answer: str) -> None:
        """统一保存用户问题和最终回答，确保成功、失败分支行为一致。"""
        self.add_message(Message(input_text, "user"))
        self.add_message(Message(final_answer, "assistant"))

    def get_execution_history(self) -> List[Dict[str, Any]]:
        """返回当前任务的步骤执行记录副本。"""
        return [record.copy() for record in self.executor.execution_history]


__all__ = [
    "DEFAULT_EXECUTOR_PROMPT",
    "DEFAULT_PLANNER_PROMPT",
    "MyExecutor",
    "MyPlanAndSolveAgent",
    "MyPlanner",
]
