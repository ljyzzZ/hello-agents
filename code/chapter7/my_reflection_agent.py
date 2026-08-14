"""7.4.3：自定义 Reflection Agent。

Reflection（反思）范式把一次任务拆成三个阶段：

1. initial：先生成一个初始答案；
2. reflect：审查当前答案并给出改进建议；
3. refine：根据建议生成更好的答案。

本文件没有直接修改 ``hello_agents`` 包，而是继承框架提供的
``ReflectionAgent``。这样既保留了统一的 Agent 历史记录接口，也能清楚展示
反思循环的核心实现。
"""

from typing import Any, Dict, List, Optional

from hello_agents import Config, HelloAgentsLLM, Message, ReflectionAgent


# 三类提示词分别对应“初次执行、反思、改进”三个阶段。
# 花括号中的名称是 format() 占位符，运行时会被真实任务、答案和反馈替换。
DEFAULT_PROMPTS: Dict[str, str] = {
    "initial": """
请根据以下要求完成任务：

任务：{task}

请提供一个完整、准确的回答。
""",
    "reflect": """
请仔细审查以下回答，并找出可能的问题或改进空间：

# 原始任务：
{task}

# 当前回答：
{content}

请分析这个回答的质量，指出不足之处，并提出具体的改进建议。
如果回答已经很好，请回答“无需改进”。
""",
    "refine": """
请根据反馈意见改进你的回答：

# 原始任务：
{task}

# 上一轮回答：
{last_attempt}

# 反馈意见：
{feedback}

请提供一个改进后的完整回答。
""",
}


class MyReflectionAgent(ReflectionAgent):
    """通过“生成 → 反思 → 改进”循环迭代答案的自定义 Agent。"""

    def __init__(
        self,
        name: str,
        llm: HelloAgentsLLM,
        system_prompt: Optional[str] = None,
        config: Optional[Config] = None,
        max_iterations: int = 3,
        custom_prompts: Optional[Dict[str, str]] = None,
    ):
        """初始化反思 Agent。

        Args:
            name: Agent 名称。
            llm: HelloAgentsLLM 或具备相同 ``invoke`` 接口的对象。
            system_prompt: 可选的系统提示词，每次调用 LLM 时都会携带。
            config: HelloAgents 的通用配置。
            max_iterations: 最多执行多少轮“反思 + 改进”。设为 0 时只生成初稿。
            custom_prompts: 自定义提示词，可以只覆盖 ``initial``、``reflect``、
                ``refine`` 中的一部分，未提供的部分继续使用默认模板。
        """
        if max_iterations < 0:
            raise ValueError("max_iterations 不能小于 0")

        # 使用“默认值 + 用户覆盖”的合并方式。相比直接替换整个字典，这种方式允许
        # 调用方只定制一个阶段，而不必重复提供其余两个模板。
        prompts = DEFAULT_PROMPTS.copy()
        if custom_prompts:
            unknown_keys = set(custom_prompts) - set(DEFAULT_PROMPTS)
            if unknown_keys:
                unknown = ", ".join(sorted(unknown_keys))
                raise ValueError(f"custom_prompts 包含未知阶段：{unknown}")
            prompts.update(custom_prompts)

        # 父类初始化负责保存 name、llm、system_prompt、config 和对话历史。
        # 这里把合并后的模板传给父类，保证该对象仍兼容框架原有能力。
        super().__init__(
            name=name,
            llm=llm,
            system_prompt=system_prompt,
            config=config,
            max_iterations=max_iterations,
            custom_prompts=prompts,
        )

        self.max_iterations = max_iterations
        self.prompts = prompts

        # 保存本次 run() 的内部轨迹，方便调试或观察答案如何逐轮变化。
        # 这与 Agent 的 _history 不同：_history 只保存用户问题和最终答案。
        self.reflection_history: List[Dict[str, Any]] = []

    def run(self, input_text: str, **kwargs: Any) -> str:
        """执行一次完整的反思任务并返回最终答案。"""
        print(f"\n🤖 {self.name} 开始处理任务：{input_text}")

        # 每个新任务都有独立的反思轨迹，避免上一任务的中间结果污染本次任务。
        self.reflection_history = []

        # 第一步：只根据原始任务生成初稿。
        print("\n--- 正在生成初始答案 ---")
        initial_prompt = self._format_prompt("initial", task=input_text)
        current_answer = self._invoke(initial_prompt, **kwargs)
        self._record("initial", current_answer, iteration=0)

        # 一轮迭代包含一次 reflect；只有确实需要改进时才继续执行 refine。
        for iteration in range(1, self.max_iterations + 1):
            print(f"\n--- 第 {iteration}/{self.max_iterations} 轮反思 ---")

            reflect_prompt = self._format_prompt(
                "reflect",
                task=input_text,
                content=current_answer,
            )
            feedback = self._invoke(reflect_prompt, **kwargs)
            self._record("reflection", feedback, iteration=iteration)

            # 反思模型明确认为答案合格时提前结束，节省一次不必要的 LLM 调用。
            if self._is_satisfied(feedback):
                print("✅ 当前答案无需改进，提前结束迭代。")
                break

            print("-> 根据反馈改进答案...")
            refine_prompt = self._format_prompt(
                "refine",
                task=input_text,
                last_attempt=current_answer,
                feedback=feedback,
            )
            current_answer = self._invoke(refine_prompt, **kwargs)
            self._record("refinement", current_answer, iteration=iteration)

        # 框架级历史只记录用户输入和最终输出，保持与其他 Agent 的接口一致。
        self.add_message(Message(input_text, "user"))
        self.add_message(Message(current_answer, "assistant"))
        print(f"\n✅ {self.name} 任务完成")
        return current_answer

    def _invoke(self, prompt: str, **kwargs: Any) -> str:
        """构造标准消息并调用 LLM。

        ``system_prompt`` 是 Agent 的长期行为约束，而 ``prompt`` 是当前反思阶段的
        具体任务。二者使用不同角色发送，避免把系统约束混入用户内容。
        """
        messages: List[Dict[str, str]] = []
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})
        messages.append({"role": "user", "content": prompt})

        # 某些兼容客户端可能在无内容时返回 None，因此统一转换为空字符串。
        return self.llm.invoke(messages, **kwargs) or ""

    def _format_prompt(self, stage: str, **values: str) -> str:
        """填充阶段提示词，并把占位符错误转换成容易定位的异常。"""
        try:
            return self.prompts[stage].format(**values)
        except KeyError as exc:
            missing = exc.args[0]
            raise ValueError(
                f"{stage!r} 提示词引用了未提供的占位符：{missing!r}"
            ) from exc

    @staticmethod
    def _is_satisfied(feedback: str) -> bool:
        """判断反思结果是否表示“答案已经合格”。"""
        normalized = feedback.strip().lower()
        return (
            "无需改进" in feedback
            or "no need for improvement" in normalized
        )

    def _record(self, stage: str, content: str, iteration: int) -> None:
        """记录一个内部执行阶段，供测试、调试和教学观察使用。"""
        self.reflection_history.append(
            {
                "stage": stage,
                "iteration": iteration,
                "content": content,
            }
        )

    def get_reflection_history(self) -> List[Dict[str, Any]]:
        """返回反思轨迹的浅拷贝，防止调用方直接修改内部列表。"""
        return [record.copy() for record in self.reflection_history]


__all__ = ["DEFAULT_PROMPTS", "MyReflectionAgent"]
