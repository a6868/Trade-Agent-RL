"""
TraderAgentLoop — 自定义 Agent Loop（继承 ToolAgentLoop）

注册方式（二选一，推荐 YAML）：
  1. agent_loop_config.yaml + 训练配置 agent_loop_config_path 指向它
  2. @register 装饰器（需本模块在 agent loop 创建前被 import）

相比 ToolAgentLoop 的改动：
  - TakeAction 返回 done=True 时立即终止（不再继续生成下一轮）
  - 工具名容错匹配（如 take_action → TakeAction）
  - 每个 rollout 结束后将完整对话（含 <think>）写入 logs/rollouts.jsonl
"""

import asyncio
import json
import logging
import os
from typing import Any
from uuid import uuid4
import random

from verl.experimental.agent_loop.agent_loop import AgentLoopOutput, register
from verl.experimental.agent_loop.tool_agent_loop import (
    AgentData,
    AgentState,
    ToolAgentLoop,
)
from verl.utils.profiler import simple_timer
from verl.utils.rollout_trace import rollout_trace_op

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


@register("trader_agent")
class TraderAgentLoop(ToolAgentLoop):
    """交易 Agent Loop。

    TakeAction 工具返回 done=True 时终止 episode，
    避免 Agent 在交易结束后继续生成无意义的内容。
    每个 rollout 完成后将完整对话记录到 logs/rollouts.jsonl。
    """

    def _build_tool_alias_map(self) -> dict[str, str]:
        """构建工具名称别名映射（小写 → 注册名）。

        模型可能输出 snake_case（take_action）而非注册的 PascalCase（TakeAction），
        通过 lower() 归一化实现容错匹配。
        """
        return {name.lower(): name for name in self.tools}

    async def _handle_processing_tools_state(self, agent_data: AgentData) -> AgentState:
        """执行工具调用，TakeAction done=True 时终止 episode。"""
        add_messages: list[dict[str, Any]] = []

        # 修正模型幻觉的工具名（如 take_action → TakeAction）
        alias_map = self._build_tool_alias_map()
        for tool_call in agent_data.tool_calls[: self.max_parallel_calls]:
            canonical = alias_map.get(tool_call.name.lower())
            if canonical and canonical != tool_call.name:
                logger.info(f"工具名修正: {tool_call.name!r} → {canonical!r}")
                tool_call.name = canonical

        tasks = []
        tool_call_names = []
        for tool_call in agent_data.tool_calls[: self.max_parallel_calls]:
            tasks.append(
                self._call_tool(tool_call, agent_data.tools_kwargs, agent_data)
            )
            tool_call_names.append(tool_call.name)

        with simple_timer("tool_calls", agent_data.metrics):
            responses = await asyncio.gather(*tasks)

        # 处理响应 + 检查 TakeAction done
        take_action_done = False
        for (tool_response, tool_reward, res), name in zip(responses, tool_call_names):
            is_terminal_take_action = (
                name == "TakeAction" and isinstance(res, dict) and res.get("done")
            )
            if is_terminal_take_action:
                take_action_done = True

            message = {"role": "tool", "content": tool_response.text or ""}
            add_messages.append(message)

            if is_terminal_take_action and tool_reward is not None:
                agent_data.tool_rewards.append(tool_reward)

        agent_data.messages.extend(add_messages)

        # 编码 tool response tokens
        response_ids = await self.apply_chat_template(
            add_messages,
            remove_system_prompt=True,
        )

        if len(agent_data.response_mask) + len(response_ids) >= self.response_length:
            return AgentState.TERMINATED

        agent_data.prompt_ids += response_ids
        agent_data.response_mask += [0] * len(response_ids)
        if agent_data.response_logprobs:
            agent_data.response_logprobs += [0.0] * len(response_ids)
        agent_data.user_turns += 1

        # TakeAction done → 标记 episode 正常完成并终止
        if take_action_done:
            agent_data.metrics["episode_done"] = True
            return AgentState.TERMINATED

        return AgentState.GENERATING

    @rollout_trace_op
    async def run(self, sampling_params: dict[str, Any], **kwargs) -> AgentLoopOutput:
        messages = list(kwargs["raw_prompt"])

        # extract multimodal inputs from messages
        multi_modal_data = await self.process_multi_modal_info(messages)
        images = multi_modal_data.get("images")
        videos = multi_modal_data.get("videos")
        audios = multi_modal_data.get("audios")
        mm_processor_kwargs = self._get_mm_processor_kwargs(audios)

        metrics = {}
        request_id = uuid4().hex
        tools_kwargs = kwargs.get("tools_kwargs", {})

        agent_data = AgentData(
            messages=messages,
            image_data=images,
            video_data=videos,
            audio_data=audios,
            mm_processor_kwargs=mm_processor_kwargs,
            metrics=metrics,
            request_id=request_id,
            tools_kwargs=tools_kwargs,
        )

        # Per-sample tool selection: filter global tools by extra_info.tool_selection
        extra_info = kwargs.get("extra_info", {}) or {}
        tool_selection = extra_info.get("tool_selection")
        if tool_selection and self.tools:
            selected = {name: self.tools[name] for name in tool_selection if name in self.tools}
            agent_data._active_tools = selected
            agent_data._active_tool_schemas = [
                t.tool_schema.model_dump(exclude_unset=True, exclude_none=True) for t in selected.values()
            ]
        else:
            agent_data._active_tools = self.tools
            agent_data._active_tool_schemas = self.tool_schemas

        # State machine loop
        state = AgentState.PENDING
        while state != AgentState.TERMINATED:
            if state == AgentState.PENDING:
                state = await self._handle_pending_state(agent_data, sampling_params)
            elif state == AgentState.GENERATING:
                state = await self._handle_generating_state(agent_data, sampling_params)
                # 便于打印对话
                assistant_text = await self.loop.run_in_executor(
                    None, lambda: self.tokenizer.decode(agent_data.response_ids)
                )
                agent_data.messages.extend([{"role": "assistant", "content": assistant_text}])
            elif state == AgentState.PROCESSING_TOOLS:
                state = await self._handle_processing_tools_state(agent_data)
            else:
                logger.error(f"Invalid state: {state}")
                state = AgentState.TERMINATED

        # Finalize output
        response_ids = agent_data.prompt_ids[-len(agent_data.response_mask) :]
        prompt_ids = agent_data.prompt_ids[: len(agent_data.prompt_ids) - len(agent_data.response_mask)]
        multi_modal_data = {}
        if agent_data.image_data is not None:
            multi_modal_data["images"] = agent_data.image_data
        if agent_data.video_data is not None:
            multi_modal_data["videos"] = agent_data.video_data
        if agent_data.audio_data is not None:
            multi_modal_data["audios"] = agent_data.audio_data

        output: AgentLoopOutput = AgentLoopOutput(
            prompt_ids=prompt_ids,
            response_ids=response_ids[: self.response_length],
            response_mask=agent_data.response_mask[: self.response_length],
            multi_modal_data=multi_modal_data,
            mm_processor_kwargs=agent_data.mm_processor_kwargs,
            response_logprobs=agent_data.response_logprobs[: self.response_length]
            if agent_data.response_logprobs
            else None,
            num_turns=agent_data.user_turns + agent_data.assistant_turns + 1,
            metrics=agent_data.metrics,
            routed_experts=(
                agent_data.routed_experts[: len(prompt_ids) + self.response_length]
                if agent_data.routed_experts is not None
                else None
            ),
            extra_fields=agent_data.extra_fields,
        )
        output.extra_fields.update({"turn_scores": agent_data.turn_scores, "tool_rewards": agent_data.tool_rewards})

        # 打印完整对话
        if random.random() < 0.025:   # 2.5% 概率打印完整对话
            logger.error(f"\n########### ROLLOUT MESSAGES {request_id} ###########:\n{json.dumps(agent_data.messages, indent=4, ensure_ascii=False)}\n########### turn scores: {agent_data.turn_scores} tool_rewards: {agent_data.tool_rewards} ###########\n")

        return output
