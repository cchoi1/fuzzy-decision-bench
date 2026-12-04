"""YC-Bench canonical tool-calling agent.

This agent mirrors upstream YC-Bench's agent/runtime message structure: a
canonical system prompt, a canonical per-turn user context, and a single
``run_command`` tool through which the model executes ``yc-bench`` CLI
commands. The command executor is supplied by the YC-Bench environment adapter.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List

from .prompt import SYSTEM_PROMPT


RUN_COMMAND_TOOL = {
    "type": "function",
    "function": {
        "name": "run_command",
        "description": (
            "Execute one benchmark CLI command inside the sandbox "
            "and return structured execution output."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "The full yc-bench CLI command to execute.",
                }
            },
            "required": ["command"],
        },
    },
}


class YCBenchCanonicalAgent:
    """LLM agent with canonical YC-Bench prompt/tool semantics."""

    def __init__(
        self,
        llm_client: Any,
        model: str = "gpt-5.5",
        temperature: float = 0.0,
        *,
        history_keep_rounds: int = 20,
    ) -> None:
        self._client = llm_client
        self._model = model
        self._temperature = temperature
        self._history_keep_rounds = history_keep_rounds
        self._messages: List[Dict[str, Any]] = []
        self._scratchpad: str | None = None

        self.last_prompt = ""
        self.last_response = ""
        self.last_reasoning = ""
        self.last_prompt_tokens = 0
        self.last_messages_sent: List[Dict[str, Any]] = []
        self.last_system_prompt = ""
        self.last_tool_calls: List[Dict[str, Any]] = []
        self.total_input_tokens = 0
        self.total_output_tokens = 0

    @property
    def name(self) -> str:
        return f"yc_bench_canonical({self._model})"

    @property
    def messages(self) -> List[Dict[str, Any]]:
        return self._messages

    def on_episode_start(self, initial_state: Dict[str, Any], env: Any) -> None:
        self._messages = []
        self._scratchpad = initial_state.get("scratchpad") or None
        self.last_prompt = ""
        self.last_response = ""
        self.last_reasoning = ""
        self.last_messages_sent = []
        self.last_system_prompt = ""
        self.last_tool_calls = []
        self.total_input_tokens = 0
        self.total_output_tokens = 0

    def run_turn(
        self,
        *,
        user_input: str,
        scratchpad: str | None,
        command_executor: Any,
    ) -> Dict[str, Any]:
        """Run one canonical YC-Bench LLM turn."""
        self._scratchpad = scratchpad
        self._proactive_truncate()
        self._messages.append({"role": "user", "content": user_input})

        system_prompt = SYSTEM_PROMPT
        if scratchpad:
            system_prompt = system_prompt + f"\n\n## Your Scratchpad Notes\n{scratchpad}"
        messages = [{"role": "system", "content": system_prompt}] + self._messages

        response = self._client.chat(
            messages,
            tools=[RUN_COMMAND_TOOL],
            tool_choice="auto",
        )
        self.last_prompt = user_input
        self.last_response = response.content
        self.last_reasoning = response.reasoning or ""
        self.last_prompt_tokens = response.input_tokens
        self.total_input_tokens += response.input_tokens
        self.total_output_tokens += response.output_tokens
        self.last_messages_sent = json.loads(json.dumps(messages, default=str))
        self.last_system_prompt = system_prompt

        tool_calls = response.tool_calls or []
        self.last_tool_calls = json.loads(json.dumps(tool_calls, default=str))
        tool_calls_made = []
        resume_payload = None

        if tool_calls:
            assistant_msg = {
                "role": "assistant",
                "content": response.content,
                "tool_calls": [
                    {
                        "id": self._tool_call_id(tc, idx),
                        "type": "function",
                        "function": {
                            "name": self._tool_call_function(tc).get("name", ""),
                            "arguments": self._tool_call_function(tc).get("arguments", "{}"),
                        },
                    }
                    for idx, tc in enumerate(tool_calls)
                ],
            }
            if response.reasoning:
                assistant_msg["reasoning_content"] = response.reasoning
            self._messages.append(assistant_msg)

            for idx, tc in enumerate(tool_calls):
                fn = self._tool_call_function(tc)
                try:
                    args = json.loads(fn.get("arguments") or "{}")
                    command = args.get("command", "")
                except (TypeError, json.JSONDecodeError):
                    command = ""
                raw_result = command_executor(command)
                normalized = self._normalize_result(raw_result, command)
                tool_result_str = json.dumps(normalized)
                tool_calls_made.append({
                    "command": command,
                    "result": tool_result_str,
                    "raw_result": normalized,
                })
                if command.startswith("yc-bench sim resume") and normalized.get("ok"):
                    try:
                        payload = json.loads(normalized.get("stdout") or "{}")
                        if isinstance(payload, dict):
                            resume_payload = payload
                    except json.JSONDecodeError:
                        pass
                self._messages.append({
                    "role": "tool",
                    "tool_call_id": self._tool_call_id(tc, idx),
                    "content": tool_result_str,
                })

            commands = [tc["command"] for tc in tool_calls_made]
            final_output = f"Executed {len(tool_calls)} tool call(s): {', '.join(commands)}"
        else:
            assistant_msg = {"role": "assistant", "content": response.content or ""}
            if response.reasoning:
                assistant_msg["reasoning_content"] = response.reasoning
            self._messages.append(assistant_msg)
            final_output = response.content or ""

        return {
            "final_output": final_output,
            "tool_calls": tool_calls_made,
            "checkpoint_advanced": resume_payload is not None,
            "resume_payload": resume_payload,
            "prompt_tokens": response.input_tokens,
            "completion_tokens": response.output_tokens,
            "messages_sent": self.last_messages_sent,
        }

    def _proactive_truncate(self) -> None:
        user_indices = [
            idx for idx, message in enumerate(self._messages)
            if message.get("role") == "user"
        ]
        if len(user_indices) <= self._history_keep_rounds:
            return
        cutoff = user_indices[-self._history_keep_rounds]
        marker = {
            "role": "user",
            "content": (
                f"[Earlier turns removed. Only the last {self._history_keep_rounds} "
                "turns are retained in this context window.]"
            ),
        }
        self._messages = [marker] + self._messages[cutoff:]

    @staticmethod
    def _tool_call_id(tool_call: Any, idx: int) -> str:
        if isinstance(tool_call, dict):
            return str(tool_call.get("id") or f"call_{idx}")
        return str(getattr(tool_call, "id", None) or f"call_{idx}")

    @staticmethod
    def _tool_call_function(tool_call: Any) -> Dict[str, Any]:
        if isinstance(tool_call, dict):
            fn = tool_call.get("function") or {}
            return fn if isinstance(fn, dict) else {}
        fn = getattr(tool_call, "function", None)
        if fn is None:
            return {}
        return {
            "name": getattr(fn, "name", ""),
            "arguments": getattr(fn, "arguments", "{}"),
        }

    @staticmethod
    def _normalize_result(raw_result: Any, command: str) -> Dict[str, Any]:
        if isinstance(raw_result, dict):
            return {
                "ok": bool(raw_result.get("ok", False)),
                "exit_code": int(raw_result.get("exit_code", 1)),
                "stdout": str(raw_result.get("stdout", "")),
                "stderr": str(raw_result.get("stderr", "")),
                "sim_time": raw_result.get("sim_time"),
                "command": str(raw_result.get("command", command)),
            }
        return {
            "ok": False,
            "exit_code": 1,
            "stdout": "",
            "stderr": str(raw_result),
            "sim_time": None,
            "command": command,
        }


__all__ = ["YCBenchCanonicalAgent", "RUN_COMMAND_TOOL"]
