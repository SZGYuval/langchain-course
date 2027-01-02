"""Adapt Ollama's JSON schema output to LangChain's tool-call protocol."""

import json
from uuid import uuid4

from langchain_core.messages import AIMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableLambda
from langchain_core.utils.function_calling import convert_to_openai_tool
from langchain_ollama import ChatOllama


class QwenTools(ChatOllama):
    """Offer search and the response schema as mutually exclusive tool calls."""

    def bind_tools(self, tools, **kwargs):
        functions = [convert_to_openai_tool(t)["function"] for t in tools]

        def choose_tool(messages):
            searched = any(
                isinstance(m, ToolMessage) and m.name == "search" for m in messages
            )
            available = [
                f for f in functions if not (searched and f["name"] == "search")
            ]
            choices = [
                {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string", "enum": [f["name"]]},
                        "arguments": f["parameters"],
                    },
                    "required": ["name", "arguments"],
                }
                for f in available
            ]
            schema = {
                "type": "object",
                "properties": {"call": {"oneOf": choices}},
                "required": ["call"],
            }
            instructions = (
                "Choose the next tool. Return JSON with a call containing name and arguments. "
                "Available tools: " + json.dumps(available)
            )
            reply = self.invoke(
                [SystemMessage(content=instructions), *messages], format=schema
            )
            call = json.loads(reply.text)["call"]
            if call["name"] not in {f["name"] for f in available}:
                raise ValueError("Qwen selected an unavailable tool")
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": call["name"],
                        "args": call["arguments"],
                        "id": str(uuid4()),
                    }
                ],
                usage_metadata=reply.usage_metadata,
            )

        return RunnableLambda(choose_tool)
