"""OpenAI function-calling tool definitions for DuiZhang."""

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "evaluate_couplet",
            "description": "Evaluate a couplet generation result using rule-based metrics.",
            "parameters": {
                "type": "object",
                "properties": {
                    "input_line": {"type": "string", "description": "The input couplet line."},
                    "expected": {"type": "string", "description": "The expected matching line."},
                    "generated": {"type": "string", "description": "The model-generated line."},
                },
                "required": ["input_line", "expected", "generated"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_models",
            "description": "List available Ollama models.",
            "parameters": {
                "type": "object",
                "properties": {},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "generate_couplet",
            "description": "Generate a couplet line using a specified model.",
            "parameters": {
                "type": "object",
                "properties": {
                    "model": {"type": "string", "description": "The Ollama model name."},
                    "input_line": {"type": "string", "description": "The input couplet line."},
                    "direction": {"type": "string", "enum": ["first_to_second", "second_to_first"], "description": "Generation direction."},
                },
                "required": ["model", "input_line"],
            },
        },
    },
]


def dispatch(tool_name: str, arguments: dict) -> dict:
    """Dispatch a tool call to the appropriate handler.

    Args:
        tool_name: The name of the tool to call.
        arguments: The arguments for the tool.

    Returns:
        The result of the tool call.
    """
    if tool_name == "evaluate_couplet":
        from .evaluator.metrics import RuleBasedMetrics
        metrics = RuleBasedMetrics.compute_all(
            arguments["input_line"],
            arguments["expected"],
            arguments["generated"],
        )
        base = RuleBasedMetrics.compute_base(
            arguments["input_line"],
            arguments["expected"],
            arguments["generated"],
        )
        return {"success": True, "metrics": {**metrics, **base}}

    elif tool_name == "list_models":
        from .core.ollama_client import OllamaClient
        client = OllamaClient()
        return {"success": True, "models": client.list_models()}

    elif tool_name == "generate_couplet":
        import ollama
        model = arguments["model"]
        input_line = arguments["input_line"]
        direction = arguments.get("direction", "first_to_second")
        if direction == "first_to_second":
            prompt = f"你是中国古代对联专家。请根据给定的上联创作一个工整的下联。上联：{input_line}"
        else:
            prompt = f"你是中国古代对联专家。请根据给定的下联创作一个工整的上联。下联：{input_line}"
        response = ollama.chat(model=model, messages=[{"role": "user", "content": prompt}], stream=False)
        return {"success": True, "generated": response["message"]["content"]}

    return {"success": False, "error": f"Unknown tool: {tool_name}"}
