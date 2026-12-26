# Food Orders · Menu and paper prompts

Start with **standard.txt**. It is the full system prompt, including the menu, output format and an example. Use it once at the start of each independent conversation. The user messages contain the original order and, when present, the amendment. The expected output is the complete final order as JSON.

Writing your own prompt? **menu.json** contains the same menu by category, including item names, descriptions, sizes and removable ingredients. Keep the menu available to the model. The paper prompts already include it.

## Choose one method

| File | Experiment | Conversation |
|---|---|---|
| `standard.txt` | E1 | Send the order and amendment as separate user messages in one request. |
| `two_step.txt` | E2 | Send the order first. Append the model’s own reply as an assistant message, then send the amendment. The system text matches E1. |
| `simulated_fc.txt` | E3 | Between the order and amendment, insert the recorded initial order as an assistant message. Ask for JSON operations, then execute them to get the final order. |
| `native_fc.txt` | E5 | Use the same initial order and supply the tool definitions separately. Execute the returned tool calls in order. |
| `clarification.txt` | E6 and E7 | Combine the utterances in one user message. Allow one request for missing slots. Append the question as an assistant message and the resolver’s answer as a user message, then request the final order. |

For an unchanged order, omit the amendment and any recorded initial order. Two-step stops after the first response. Both function-calling methods start from an empty order and add the requested items.

Native tool schemas are in `tools_openai.json` (also the DeepInfra format), `tools_anthropic.json` and `tools_google.json`. Use the format supported by your model. The simulated method needs no native tool API.

## Build the standard messages

Run this from the directory containing the prompt files. The utterances are from the accompanying presentation.

```python
from pathlib import Path

messages = [
    {"role": "system", "content": Path("standard.txt").read_text(encoding="utf-8")},
    {"role": "user", "content": "I’ll have a cheeseburger, large fries, and a large Coca-Cola."},
    {"role": "user", "content": "Wait, I’ll have a Sprite instead."},
]
```

The model should return a cheeseburger, large fries and a large Sprite. Send only the messages to the model. Keep example IDs, reference answers, annotations and edit parameters outside the conversation.

The repository command `python -m amendmentbench export --prompt simulated_fc --output inputs` prepares the corresponding messages for all targeted examples. The repository guide lives in `docs/EVALUATION.md`. The prompt resources come from the original MIT-licensed implementation by Simon Benigeri and Larry Birnbaum.
