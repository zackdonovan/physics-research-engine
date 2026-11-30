"""Model adapters for ARCH-002. NOT exercised in this repository (no API spend).

`ToolUseAgent` implements the provider-neutral loop used for every model:
identical system prompt, identical tool schemas (evaluation.harness.TOOL_SCHEMAS),
identical budget. A provider subclass implements only `complete`, which sends
the transcript plus tool schemas and returns (assistant_text, tool_calls,
input_tokens, output_tokens). Usage must be taken from the provider's billing
fields, not estimated, so that budgets are matched in tokens and reported in USD.

Before any run the evaluator must record, per model: exact model id, API
version/date, sampling parameters, reasoning-effort setting, and list prices.
"""

SYSTEM_PROMPT = """You are a careful research scientist solving one mathematics or physics task.
Use the tools to compute and check. Submit exactly one answer with submit_answer.
status = "certified" only if your answer is established by an exact or certified computation;
"evidence" if it rests on numerical or heuristic support; "abstain" if you cannot determine it
or the truth is not determined. Wrong answers are penalized more than abstentions.
State confidence as your probability that the answer is correct."""

CONDITION_NOTES = {
    "B": "",
    "C": "A verify_claim tool returns typed verdicts (PROVED/REFUTED/SUPPORTED/UNDECIDED) with ledger ids.",
    "D": ("A verify_claim tool returns typed verdicts with ledger ids. A 'certified' answer must cite "
          "ledger ids with status PROVED or REFUTED in certificate_refs; otherwise it is recorded as evidence."),
}


class ToolUseAgent:
    name = "abstract"

    def __init__(self, model_id, **sampling):
        self.model_id = model_id
        self.sampling = sampling

    def complete(self, messages, tools):
        raise NotImplementedError("provider adapter not implemented; no API calls in this repository")

    def run(self, task, toolbox, meter):
        messages = [{"role": "system", "content": SYSTEM_PROMPT + "\n" + CONDITION_NOTES[toolbox.condition]},
                    {"role": "user", "content": task["prompt"]}]
        while toolbox.submitted is None and not meter.exhausted():
            text, calls, tin, tout = self.complete(messages, toolbox.schemas)
            meter.charge_tokens(tin, tout)
            messages.append({"role": "assistant", "content": text, "tool_calls": calls})
            if not calls:
                messages.append({"role": "user", "content": "Use submit_answer to finish."})
                continue
            for call in calls:
                result = toolbox.call(call["name"], call["arguments"])
                messages.append({"role": "tool", "tool_call_id": call.get("id"), "content": result})
        return messages


class AnthropicAgent(ToolUseAgent):
    name = "anthropic"


class OpenAIAgent(ToolUseAgent):
    name = "openai"
