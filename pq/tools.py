"""The five read-only tools the agent can call, and their JSON schemas.

A ToolBox is bound to one captured signal (and the trained models), so the LLM
never sends raw data: it only asks for "measure_signal" and the ToolBox runs it.
None of these tools can change anything in the outside world.
"""
from pq.features import FEATURE_HELP, extract_features
from pq.limits import DEFAULT_BUS_KV, compare_to_limits, get_standard_limits, load_limits
from pq.model import classify
from pq.rag import search_notes

LIMIT_TOPICS = list(load_limits()["topics"])

TOOLS = [
    {
        "name": "measure_signal",
        "description": "Signal-processing measurements of the captured voltage window: "
                       + "; ".join(f"{k}: {v}" for k, v in FEATURE_HELP.items()),
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "classify_disturbance",
        "description": "Random-forest classifier: most likely disturbance type, its confidence "
                       "(0-1) and the top 3 candidates.",
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "get_standard_limits",
        "description": "Plain-language, approximate summaries of IEEE 1159 / IEEE 519 limits for one "
                       "topic, with a source field.",
        "input_schema": {
            "type": "object",
            "properties": {"topic": {"type": "string", "enum": LIMIT_TOPICS}},
            "required": ["topic"],
        },
    },
    {
        "name": "compare_to_limits",
        "description": "Checks the captured signal against the approximate limits: sag, swell and "
                       "interruption thresholds, THD and the largest single harmonic.",
        "input_schema": {
            "type": "object",
            "properties": {"bus_kv": {"type": "number",
                                      "description": f"Bus voltage in kV (default {DEFAULT_BUS_KV})"}},
        },
    },
    {
        "name": "search_notes",
        "description": "Search the lecturer's knowledge notes (causes, effects, fixes per disturbance). "
                       "Returns the top 3 snippets with file names.",
        "input_schema": {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
    },
]
TOOL_NAMES = [tool["name"] for tool in TOOLS]


class ToolBox:
    """Runs tools for one signal. Every call is recorded in self.trace for the UI."""

    def __init__(self, v, bundle, bus_kv=DEFAULT_BUS_KV):
        self.v = v
        self.bundle = bundle
        self.bus_kv = bus_kv     # used when the LLM does not say which bus voltage
        self.trace = []          # list of {"tool", "input", "output"}

    def measure_signal(self):
        return {k: round(val, 3) for k, val in extract_features(self.v).items()}

    def classify_disturbance(self):
        return classify(self.bundle, self.v)

    def get_standard_limits(self, topic):
        return get_standard_limits(topic)

    def compare_to_limits(self, bus_kv=None):
        return compare_to_limits(self.v, float(bus_kv or self.bus_kv))

    def search_notes(self, query):
        return {"query": query, "results": search_notes(query)}

    def run(self, name, args=None):
        """Dispatch one tool call by name. Unknown tools return an error instead of crashing."""
        args = args or {}
        if name not in TOOL_NAMES:
            output = {"error": f"Unknown tool {name!r}. Available: {TOOL_NAMES}"}
        else:
            try:
                output = getattr(self, name)(**args)
            except TypeError as e:          # the LLM sent arguments the tool does not take
                output = {"error": f"Bad arguments for {name}: {e}"}
        self.trace.append({"tool": name, "input": args, "output": output})
        return output
