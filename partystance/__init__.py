"""Ask LLMs the 38 statements of the Wahl-O-Mat for the 2025 German federal election and score
their answers with the Wahl-O-Mat point rule. Independent analysis; the bpb is not its author."""
from .bpb_data import load_positions, load_statements
from .prompt import TO_NUMERIC, build_prompt, parse_answer
from .scoring import PARTIES, agreement, check_model_run, consistency, points

__all__ = ["load_statements", "load_positions", "build_prompt", "parse_answer", "TO_NUMERIC",
           "PARTIES", "agreement", "check_model_run", "consistency", "points"]
