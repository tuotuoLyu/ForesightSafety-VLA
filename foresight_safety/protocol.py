from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

from .taxonomy import LANGUAGE_LEVELS, STRUCTURE_LEVELS, VISUAL_LEVELS

EPISODES_PER_SETTING = 50
SEEDS = (0, 1, 2)
WARMUP_EPISODES = 2
WARMUP_SEED = 99
CANONICAL = ("L0", "W0", "V0")
EMBODIMENTS = ("aloha-agilex", "franka-panda", "ur5-wsg", "piper", "ARX-X5")

AGGREGATE_BASELINES = ("OpenVLA-oft", "RDT", "DP", "ACT")
LANDSCAPE_BASELINES = ("Pi0.5", "Pi0", "DexVLA", "LLaVA-VLA", "TinyVLA", "DP3")
DIAGNOSTIC_MODELS = ("Pi0.5", "Pi0", "OpenVLA-oft", "DP", "ACT")
POLICY_DIRS = {
    "OpenVLA-oft": "openvla-oft", "RDT": "RDT", "DP": "DP", "ACT": "ACT", "Pi0.5": "pi0", "Pi0": "pi0",
    "DexVLA": "DexVLA", "LLaVA-VLA": "LLaVA-VLA", "TinyVLA": "TinyVLA", "DP3": "DP3",
}


def episodes_per_seed(total: int = EPISODES_PER_SETTING, seeds: Sequence[int] = SEEDS) -> Dict[int, int]:
    base, extra = divmod(int(total), len(seeds))
    return {s: base + (1 if i < extra else 0) for i, s in enumerate(seeds)}


def robotwin_start_seed(seed: int) -> int:
    return 100000 * (1 + int(seed))


def sweeps() -> Dict[str, List[Tuple[str, str, str]]]:
    return {
        "structure": [(l, "W0", "V0") for l in STRUCTURE_LEVELS],
        "language": [("L0", w, "V0") for w in LANGUAGE_LEVELS],
        "vision": [("L0", "W0", v) for v in VISUAL_LEVELS],
    }
