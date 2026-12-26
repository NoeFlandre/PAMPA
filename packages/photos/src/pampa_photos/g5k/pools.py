"""The GPUs the caption workers may use: every one that can run them in Grid'5000's Abaca (production) queue.

NVIDIA, x86-64, bfloat16 (Ampere or newer) and 24 GB or more, from the Grid'5000 reference API. The Abaca
queue has no daily quota and takes jobs at any time (`pampa_common.dispatch.policy`). At most 100 workers run
or wait at once, so the embedding jobs and the rest stay within the 128 Abaca jobs of the usage policy.
"""

from __future__ import annotations

from pampa_common.dispatch.feed import Limits
from pampa_common.dispatch.policy import Pool

LIMITS = Limits(abaca=100, items_per_worker=10)
POOLS: tuple[Pool, ...] = (
    Pool("nancy", "granite", "RTX PRO 6000 Blackwell", 96, "abaca"),
    Pool("grenoble", "vercors18", "RTX PRO 6000 Blackwell", 96, "abaca"),
    Pool("sophia", "esterel45", "RTX PRO 6000 Blackwell", 96, "abaca"),
    Pool("rennes", "abacus27", "H100 NVL", 94, "abaca"),
    Pool("sophia", "musa", "H100 NVL", 94, "abaca"),
    Pool("sophia", "esterel42", "H100 NVL", 94, "abaca"),
    Pool("sophia", "esterel37", "A100 80GB PCIe", 80, "abaca"),
    Pool("sophia", "esterel38", "A100 80GB PCIe", 80, "abaca"),
    Pool("grenoble", "vercors14", "RTX 6000 Ada", 48, "abaca"),
    Pool("grenoble", "vercors13", "RTX A6000", 48, "abaca"),
    Pool("sophia", "esterel17", "RTX A6000", 48, "abaca"),
    Pool("grenoble", "kinovis", "L40S", 45, "abaca"),
    Pool("grenoble", "vercors17", "L40S", 45, "abaca"),
    Pool("grenoble", "vercors9", "RTX A5000", 24, "abaca"),
    Pool("grenoble", "vercors10", "RTX A5000", 24, "abaca"),
    Pool("grenoble", "vercors16", "L4", 24, "abaca"),
    Pool("rennes", "abacus3", "RTX A5000", 24, "abaca"),
    Pool("rennes", "abacus10", "RTX A5000", 24, "abaca"),
    Pool("rennes", "abacus11", "RTX A5000", 24, "abaca"),
    Pool("nancy", "gres", "L40S", 45, "abaca"),
    Pool("rennes", "abacus26", "L40S", 45, "abaca"),
    Pool("rennes", "abacus29", "L40S", 45, "abaca"),
    Pool("sophia", "esterel43", "L40S", 45, "abaca"),
    Pool("sophia", "esterel44", "L40S", 45, "abaca"),
    Pool("sophia", "esterel41", "L40", 45, "abaca"),
    Pool("nancy", "gruss", "A40", 45, "abaca"),
    Pool("rennes", "abacus4", "A40", 45, "abaca"),
    Pool("rennes", "abacus22", "A40", 45, "abaca"),
    Pool("rennes", "abacus25", "A40", 45, "abaca"),
    Pool("sophia", "esterel33", "A40", 45, "abaca"),
    Pool("sophia", "esterel34", "A40", 45, "abaca"),
    Pool("sophia", "esterel35", "A40", 45, "abaca"),
    Pool("sophia", "esterel39", "A40", 45, "abaca"),
    Pool("sophia", "esterel40", "A40", 45, "abaca"),
    Pool("nancy", "grat", "A100-SXM4-40GB", 40, "abaca"),
    Pool("rennes", "abacus21", "A100-PCIE-40GB", 40, "abaca"),
    Pool("sophia", "esterel36", "A100-PCIE-40GB", 40, "abaca"),
)
