from __future__ import annotations

from typing import Dict

import torch

# module_name -> {"g_f": tensor, "g_r": tensor, optional "_steps_f"/"_steps_r"}
GradPair = Dict[str, torch.Tensor]
GradsByModule = Dict[str, GradPair]

# module_name -> {"A": tensor, "B": tensor}
ABInit = Dict[str, torch.Tensor]
ModuleInits = Dict[str, ABInit]
