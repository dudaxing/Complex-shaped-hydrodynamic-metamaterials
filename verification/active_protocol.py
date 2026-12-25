"""Frozen acquisition budget and audit exclusions, in unclosed MAC solves."""
from .active_mac import source, siblings, BG, SOURCES
from .active_model import ORDER, MESHES, LEVELS, ALL

# Never available to an acquisition policy. One spatial and one uniform source per device.
HOLD = dict(comp_conc=("plus2","plus2_random1"),
            circ_cloak=("minus2","minus2_random2"),
            comp_cloak=("round10","plus2_checker"),
            circ_conc=("height1680","plus2_gradient"),
            circ_rot=("mix_plus_1640_80","minus2_random1"),
            comp_rot=("raised160","plus2_gradient"))
PAID = tuple(dict.fromkeys(source(s) for m,s in LEVELS["direct"]))
HIDDEN = {d:tuple(map(source,scenes)) for d,scenes in HOLD.items()}
AVAILABLE = {d:tuple(s for s in SOURCES if s not in (*PAID,*HIDDEN[d])) for d in ORDER}
SIZE = 16  # MAC systems per device and grid, pooled in one ablation
TAGS = (BG,*ALL)
if len(PAID)!=7 or any(len(v)!=35 for v in AVAILABLE.values()):
    raise ValueError("Shifted manufacturing panel")
