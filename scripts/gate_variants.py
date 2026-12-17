# ======================================================================
# gate_variants.py - controlled gate comparison on the ORIGINAL KITTI-Object split
#
# Trains the Full-B0 G13 network with the SAME script, data, split, normalisation, loss,
# optimiser and checkpoint rule as the paper, changing ONLY how the four modality embeddings are
# re-weighted before the regression head:
#
#   learned   (the paper)  g = sigmoid(MLP(fused)),  scale_i = 1 + g_i                (input-dependent, amplify only)
#   fixed                  g = constant (mean learned gate: 0.001, 0.009, 0.171, 0.999), scale_i = 1 + g_i
#                          -> tests whether the INPUT-DEPENDENT part of the gate matters
#   softmax                p = softmax(MLP(fused)), scale_i = 4 * p_i                 (conventional modality weighting; can suppress)
#   none                   scale_i = 1                                                (plain concatenation)
#
# The variant models keep the original layers (same names, same initialisation order for the seed), so a
# given seed starts from the same weights as the learned-gate run; only the re-weighting rule differs.
#
# Usage (one line, from the project root; the ORIGINAL training scripts must be in scripts/):
#   python scripts/gate_variants.py --variant fixed   --seed 42
#   python scripts/gate_variants.py --variant softmax --seed 42
# Output folder:  resultsy\GateVariant_<variant>_seed<seed>\   (checkpoints, test_predictions_best_val_mae.csv, summary.json)
# ======================================================================
import argparse
import importlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

ap = argparse.ArgumentParser()
ap.add_argument("--variant", required=True, choices=["fixed", "softmax", "none"])
ap.add_argument("--seed", type=int, required=True)
ap.add_argument("--fixed-g", default="0.001,0.009,0.171,0.999",
                help="constant gate values (visual,bottom,numeric,geometry) for --variant fixed")
ap.add_argument("--g13-module", default="train_g13",
                help="module name of the ORIGINAL G13 training script (without .py)")
args = ap.parse_args()

import torch                                                       # noqa: E402
import torch.nn as nn                                              # noqa: E402

g13 = importlib.import_module(args.g13_module)
base = g13.base

# ---- seed and output folder (module-level globals of the original script) ----
g13.SEED = args.seed
base.SEED = args.seed
OUT = base.RESULTS / f"GateVariant_{args.variant}_seed{args.seed}"
g13.OUT = OUT
g13.CKPT_DIR = OUT / "checkpoints"
OUT.mkdir(parents=True, exist_ok=True)
g13.CKPT_DIR.mkdir(parents=True, exist_ok=True)

VARIANT = args.variant
FIXED_G = [float(v) for v in args.fixed_g.split(",")]
if len(FIXED_G) != 4:
    raise SystemExit("--fixed-g needs 4 comma-separated values")


class GateVariantModel(g13.CleanV24FullB0G13Controlled192):
    """Same layers as the paper model; only the re-weighting rule differs."""

    def __init__(self):
        super().__init__()                      # identical layer creation / initialisation order
        if VARIANT == "softmax":
            self.modality_gate[-1] = nn.Identity()          # logits instead of sigmoid
        self.register_buffer("fixed_g", torch.tensor(FIXED_G, dtype=torch.float32))

    def forward(self, rgb_depth, bottom_norm, numeric_norm, geometry_norm):
        visual = self.visual(rgb_depth)
        bottom = self.bottom_proj(bottom_norm)
        numeric = self.numeric_proj(numeric_norm)
        geometry = self.geometry_proj(geometry_norm)
        fused = torch.cat([visual, bottom, numeric, geometry], dim=1)

        n = fused.shape[0]
        if VARIANT == "fixed":
            g = self.fixed_g.to(fused.dtype).unsqueeze(0).expand(n, -1)
            scale = 1.0 + g
            report = g
        elif VARIANT == "softmax":
            p = torch.softmax(self.modality_gate(fused).float(), dim=1).to(fused.dtype)
            scale = 4.0 * p                      # mean weight 1, can attenuate (->0) or amplify (->4)
            report = p
        else:                                    # none
            scale = torch.ones(n, 4, device=fused.device, dtype=fused.dtype)
            report = torch.zeros(n, 4, device=fused.device, dtype=fused.dtype)

        visual = visual * scale[:, 0:1]
        bottom = bottom * scale[:, 1:2]
        numeric = numeric * scale[:, 2:3]
        geometry = geometry * scale[:, 3:4]
        fused = torch.cat([visual, bottom, numeric, geometry], dim=1)
        hidden = self.regressor(fused)
        return self.z_head(hidden), report


g13.CleanV24FullB0G13Controlled192 = GateVariantModel       # train_one() instantiates this name

print(f"[GATE VARIANT] variant={VARIANT} seed={args.seed} -> {OUT}", flush=True)
if VARIANT == "fixed":
    print(f"[GATE VARIANT] constant gate g = {FIXED_G} (scale = 1+g)", flush=True)
g13.main()
