# run_gate_variants.ps1 - trains the gate variants for several seeds, one after another.
# Run from the project root (PowerShell):   .\scripts/run_gate_variants.ps1
# Use the SAME seeds as the learned-gate (paper) models you want to compare with (edit the list below).
# Each training takes as long as the original G13 training, so start with ONE seed to check the time.
$seeds    = 42, 1, 2          # <- replace 1, 2 by the seeds of your five-seed experiment
$variants = "fixed", "softmax"
foreach ($v in $variants) {
    foreach ($s in $seeds) {
        $out = "resultsy\GateVariant_${v}_seed${s}\test_predictions_best_val_mae.csv"
        if (Test-Path $out) { Write-Host "skip $v seed $s (done)"; continue }
        Write-Host "=== $v seed $s ==="
        python scripts/gate_variants.py --variant $v --seed $s
    }
}
