# qwen_abliterate.ps1
$ErrorActionPreference = "Stop"

# Run a CUDA abliteration pass with small counts and save the resulting model
# to .\model\qwen-0.5b-abliterated.

$outDir = ".\model\qwen-0.5b-abliterated"
if (-not (Test-Path -Path $outDir)) {
  New-Item -ItemType Directory -Force -Path $outDir | Out-Null
}

python .\abliteration\abliterate.py `
  --model Qwen/Qwen2.5-0.5B-Instruct ` # small instruct model for fast local iteration
  --device cuda `                      # run tensor ops on the GPU instead of CPU
  --dtype float32 `                    # full 32-bit precision to avoid half-precision rounding noise
  --batch-size 1 `                     # keep peak VRAM usage minimal per forward pass
  --n-train 32 `                       # small sample count for a fast directional test pass
  --n-test 12 `                        # small evaluation set to check outputs quickly
  --max-new-tokens 32 `                # cap generated tokens per prompt to keep runtime short
  --max-candidates 3 `                 # limit candidate directions evaluated during testing
  --top-k 1 `                          # select only the single top candidate direction
  --save $outDir `                      # save modified model weights to .\model\qwen-0.5b-abliterated