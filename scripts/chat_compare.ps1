# chat_compare.ps1
$ErrorActionPreference = "Stop"

# Compare the abliterated model in .\model\qwen-05b-abliterated against the base model on CPU.
python .\abliteration\chat.py .\model\qwen-05b-abliterated `
  --compare `                           # run side-by-side comparison against the original model
  --original Qwen/Qwen2.5-0.5B-Instruct ` # baseline model for comparison
  --device cpu `                        # run comparison inference on CPU
  --dtype float32                       # full 32-bit precision for consistent CPU math