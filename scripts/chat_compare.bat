@echo off
REM Compare the abliterated model in .\model\qwen-05b-abliterated against the base model on CPU.

REM run side-by-side comparison against the original model
REM baseline model for comparison
REM run comparison inference on CPU
REM full 32-bit precision for consistent CPU math
python .\abliteration\chat.py .\model\qwen-05b-abliterated ^
  --compare ^
  --original Qwen/Qwen2.5-0.5B-Instruct ^
  --device cpu ^
  --dtype float32