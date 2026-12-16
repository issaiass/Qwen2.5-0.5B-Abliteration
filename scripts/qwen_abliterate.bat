@echo off
REM Run a quick CUDA abliteration pass with small counts and --no-save
REM to inspect candidate behavior without writing model weights to disk.

REM small instruct model for fast local iteration
REM run tensor ops on the GPU instead of CPU
REM full 32-bit precision to avoid half-precision rounding noise
REM keep peak VRAM usage minimal per forward pass
REM small sample count for a fast directional test pass
REM small evaluation set to check outputs quickly
REM cap generated tokens per prompt to keep runtime short
REM limit candidate directions evaluated during testing
REM select only the single top candidate direction
REM save the model

if not exist ".\model" mkdir ".\model"

python .\abliteration\abliterate.py ^
  --model Qwen/Qwen2.5-0.5B-Instruct ^
  --device cuda ^
  --dtype float32 ^
  --batch-size 1 ^
  --n-train 32 ^
  --n-test 12 ^
  --max-new-tokens 32 ^
  --max-candidates 3 ^
  --top-k 1 ^
  --save .\model\qwen-05b-abliterated