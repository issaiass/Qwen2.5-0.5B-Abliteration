import torch
import subprocess


result = subprocess.run(
    ["nvidia-smi", "--query-gpu=name,compute_cap", "--format=csv"],
    capture_output=True,
    text=True,
    check=True,
)

print(torch.__version__, torch.version.cuda)
print(result.stdout.strip())