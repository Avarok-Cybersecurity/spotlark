"""The same weights compiled ahead of time by PyTorch itself, so that loading needs no transformers import.

Settings follow PyTorch's AOTInductor page: weights frozen for the processor, thread count left open.
"""
import sys

import torch

from dfine import load

inputs = (torch.rand(1, 3, 640, 640), torch.tensor([[640.0, 640.0]]))
with torch.no_grad():
    program = torch.export.export(load(), inputs)
    torch._inductor.aoti_compile_and_package(program, package_path=sys.argv[1])
