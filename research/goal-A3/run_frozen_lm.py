"""Apply the bounded CUDA allocator, then invoke the original LM scorer unchanged."""
import os
from pathlib import Path
import runpy
import sys


def main():
    devices = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not devices or "," in devices:
        raise ValueError("Select exactly one leased GPU for the LM veto")
    import torch
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1.0, 22*2**30 / total), 0)
    source = Path(sys.argv[1]).resolve(strict=True)
    sys.path.insert(0, str(source.parent))
    sys.argv = [str(source), *sys.argv[2:]]
    runpy.run_path(str(source), run_name="__main__")


if __name__ == "__main__":
    main()
