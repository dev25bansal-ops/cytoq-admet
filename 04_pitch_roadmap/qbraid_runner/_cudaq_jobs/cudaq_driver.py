
import cudaq
import importlib.util
import json
import sys

spec = json.load(open(sys.argv[1]))
target, option = spec["target"], spec.get("option")
if option:
    cudaq.set_target(target, option=option)
else:
    cudaq.set_target(target)

# @cudaq.kernel needs real, inspect-able source, so each kernel is written to a
# module file and imported rather than exec'd from a string.
mod_spec = importlib.util.spec_from_file_location("cytoq_kernel_mod", spec["kernel_path"])
mod = importlib.util.module_from_spec(mod_spec)
mod_spec.loader.exec_module(mod)
kernel = mod.cytoq_kernel

results = []
for _ in range(spec["n_circuits"]):
    counts = cudaq.sample(kernel, shots_count=spec["shots"])
    results.append({str(k): int(v) for k, v in counts.items()})

json.dump({"target": cudaq.get_target().name, "counts": results},
          open(sys.argv[2], "w"))
