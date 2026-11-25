import cudaq

cudaq.set_target("nvidia")
print("target:", cudaq.get_target().name)

@cudaq.kernel
def bell():
    q = cudaq.qvector(2)
    h(q[0])
    x.ctrl(q[0], q[1])
    mz(q)

r = cudaq.sample(bell, shots_count=1000)
print("BELL:", dict(r.items()))

# 12-qubit sanity check matching the CytoQ SQD batch width
@cudaq.kernel
def twelve():
    q = cudaq.qvector(12)
    for i in range(12):
        h(q[i])
    for i in range(11):
        x.ctrl(q[i], q[i + 1])
    mz(q)

r12 = cudaq.sample(twelve, shots_count=1024)
print("N_KEYS_12Q:", len(r12), "TOP:", list(r12.items())[:3])
print("CUDAQ_GPU_OK")