import torch
import torch.nn as nn
import multiprocessing as mp
import time
from pipeline_model import Stage1, Stage2, Stage3

torch.manual_seed(42)

# ---------------- Combined Stage for DAPP ----------------

class Stage23(nn.Module):
    def __init__(self):
        super().__init__()
        self.s2 = Stage2()
        self.s3 = Stage3()

    def forward(self, x):
        return self.s3(self.s2(x))


# ---------------- Worker Function ----------------

def stage_worker(stage, input_q, output_q, time_q, stage_name):
    while True:
        x = input_q.get()
        if x is None:
            break

        start = time.perf_counter()
        with torch.no_grad():
            out = stage(x)
        end = time.perf_counter()

        time_q.put((stage_name, end - start))

        if output_q is not None:
            output_q.put(out)


# ---------------- Main Process ----------------

if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)

    data = torch.randn(2048, 784)

    print("\n===== DAPP: Adaptive Pipeline Execution =====")

    # ---------- Phase 1: Static PMP ----------

    print("\n--- Phase 1: Static PMP ---")

    q1 = mp.Queue()
    q2 = mp.Queue()
    q3 = mp.Queue()
    time_q = mp.Queue()

    stage1 = Stage1()
    stage2 = Stage2()
    stage3 = Stage3()

    p1 = mp.Process(target=stage_worker, args=(stage1, q1, q2, time_q, "Stage1"))
    p2 = mp.Process(target=stage_worker, args=(stage2, q2, q3, time_q, "Stage2"))
    p3 = mp.Process(target=stage_worker, args=(stage3, q3, None, time_q, "Stage3"))

    p1.start()
    p2.start()
    p3.start()

    start_static = time.perf_counter()
    q1.put(data)

    timings = {}
    for _ in range(3):
        s, t = time_q.get()
        timings[s] = t

    end_static = time.perf_counter()

    for s, t in timings.items():
        print(f"{s}: {t:.4f}s")

    static_time = end_static - start_static
    print(f"Static PMP time: {static_time:.4f}s")

    # Shutdown static pipeline
    q1.put(None)
    q2.put(None)
    q3.put(None)
    p1.join()
    p2.join()
    p3.join()

    # ---------- Imbalance Detection ----------

    times = list(timings.values())
    lii = max(times) / (sum(times) / len(times))

    print(f"\nLoad Imbalance Index: {lii:.2f}")

    if lii < 1.2:
        print("Imbalance acceptable. No adaptation needed.")
        exit()

    print("High imbalance detected → Applying DAPP")

    # ---------- Phase 2: Adaptive PMP ----------

    print("\n--- Phase 2: Adaptive PMP (Merged Stage2 + Stage3) ---")

    q1 = mp.Queue()
    q2 = mp.Queue()
    time_q = mp.Queue()

    stage1 = Stage1()
    stage23 = Stage23()

    p1 = mp.Process(target=stage_worker, args=(stage1, q1, q2, time_q, "Stage1"))
    p2 = mp.Process(target=stage_worker, args=(stage23, q2, None, time_q, "Stage23"))

    p1.start()
    p2.start()

    start_adapt = time.perf_counter()
    q1.put(data)

    timings_adapt = {}
    for _ in range(2):
        s, t = time_q.get()
        timings_adapt[s] = t

    end_adapt = time.perf_counter()

    for s, t in timings_adapt.items():
        print(f"{s}: {t:.4f}s")

    adapt_time = end_adapt - start_adapt
    print(f"Adaptive PMP time: {adapt_time:.4f}s")

    # Shutdown adaptive pipeline
    q1.put(None)
    q2.put(None)
    p1.join()
    p2.join()

    # ---------- Final Comparison ----------

    print("\n===== Comparison =====")
    print(f"Static PMP Time  : {static_time:.4f}s")
    print(f"Adaptive PMP Time: {adapt_time:.4f}s")
    print(f"Improvement      : {(static_time - adapt_time):.4f}s")
