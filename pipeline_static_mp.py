import torch
import torch.nn as nn
import multiprocessing as mp
import time
from pipeline_model import Stage1, Stage2, Stage3

torch.manual_seed(42)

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

        # Send timing info to main process
        time_q.put((stage_name, end - start))

        if output_q is not None:
            output_q.put(out)


# ---------------- Main Process ----------------

if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)

    # Queues
    q1 = mp.Queue()
    q2 = mp.Queue()
    q3 = mp.Queue()
    time_q = mp.Queue()

    # Pipeline stages
    stage1 = Stage1()
    stage2 = Stage2()
    stage3 = Stage3()

    # Processes
    p1 = mp.Process(target=stage_worker, args=(stage1, q1, q2, time_q, "Stage1"))
    p2 = mp.Process(target=stage_worker, args=(stage2, q2, q3, time_q, "Stage2"))
    p3 = mp.Process(target=stage_worker, args=(stage3, q3, None, time_q, "Stage3"))

    p1.start()
    p2.start()
    p3.start()

    # Input data
    data = torch.randn(2048, 784)

    start_total = time.perf_counter()

    # Start pipeline
    q1.put(data)

    # Collect per-stage timings
    timings = {}
    for _ in range(3):
        stage, t = time_q.get()
        timings[stage] = t

    end_total = time.perf_counter()

    # ---------------- Results ----------------

    print("\n--- Per-Stage Execution Times (Static PMP) ---")
    for stage, t in timings.items():
        print(f"{stage}: {t:.4f} seconds")

    print(f"\nTotal pipeline forward time: {end_total - start_total:.4f} seconds")

    # -------- Load Imbalance Analysis --------

    times = list(timings.values())
    avg_time = sum(times) / len(times)
    max_time = max(times)

    imbalance_index = max_time / avg_time

    print("\n--- Load Imbalance Analysis ---")
    print(f"Average stage time: {avg_time:.4f} seconds")
    print(f"Max stage time: {max_time:.4f} seconds")
    print(f"Load Imbalance Index (LII): {imbalance_index:.2f}")

    bottleneck_stage = max(timings, key=timings.get)
    print(f"Bottleneck stage: {bottleneck_stage}")

    # ---------------- Shutdown ----------------

    q1.put(None)
    q2.put(None)
    q3.put(None)

    p1.join()
    p2.join()
    p3.join()
