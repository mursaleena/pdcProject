import multiprocessing as mp
import time
import os

def worker(i):
    start = time.perf_counter()
    x = 0
    for _ in range(10_000_000):
        x += 1
    end = time.perf_counter()
    print(f"Worker {i} | PID {os.getpid()} | Time: {end - start:.2f}s")

if __name__ == "__main__":
    processes = []
    for i in range(4):
        p = mp.Process(target=worker, args=(i,))
        p.start()
        processes.append(p)

    for p in processes:
        p.join()
