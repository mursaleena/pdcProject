import torch
import torch.nn as nn
import torch.optim as optim
import time
from pipeline_model import Stage1, Stage2, Stage3

torch.manual_seed(42)

# Initialize stages
stage1 = Stage1()
stage2 = Stage2()
stage3 = Stage3()

criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(
    list(stage1.parameters()) +
    list(stage2.parameters()) +
    list(stage3.parameters()),
    lr=0.01
)

# Fake dataset
data = torch.randn(2048, 784)
targets = torch.randint(0, 10, (2048,))

start_time = time.perf_counter()

for epoch in range(3):
    optimizer.zero_grad()

    # Forward pipeline (sequential for now)
    out1 = stage1(data)
    out2 = stage2(out1)
    outputs = stage3(out2)

    loss = criterion(outputs, targets)
    loss.backward()
    optimizer.step()

    print(f"Epoch {epoch+1} | Loss: {loss.item():.4f}")

end_time = time.perf_counter()

print(f"\nTotal training time (sequential pipeline): {end_time - start_time:.2f} seconds")
