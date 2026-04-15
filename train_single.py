import torch
import torch.nn as nn
import torch.optim as optim
import time
from model import SimpleDNN

# Reproducibility
torch.manual_seed(42)

# Model, loss, optimizer
model = SimpleDNN()
criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(model.parameters(), lr=0.01)

# Fake dataset (controlled, CPU-friendly)
data = torch.randn(2048, 784)
targets = torch.randint(0, 10, (2048,))

start_time = time.perf_counter()

for epoch in range(3):
    optimizer.zero_grad()
    outputs = model(data)
    loss = criterion(outputs, targets)
    loss.backward()
    optimizer.step()
    print(f"Epoch {epoch+1} | Loss: {loss.item():.4f}")

end_time = time.perf_counter()

print(f"\nTotal training time: {end_time - start_time:.2f} seconds")
