import torch
import torch.nn as nn
import torchvision.transforms as T
from torch.utils.data import DataLoader, Dataset
from torchvision.datasets import ImageFolder
import os

transform = T.Compose([
    T.Grayscale(),
    T.Resize((32,32)),
    T.ToTensor()
])

data = ImageFolder("eye_dataset", transform=transform)
loader = DataLoader(data, batch_size=32, shuffle=True)

class TinyCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1,16,3,padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16,32,3,padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(32*8*8, 64),
            nn.ReLU(),
            nn.Linear(64,2)
        )
    def forward(self, x): return self.net(x)

model = TinyCNN()
opt = torch.optim.Adam(model.parameters(), lr=0.001)
loss_fn = nn.CrossEntropyLoss()

for epoch in range(8):
    for X, y in loader:
        opt.zero_grad()
        pred = model(X)
        loss = loss_fn(pred, y)
        loss.backward()
        opt.step()
    print("Epoch:", epoch, "Loss:", float(loss))

torch.save(model.state_dict(), "baseline.pth")
print("Baseline model saved.")
