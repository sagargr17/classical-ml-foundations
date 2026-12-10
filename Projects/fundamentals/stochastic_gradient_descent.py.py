import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset


torch.manual_seed(0)
X = torch.randn(10, 3)                     # 10 samples, 3 features
true_w = torch.tensor([2.0, 3.0, -1.0])



y = X @ true_w + 0.1 * torch.randn(10)     # target values
print("Result>>>>>", y)

y = y.unsqueeze(1)                          # shape (10, 1)

# Model, loss, optimizer — same as your code
layer = nn.Linear(in_features=3, out_features=1)
criterion = nn.MSELoss()
optimizer = optim.SGD(layer.parameters(), lr=0.01)

# Wrap into a Dataset + DataLoader with batch_size=1 --> THIS is what makes it stochastic
dataset = TensorDataset(X, y)
train_loader = DataLoader(dataset, batch_size=1, shuffle=True)   # <-- key line

for epoch in range(10):
    for i, (x_i, y_i) in enumerate(train_loader):  #it loops throught the code 
        print(i) 
        optimizer.zero_grad()
        pred = layer(x_i)                   # prediction for JUST this 1 sample
        loss = criterion(pred, y_i)         # loss for JUST this 1 sample
        
        loss.backward()
        optimizer.step()                    # weight update happens HERE, every single sample

        
        print(layer.weight.grad)
        print(layer.bias.grad)        
        print(loss.item())