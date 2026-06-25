import torch
import torch.nn as nn
import json
import random
import csv
import itertools
low=[]
high=[]
 close=[]
with open("BTC.csv","r",encoding="utf-8-sig",newline='') as f:
    print(f)
    crypto=[]
    reader=csv.DictReader(f)
    for row in reader :
        low.append(row.get("Low"))
        high.append(row.get("High"))
        close.append(row.get("Close"))
first_X=[]
first_Y=[]
for j in range(len(close)-30):
    first_X.append([float(close[j+k]) for k in range(30)]) 
    first_Y.append(float(close[j+30]))
X_tensor = torch.tensor(first_X, dtype=torch.float32)
Y_tensor = torch.tensor(first_Y, dtype=torch.float32)
train_sizeX=int(0.8*len(X_tensor))
train_sizeY=int(0.8*len(Y_tensor))
X_train=X_tensor[:train_sizeX]
Y_train=Y_tensor[:train_sizeY]
X_test=X_tensor[train_sizeX:]
Y_test=Y_tensor[train_sizeY:]
prices_mean=X_train.mean()
prices_std=X_train.std()
X_train=(X_train-prices_mean)/prices_std
Y_train=(Y_train-prices_mean)/prices_std
X_test=(X_test-prices_mean)/prices_std
Y_test=(Y_test-prices_mean)/prices_std
X_train=X_train.unsqueeze(-1)
Y_train=Y_train.unsqueeze(1)
X_test=X_test.unsqueeze(-1)
Y_test=Y_test.unsqueeze(1)

class prediction(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm=nn.LSTM(input_size=1,hidden_size=64,num_layers=1,batch_first=True)
        self.agent=nn.Linear(64,128)
        self.dropout=nn.Dropout(0.3)
        self.boss=nn.Linear(128,1)
    def forward (self ,x):
        x, (hidden, cell) = self.lstm(x)
        x=x[:, -1, :]
        x = torch.relu(self.agent(x))
        x = self.dropout(x)
        x=self.boss(x)
        return x
prediction_on=prediction()
edit=torch.optim.Adam(prediction_on.parameters(),lr=0.001)
creation=nn.MSELoss()
for epoch in range(500):
    edit.zero_grad()
    outpute=prediction_on(X_train)
    loss=creation(outpute,Y_train)
    loss.backward()
    edit.step()
    if epoch %25==0 :
        print (f"epoch : {epoch} || loss : {loss.item() }")
print(f"final loss is :{loss.item()}")
torch.save(prediction_on.state_dict(),"brain4.pth")
print(f"brained save sucss")
prediction_on.eval()                  
with torch.no_grad():
    outpute=prediction_on(X_test)
    loss=creation(outpute,Y_test)
    pred_real = outpute * prices_std + prices_mean
    actual_real = Y_test * prices_std + prices_mean
    mae_real = torch.mean(torch.abs(pred_real - actual_real))
    print(f"the diffrent(loss)={loss.item()}")
    print(f"Mean Absolute Error in $ : {mae_real.item():.2f}")
    print("Some Test Predictions vs Actual:")
    for i in range(8):                     
        print(f"Predicted: {pred_real[i].item():.2f}   |   Actual: {actual_real[i].item():.2f}   |   Error: {abs(pred_real[i].item() - actual_real[i].item()):.2f}")
last_info=[float(close[k]) for k in range(len(close)-30,len(close))]
last_info=torch.tensor([last_info],dtype=torch.float32)
print(last_info)
last_info=(last_info-prices_mean)/prices_std
last_info=last_info.unsqueeze(-1)
outpute=prediction_on(last_info)
pred_reals=outpute*prices_std+prices_mean
print(f"the next prediction{pred_reals.item()}")