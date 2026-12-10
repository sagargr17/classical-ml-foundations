import torch
import pandas as pd

torch.set_printoptions(sci_mode=False)


# It is the simple neural network  which we solved the problem in linear regresion to see 
# how differ will be in the output
def mean_normalization(data, dim=None):
    if dim is not None:
        mean_data = torch.mean(data, dim=dim, keepdim=True)
        std_data = torch.std(data, dim=dim, keepdim=True)
    else:
        mean_data = torch.mean(data)
        std_data = torch.std(data)
    return [(data - mean_data) / (std_data + 1e-8), mean_data, std_data ]



def min_max_normalization(data,dim=0):
    data_min = torch.min(data)
    data_max = torch.max(data)
        
    return (data-data_min) / data_max-data_min

def denormalize(normalized_data, mean_data, std_data):
    return (normalized_data * (std_data + 1e-8)) + mean_data



tabular_form  = pd.read_csv("/home/icave/Documents/AI/Projects/HousePredictor/data.csv")
data = tabular_form
df_numeric = data.select_dtypes(include=['number']).drop(columns = ["price"]).fillna(0)

prices=  data [["price"]]

input_tensor = torch.tensor(df_numeric.values, dtype=torch.float32).clone().detach().requires_grad_(True)
prices_tensor = torch.tensor(prices.values, dtype=torch.float32).clone().detach().requires_grad_(True)


[normalized_input_tensor , normalized_std, normalized_mean] = mean_normalization(input_tensor, dim=0)

print("shape of " , normalized_input_tensor.shape)
# [output_dataframe] = mean_normalization(prices_tensor, dim=0)
[normalized_price , normalized_mean_price, normalized_std_price] = mean_normalization(prices_tensor, dim=0)
print("shape of price " , normalized_price.shape)


print("normalized_input", normalized_input_tensor.shape)

layer1 = torch.nn.Linear(in_features=12, out_features=32)
layer2 = torch.nn.Linear(in_features=32, out_features=16)
layer3 = torch.nn.Linear(in_features=16, out_features=1)


print("layer one shape ",layer1.weight.shape)

# Neural Network Mdoel
model = torch.nn.Sequential(
        layer1,
        torch.nn.ReLU(),
        layer2,
        torch.nn.ReLU(),
        layer3,
        # torch.nn.Sigmoid() #here why we dont use sigmoid or RELU is that we are not finding the output regarding percentage of prability,  we working on values ton be find outss
)



critesion = torch.nn.MSELoss() #this will bring the loss function
optimizer = torch.optim.SGD(model.parameters(), lr = 0.005)

for epoch in range(1500):
    optimizer.zero_grad()  
    
    predicted_values = model(normalized_input_tensor)
    
    
    loss = critesion(normalized_price, predicted_values)
    
    loss.backward(retain_graph=True) #here back propagation where a chain rule of derivatives will be happen . dloss/ doutput which explain how much twiking the weight will effects on the loss  
    
    optimizer.step()
    if (epoch+1) % 100 == 0:
        print(f"Epoch {epoch+1}, Loss: {loss.item():.4f}")
        

# Data Normalization
raw_data = df_numeric.iloc[1] # for testing only we are taking the values from 
input_tensor = torch.tensor(raw_data.values, dtype=torch.float32).clone().detach().requires_grad_(True)
[normalized_input_tensor , normalized_std, normalized_mean] = mean_normalization(input_tensor, dim=0)



with torch.no_grad():
    prediction = model(normalized_input_tensor)
    final_denormalized_result = denormalize(prediction, mean_data=normalized_mean_price, std_data=normalized_std_price)
    print("squeezed", torch.squeeze(final_denormalized_result))




print("-----------------------------------------------------------------------")

# Total parameters (including frozen ones)
total_params = sum(p.numel() for p in model.parameters())
print(f"Total parameters: {total_params:,}")


