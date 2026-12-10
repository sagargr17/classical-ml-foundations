import torch 
import pandas as pd 

# Loading the machine 
deployed_layer = torch.nn.Linear(in_features=4, out_features=1)



# deploying the trained wight and baises 
saved_weights = torch.load("CustomerWEightandBiases.pth")


deployed_layer.load_state_dict(saved_weights)
deployed_layer.eval()

# Generalization
deployed_layer.eval()
with torch.no_grad():
    input = torch.tensor([20,1000,1000,10908.15])
    # Nomalizing the input
    raw_input_series = pd.Series(input, index=["tenure", "PhoneService", "MonthlyCharges", "TotalCharges"])
    scaled_input_series = (raw_input_series - 30.060) / 25.282413
    input_tensor = torch.tensor(scaled_input_series.values, dtype=torch.float32)
    
    result = deployed_layer(input_tensor)
    print("result", result)
    probability = torch.sigmoid(result)
    
    
    
    
    if(probability > 0.5):
        print("Customer have high changes to resturn  almost probability of ", probability)
    else:
        print("Customer have very less changes to resturn almost probability of ", probability)
        

