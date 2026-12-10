# the is project we are lookingn for weather the customer comes back or not  ? 
# in this algorithm we are using logistic regression 
#logistic regression is used for the finding the outcomes comes in 0 or 1 state 

import pandas as pd
import torch 
torch.set_printoptions(sci_mode=False)

# Data Extraction
data  = pd.read_csv("/home/icave/Documents/AI/Projects/CustomerReturn/customerchurn.csv")

# this is we converting the churn boolean values into yes or no
data['Churn'] = data['Churn'].map({"No":0 , "Yes": 1})
data["PhoneService"] = data["PhoneService"].map({"No":0 , "Yes": 1, })


x_dataframe = data[["tenure", "PhoneService", "MonthlyCharges", "TotalCharges"]].head(50)
y_dataframe = data[["Churn"]].head(50)



x_dataframe["TotalCharges"] = pd.to_numeric(x_dataframe["TotalCharges"],errors="coerce").fillna(0) #fillna will remove any empty datas where as coerce will converts values in floating 

# from here 

# SDV and meann technique for data normalization 
x_mean = x_dataframe.mean()
x_std = x_dataframe.std()


x_std[x_std == 0] = 1 # to protection from divide 0 error 

x_scaled = (x_dataframe-x_mean) / x_std

# print(x_dataframe)

# print(x_scaled)


x_tensor = torch.tensor(x_scaled.values, dtype=torch.float32)
y_tensor = torch.tensor(y_dataframe.values, dtype=torch.float32 )


# This is the linear 
layer = torch.nn.Linear(in_features=4, out_features=1)



# now we will setup error layer 
criterion = torch.nn.BCEWithLogitsLoss() # loss funcntion first using sigmoid and then uses the loss function 


optimizer  = torch.optim.SGD(layer.parameters(), lr = 0.000001)


# Now we are training our data 
for epoch in range(1500):
    result = layer(x_tensor)    
    # checking the loss 
    loss = criterion(result,y_tensor)    

    optimizer.zero_grad() # this is for the gradient 

    # calculating the loss compare to gradient 
    loss.backward()
    
    # This will  step the gradient 
    optimizer.step()
    
    if epoch % 100 == 0:
        print(f"Epoch: {epoch + 1} , Loss: {loss.item()}")
        
        
torch.save(layer.state_dict(),"CustomerWEightandBiases.pth") #this will save the weight and baises using the computational graphn algorithm 
print("Weight and Baises saved")

    
    

    
    

