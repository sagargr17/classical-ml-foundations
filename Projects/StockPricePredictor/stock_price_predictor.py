#its the simple machine learning linear regression algorithm used to predict the close price  of stocks 
import pandas as pd
import  torch 


torch.set_printoptions(sci_mode=False)
# Converting the raw csv into dataframes
data = pd.read_csv("/home/icave/Documents/AI/Projects/StockPricePredictor/ZTS.csv")

# We are here taking the closing date of the next row and placing in the row 
data["next_close"] = data["Close"].shift(-1)

data = data.dropna() # we use this because we could remove the last row so we could avoid the nan and FYI no any massive data or flow change could be seen 

x_dataframe = data[["Open", "High", "Low", "Close", "Volume"]]
y_dataframe = data[["next_close"]].apply(pd.to_numeric)


x_min , x_max = x_dataframe.min(),x_dataframe.max()
y_min , y_max = y_dataframe.min(), y_dataframe.max()
x_scaled = (x_dataframe-x_min)/(x_max-x_min)
y_scaled  = (y_dataframe-y_min)/(y_max-y_min)

print(x_min)
print( x_scaled )


# converting data into tensor
tensor_x = torch.tensor(x_scaled.values, dtype=torch.float32)
tensor_y = torch.tensor(y_scaled.values, dtype=torch.float32)

# Now here i am importing layer which is y = wx + base where  
layer  = torch.nn.Linear(in_features=5, out_features=1)

# finding the Loss funnction 
criterion = torch.nn.MSELoss() #this is the MSE import 



optimizer = torch.optim.SGD(layer.parameters(), lr= 0.1)

for epoch in range(2500):
    prediction_values = layer(tensor_x)
    loss = criterion(prediction_values, tensor_y)
    
    
    # now we have to adjust the weights and bias so we use here gradient descent 
    optimizer.zero_grad()
    
    
    # Now we will find the graident descent respect to total loss functon
    loss.backward()
    
    optimizer.step() # this will update the step 

    if (epoch+1) % 10  == 0:
        print(f"Epoch: {epoch+1} | Loss: {loss.item():.6f}")        



# we are now  using generalization for the data 
today_data = pd.DataFrame([[29.809999465942383, 30.18000030517578, 29.780000686645508, 30.170000076293945,10819200 ]],  
                          columns=["Open", "High", "Low", "Close", "Volume"])


# that you used during training!
today_scaled = (today_data - x_min) / (x_max - x_min)
tensor_today = torch.tensor(today_scaled.values, dtype=torch.float32)


#this will notifies that saying the training is over 
layer.eval()  # we are telling that the model is now using for prediction rrather than training  
with torch.no_grad(): #by using this we are telling that trining is over and recording the steps in memory( Computational graph) cna be stop so we could get result at speed and save resources 
    predicted_scaled = layer(tensor_today)



# Unscale the prediction back to actual dollar values
predicted_close = predicted_scaled.item() * (y_max.item() - y_min.item()) + y_min.item()

print(f"Predicted Closing Price for Tomorrow: ${predicted_close:.2f}")






