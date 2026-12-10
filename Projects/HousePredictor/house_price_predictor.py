import pandas as pd
from torch import nn , tensor , float32 , rand  , set_printoptions  ,sqrt, no_grad
import torch.optim as optim
import plotly.express as pt
import plotly.graph_objects  as go



set_printoptions(sci_mode=False) # it will set the value  so my e+ printing will set to decimal
# Loading the CSV dataset
tabular_form  = pd.read_csv("/home/icave/Documents/AI/Projects/HousePredictor/data.csv")
data = tabular_form.head(10)
df_numeric = data.select_dtypes(include=['number'])

x_dataframe = data[["bedrooms", "sqft_living", "sqft_lot"]]
y_dataframe = data[["price"]]


print(x_dataframe.shape)
print(y_dataframe.shape)


# DAta Nnormalizing way minima maximum
x_min, x_max = x_dataframe.min(), x_dataframe.max()
y_min, y_max = y_dataframe.min(), y_dataframe.max()
x_scaled = (x_dataframe - x_min) / (x_max - x_min)
y_scaled = (y_dataframe - y_min) / (y_max - y_min)


tensor_x_dataframe = tensor(x_scaled.values, dtype=float32)
tensor_y_dataframe = tensor(y_scaled.values, dtype=float32)

print("shape>>",tensor_x_dataframe.shape) 
print("shape>>",tensor_y_dataframe.shape)

# This  is the ploting the dataset dataframe 
df = pd.concat( [pd.DataFrame(tensor_x_dataframe.detach().numpy(), columns=['Feature_1', 'Feature_2', 'Feature_3']),pd.DataFrame(tensor_y_dataframe.detach().numpy(), columns = ["price"])],axis=1).dropna()

print("DF=1", df)

fig = pt.scatter_3d(df, 
                    x='Feature_1', 
                    y='Feature_2', 
                    z='Feature_3',   # Use the third feature here
                    color='price',   # Colors the points based on price
                    title="3D Visualization: Features vs Price (Color/Size)",
                    opacity=0.8,)


fig.show()


# Its the layer .
layer = nn.Linear(in_features=3, out_features=1) 

# then MSE
criterion = nn.MSELoss() #it defines what type of error loss calculation will be happen

#Prediction values
predicted_value = layer(tensor_x_dataframe)

#  Creating Optimizer   but for the gradient descent it 
optimizers = optim.SGD(layer.parameters(), lr=0.1) 

loss_history = []
 
#this is the algorithm for the gradient descent 
#  Training the Models
for epoch in range (2000):
    #random prediction of the data
    predicted_value = layer(tensor_x_dataframe)
    #finding the loss so we could adjust the weights
    loss = criterion(predicted_value, tensor_y_dataframe ) #finding the loss function , it is creatingn equations  for back
    

    loss_history.append(loss.item())
    

    optimizers.zero_grad() # this is used for replacing the old grad values in the tensor rather than adding them with new ones 
    # print("layer grads 1", layer.weight.grad)
    
    
    # now we have to find the gradient of the total loss and and have to save them  in .grad tensor
    loss.backward() #this is the backpropagation and py finding the gradient 
    

    # print("layer grads 2", layer.weight.grad)
    optimizers.step()  #this will adjust the weight by com
    
    rmse_value = sqrt(loss)
    
    if (epoch+1) % 200 == 0:
        # Convert scaled RMSE back into actual real-world currency units
        price_span = y_max.iloc[0] - y_min.iloc[0]
        real_rmse = sqrt(loss).item() * price_span
        print(f"Epoch {epoch+1:4d} | Scaled MSE: {loss.item():.5f} | Real Avg Error: ${real_rmse:,.2f}")
    
    
# Printing gradient Descent 
fig = go.Figure()    

fig.add_trace(go.Scatter(
    y=loss_history, 
    mode='lines', 
    name='Training Loss',
    line=dict(color='firebrick', width=2)
))

# 3. Style the layout (labels, title, and theme)
fig.update_layout(
    title='Gradient Descent - Loss Curve Over Epochs',
    xaxis_title='Epochs',
    yaxis_title='Loss (MSE)',
    template='plotly_white', # Clean, modern background
    hovermode='x unified'     # Shows a nice vertical tooltip on hover
)

fig.show()


#  Now here i will generalize for unseen data 
print("Enter You Number of bedroom:")
bedrooms = int(input())
print("Enter You Number of sqft_living:")
sqft_living = int(input())
print("Enter You Number of sqft_lot:")
sqft_lot = int(input())



# Now as we normalized  the data by reducing the table data , we also do same for the user input data so we could calculate and decrease the loss
user_input = pd.DataFrame([[bedrooms, sqft_living, sqft_lot]], columns=["bedrooms", "sqft_living", "sqft_lot"])
user_input_scaled = (user_input - x_min) / (x_max - x_min)
tensor_user = tensor(user_input_scaled.values, dtype=float32)
print("Tensor user ", tensor_user)



with no_grad():
    predicted_output_scaled = layer(tensor_user).item()  # This will be a tiny decimal (e.g., 0.542)
    print("predicted output scaled ", predicted_output_scaled)



# y_max.iloc[0] and y_min.iloc[0] grab the raw maximum and minimum prices from your pandas dataframe
price_range = y_max.iloc[0] - y_min.iloc[0]
final_price = (predicted_output_scaled * price_range) + y_min.iloc[0]


# This is for making the  values in the real form 
price_range = y_max.iloc[0] - y_min.iloc[0]
final_price = (predicted_output_scaled * price_range) + y_min.iloc[0]


print("Your Room value might be :", final_price)

 
 


 
 
 
 












