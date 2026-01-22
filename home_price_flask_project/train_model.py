import pandas as pd
from sklearn.linear_model import LinearRegression
import pickle,os

df=pd.read_csv("homeprices.csv")
X=df[['Area']]
y=df['Price']

model=LinearRegression()
model.fit(X,y)

os.makedirs("model",exist_ok=True)
with open("model/linear_model.pkl","wb")as file:
    pickle.dump(model,file)

print("model trained sucessfully...!!!")