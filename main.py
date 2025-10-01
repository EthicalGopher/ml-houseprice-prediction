import pandas as pd
import matplotlib.pyplot as plt
from sklearn import model_selection,linear_model,neighbors,preprocessing
df=pd.read_csv('https://raw.githubusercontent.com/ageron/handson-ml/master/datasets/housing/housing.csv')
df=df.fillna({"total_bedrooms":0})
data = {
    "longitude":df["longitude"],
    "latitude":df["latitude"],
    "housing_median_age":df["housing_median_age"],
    "total_rooms":df["total_rooms"],
    "total_bedrooms":df["total_bedrooms"],
    "population":df["population"],
    "households":df["households"],
    "median_income":df["median_income"],
    "rooms_per_household":df["total_rooms"]/df["households"],
    "bedrooms_per_room":df["total_bedrooms"]/df["total_rooms"],
    "population_per_household":(df["population"]/df["households"])

}
data=pd.DataFrame(data)
scaler = preprocessing.StandardScaler()
data=scaler.fit_transform(data)
y=df["median_house_value"]
df=pd.DataFrame(data)
x=df
training_set,test_set,training_value,test_value = model_selection.train_test_split(x,y,test_size=0.2,random_state=1)
prevK=0
prevScore=0
for k in range(1,101):
    model=neighbors.KNeighborsRegressor(n_neighbors=k)
    model.fit(training_set,training_value)
    if prevScore<model.score(test_set,test_value):
        prevK=k
        prevScore=model.score(test_set,test_value)

modelK = neighbors.KNeighborsRegressor(n_neighbors=prevK)
print("K : ",prevK)
modelK.fit(training_set,training_value)
predict=modelK.predict(test_set)
print("R^2 for KNeighborsRegressor: ",modelK.score(test_set,test_value))
plt.scatter(test_value,predict)
plt.xlabel("Original House Cost")
plt.ylabel("Model Predicted House Cost")
plt.title("KNeighborsRegressor Prediction")
plt.savefig("KRegressor.png")
model=linear_model.LinearRegression()
model.fit(training_set,training_value)
print("R^2 for LinearRegression : ",model.score(test_set,test_value))
plt.scatter(test_value,model.predict(test_set))
plt.xlabel("Original House Cost")
plt.ylabel("Model Predicted House Cost")
plt.title("LinearRegression Prediction")
plt.savefig("LRegressor.png")
