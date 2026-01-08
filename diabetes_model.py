import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import pickle

# Dataset load karein (Kaggle ki CSV file)
url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
names = ['preg', 'plas', 'pres', 'skin', 'test', 'mass', 'pedi', 'age', 'class']
data = pd.read_csv(url, names=names)

# Model train karein
X = data.drop('class', axis=1)
Y = data['class']
model = RandomForestClassifier()
model.fit(X, Y)

# Model ko save karein
pickle.dump(model, open('diabetes_model.pkl', 'wb'))
print("Model Saved Successfully!")