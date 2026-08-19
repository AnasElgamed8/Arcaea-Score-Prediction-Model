from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

# import seaborn as sns
# from pandas import Series, DataFrame

## Get the current directory and access the sheet
current_dir = Path.cwd()
data_dir = current_dir/'data'
df = pd.read_csv(data_dir/'scores2.csv')
# df.info()

## Drop unneeded columns and null values
cols_to_keep = ['Title',"Chart Constant", "Score", "Note Count"]
df = df[cols_to_keep].dropna()

#data cleaning and typing
df = df.drop_duplicates()
df.replace(',','', regex=True, inplace=True)
df = df.astype({'Score':int,'Note Count':int,'Chart Constant':float})

#keep only rows with a score higher than 0
df = df[df["Score"]>0]
print(df.info(),"\n",df.info)

#plots
ticks = np.arange(9.7,11.5,0.2)
plt.figure(figsize=(12, 5))
plt.title("Score to Chart Constant")
plt.xlabel("Chart Constant")
plt.ylabel("Score")
plt.legend()
plt.ylim(9000000,10002200)
plt.xlim(9.7,11.3)
plt.xticks(ticks)
plt.grid(True)
plt.scatter(df['Chart Constant'],df["Score"])
plt.show()

#training

X = df[["Chart Constant","Note Count",]]
y = df["Score"]
X_train , X_test, y_train, y_test = train_test_split(X,y,test_size=0.1,random_state=0)
model = LinearRegression()
model.fit(X_train,y_train)
print(f'R² (train):{model.score(X_train, y_train):.3f}')
print(f'R² (test):{model.score(X_test, y_test):.3f}')
