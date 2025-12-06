import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import statsmodels.api as sm
from mpl_toolkits.mplot3d import Axes3D
data = pd.read_csv("marketing_sales_data.csv")
print(data.isna().sum(), '\n')
data = data.dropna(axis=0)
sns.pairplot(data)
plt.show()
# build model 3d
#x=social media,y=radio ,z=sales
ols_data = data[['Social Media','Radio','Sales']]
print(ols_data.head(5))
X = ols_data[['Social Media','Radio']]
Y = ols_data['Sales']
X = sm.add_constant(X)
OLS = sm.OLS(Y,X)
model = OLS.fit()
print(model.summary())
x=X['Social Media']
y=X['Radio']
z=Y
x_2D=np.linspace(x.min(),x.max(),100)
y_2D=np.linspace(y.min(),y.max(),100)
x_2D,y_2D=np.meshgrid(x_2D,y_2D)
z_2D=model.params['const']+model.params['Social Media']*x_2D+model.params['Radio']*y_2D
fig=plt.figure()
ax=fig.add_subplot(111,projection='3d')
ax.scatter(x,y,z)
ax.plot_surface(x_2D,y_2D,z_2D,alpha=0.3)
ax.set_xlabel('Social Media')
ax.set_ylabel('Radio')
ax.set_zlabel('Sales')
plt.show()
#build model 2d
#x=social media, y=sales
ols_data = data[['Social Media','Sales']]
print(ols_data.head(5))
X = ols_data['Social Media']
Y = ols_data['Sales']
X = sm.add_constant(X)
OLS = sm.OLS(Y,X)
model = OLS.fit()
print(model.summary())
intercept = model.params.const
slope = model.params['Social Media']
plt.scatter(ols_data['Social Media'], ols_data['Sales'])
plt.plot(ols_data['Social Media'], slope*ols_data['Social Media'] + intercept, linewidth=3)
plt.xlabel('Social Media')
plt.ylabel('Sales')
plt.show()