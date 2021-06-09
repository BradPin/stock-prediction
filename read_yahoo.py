# basic
import numpy as np
import pandas as pd

# get data
import pandas_datareader as pdr

# visual
import matplotlib.pyplot as plt
# %matplotlib inline

#time
import datetime as datetime

#Prophet
from fbprophet import Prophet


from sklearn import metrics


data_list = pdr.DataReader("2330.TW","yahoo",start="2021-01-01")


#plt.style.use('ggplot')
data_list['Adj Close'].plot(figsize=(12, 8))
