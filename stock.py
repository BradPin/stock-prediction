
from datetime import datetime
from datetime import date
from datetime import timedelta

from pandas_datareader import data

import numpy as np

# keras
from keras.models import Sequential
from keras.layers.core import Dense, Dropout, Activation
from keras.layers import Conv1D, MaxPooling1D, Flatten, Conv1D
from keras.optimizers import SGD, Adam
from keras.utils import np_utils
from keras.datasets import mnist

# get data
import pandas as pd
import pandas_datareader as pdr

# visual
import matplotlib.pyplot as plt

class DataSource:

    # Settings (with default value)
    nation = 'TW'
    stock_id = 2330
    # training_start_date = datetime(2015, 1, 1)       # The format should be '%Y-%m-%d"
    # training_end_date = datetime(2019, 12, 31)
    field_list = ['High', 'Low', 'Open', 'Close', 'Adj Close', 'Volume']
    main_field = 'Adj Close'

    # Private variables
    # DATE_FORMAT = '%Y-%m-%d'

    def __init__(self, stock_id, nation='TW'):
        self.setup(stock_id, nation)

    def setup(self, stock_id, nation):
        self.nation = nation
        self.stock_id = stock_id

    # This function return series of stock data for training or evaluation
    # start_date: (datetime) the start date of first data
    # length: (int) the length of each data
    # period: (int) the interval of start dates of each data
    # count: (int) data count
    def get_data(self, start_date, length, period, count):

        # Read all history data those are possibly be used
        data_list = pdr.DataReader(
            str(self.stock_id) + '.' + self.nation,
            'yahoo', 
            start=start_date, 
            end=date.today())

        data_source_count = len(data_list)

        # Array of final output
        data_list_all_field = []
        data_list_certain_field = []

        for i in range(count):
            sample_range =(i * period, i * period + length)
            
            if sample_range[1] > data_source_count:
                # The index is out of range
                break
            
            data_all = np.stack([data_list[field][sample_range[0]:sample_range[1]].to_numpy() for field in self.field_list], axis=1)
            data_list_all_field.append(data_all)

            data_field = np.stack([data_list[self.main_field][sample_range[0]:sample_range[1]].to_numpy()], axis=1)
            data_list_certain_field.append(data_field)

        data_array_all_field = np.stack(data_list_all_field, axis=0)
        data_array_certain_field = np.stack(data_list_certain_field, axis=0)

        return (data_array_all_field, data_array_certain_field)
            

    def get_formatted_data(self, start_date, end_date):
        
        # data_list = pdr.DataReader(
        #     str(self.ID) + '.' + self.nation,
        #     'yahoo', 
        #     start=self.training_start_date.strftime(self.DATE_FORMAT), 
        #     end=self.training_end_date.strftime(self.DATE_FORMAT))
        data_list = pdr.DataReader(
            str(self.stock_id) + '.' + self.nation,
            'yahoo', 
            start=start_date, 
            end=end_date)

        # Stack data from all kind of fields
        output_list = np.stack([data_list[field].to_numpy() for field in self.field_list], axis=1)
        
        return output_list

    def get_field_data(self, field, start_date, end_date):
        
        data_list = pdr.DataReader(
            str(self.stock_id) + '.' + self.nation,
            'yahoo', 
            start=start_date, 
            end=end_date)

        output_list = np.stack([data_list[field].to_numpy()], axis=1)

        return output_list


# A pre-built sequential model for sotck prediction
class StockModel:

    # define network structure
    model = Sequential()

    def __init__(self, input_shape, output_length):

        self.model.add(Conv1D(16, 5, activation='relu', input_shape=input_shape))
        self.model.add(MaxPooling1D(2))
        self.model.add(Conv1D(32, 5, activation='relu'))
        self.model.add(MaxPooling1D(2))
        self.model.add(Conv1D(32, 5, activation='relu'))
        self.model.add(Flatten())
        self.model.add(Dense(units=500, activation='relu'))
        self.model.add(Dense(units=output_length, activation='softmax'))

        # set configurations
        self.model.compile(loss='categorical_crossentropy',
                    optimizer='adam', metrics=['accuracy'])

        self.model.summary()

    def fit(self, input, output, batch_size=50, epochs=50):

        self.model.fit(input, output, batch_size, epochs)
        eval = self.model.evaluate(input, output)

        print('Training accuracy:', eval[1])

def main():

    data_source = DataSource(2330)

    test_data = data_source.get_data(datetime(2008, 1, 1), 30, 10, 100)

    training_input = data_source.get_formatted_data('2006-01-01', '2006-05-01')
    training_output = data_source.get_field_data('Adj Close', '2006-05-01', '2006-06-01')

    input_shape = training_input.shape
    output_length = training_output.shape[0]

    model = StockModel(input_shape, output_length)
    model.fit(training_input, training_output)

    print("=====END=====")


def test():

    data_list = pdr.DataReader("2330.TW","yahoo", start="2006-01-01", end="2006-02-01")
    data_list['Index'] = np.arange(data_list.shape[0])
    
    field_list = ['High', 'Low', 'Open', 'Close', 'Adj Close', 'Volume']
    output_list = np.stack([data_list[field].to_numpy() for field in field_list], axis=1)

    plt.style.use('ggplot')
    #data_list['Adj Close'].plot(figsize=(12, 8))
    data_list.plot(x='Index', y='Open')
    plt.show()
    

    # row = index=np.arange(1000)
    # col = np.random.randn(1000) + 0.01

    # data = pd.Series(col, row)
    # data_sum = data.cumsum()
    # data_sum.plot()
    # plt.show()

    print("End")



if __name__ == '__main__':
    main()