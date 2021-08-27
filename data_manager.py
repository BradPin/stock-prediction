# date
from datetime import date
from datetime import timedelta

# get data
import pandas_datareader as pdr
import yfinance as yf

# math
import math
import numpy as np

# utils
from utils import Utils

class DataManager:

    # Settings (with default value)
    # field_list = ['High', 'Low', 'Open', 'Close', 'Adj Close', 'Ratio', 'K', 'D', 'Volume']
    field_list = ['High-R', 'Low-R', 'Open-R', 'Close-R', 'Adj Close-R', 'K', 'D', 'Volume']
    price_field_list = ['High', 'Low', 'Open', 'Close', 'Adj Close']
    volume_field_list = ['Volume']
    main_field = 'Adj Close-R'

    # # Public values
    # max_price = 0
    # min_price = 0
    # max_volume = 0
    # min_volume = 0
    # data_length = 0

    # # Private variables
    # history_data = None         # initialized in __init__
    # default_start_date = None
    # default_end_date = None

    # NOTE: The format of 'stock_id' should be '####.(nation)'. e.g. '2330.TW'
    def __init__(self, stock_id):
        
        # Basic setup
        self.stock_id = stock_id
        self.default_start_date = date(2006, 1, 1)
        self.default_end_date = date.today()

        print('=== Downloading stock (%s) data... ==='%(stock_id))

        # Preload the whole stock history
        self.history_data = yf.download(
            self.stock_id,
            start=self.default_start_date, 
            end=self.default_end_date)

        if self.history_data is None or self.history_data.size == 0:
            raise ValueError('[ERROR] Cannot retrieve data with the stock id %s!!'%(stock_id))
            
        print('=== Successfully downloaded stock (%s) data! ==='%(stock_id))

        # Fix the start date and end date for fitting the actual data
        first_timestamp = self.history_data.index[0]
        final_timestamp = self.history_data.index[-1]
        self.default_start_date = date(first_timestamp.year, first_timestamp.month, first_timestamp.day)
        self.default_end_date = date(final_timestamp.year, final_timestamp.month, final_timestamp.day)

        # Remove the broken data
        row_to_remove = []
        for index in self.history_data.index:
            if(math.isnan(self.history_data['Adj Close'][index])):
                row_to_remove.append(index)

        self.history_data = self.history_data.drop(row_to_remove)

        # Backup raw data
        self.history_data['Raw Close'] = self.history_data['Adj Close']

        # Up/down ratio
        for field in self.price_field_list:
            price_list = self.history_data[field]
            ratio = [0.5,] * len(price_list)
            for i in range(1, len(price_list)):
                ratio[i] = price_list[i] / price_list[i-1] * 5.0 - 4.5      # normalize ration from [0.9, 1.1] to [0.0, 1.0]
            self.history_data[field + '-R'] = ratio

        # RSV-K-D fields
        price_list = self.history_data['Adj Close']
        k_list = [0,] * len(price_list)
        d_list = [0,] * len(price_list)
        N = 7
        for i in range(len(price_list)):
            N_price = price_list[max(i-7, 0):i+1]
            N_max = max(N_price)
            N_min = min(N_price)
            if (N_max > N_min):
                rsv = (price_list[i] - N_min) / (N_max - N_min)
            else:
                rsv = 0.5
            k_list[i] = (k_list[max(i-1, 0)] * 2.0 + rsv) / 3.0
            d_list[i] = (d_list[max(i-1, 0)] * 2.0 + k_list[i]) / 3.0
        
        self.history_data['K'] = k_list
        self.history_data['D'] = d_list

        # Normalize price data
        self.max_price = self.history_data[self.price_field_list].max().max()
        self.min_price = self.history_data[self.price_field_list].min().min()
        self.history_data[self.price_field_list] = (self.history_data[self.price_field_list] - self.min_price) / (self.max_price - self.min_price)
        
        # Normalize volume data
        self.max_volume = self.history_data[self.volume_field_list].max().max()
        self.min_volume = self.history_data[self.volume_field_list].min().min()
        self.history_data[self.volume_field_list] = (self.history_data[self.volume_field_list] - self.min_volume) / (self.max_volume - self.min_volume)

        # TODO: A known issue is that the min/max value might vary with days. This, saved model may not available when it's changed in the future.

        # Old normalize approach
        # self.history_data = self.history_data.apply(lambda x: x / (np.max(x) - np.min(x)))

        # Add index colume for easily manipulating
        self.history_data['Index'] = range(len(self.history_data))

        # Preserve the data length
        self.data_length = len(self.history_data)

    def __del__(self):
        del self.history_data

    def restore_price(self, v):
        return v * (self.max_price - self.min_price) + self.min_price

    def ratio_to_price(self, ref_date, ref_field, ratio_array):
        ref_date = self._get_last_exist_date(ref_date - timedelta(1))
        start_price = self.history_data.at[str(ref_date), ref_field]
        fixed_ratio_array = ratio_array * 0.2 + 0.9
        price_array = np.zeros(shape=ratio_array.shape)
        price_array[0] = start_price * fixed_ratio_array[0]
        for i in range(1, len(price_array)):
            price_array[i] = price_array[i-1] * fixed_ratio_array[i]

        return self.restore_price(price_array)


    # internal data handling
    def _get_first_exist_date(self, date):

        available_date = date
        while (not (self.history_data.index == str(available_date)).any()):
            
            available_date += timedelta(1)
            if (available_date > self.default_end_date):
                # There is no legal date
                print("Input date is not available")
                return None

        return available_date

    # internal data handling
    def _get_last_exist_date(self, date):

        available_date = date
        while (not (self.history_data.index == str(available_date)).any()):
            
            available_date -= timedelta(1)
            if (available_date < self.default_start_date):
                # There is no legal date
                print("Input date is not available")
                return None

        return available_date

    # internal data handling
    def _get_range_data(self, start_date=None, end_date=None):

        if not start_date:
            start_date = self.default_start_date

        if not end_date:
            end_date = self.default_end_date

        start_date = self._get_first_exist_date(start_date)
        end_date = self._get_last_exist_date(end_date)

        start_index = self.history_data.at[str(start_date), 'Index']
        end_index = self.history_data.at[str(end_date), 'Index']

        return self.history_data[start_index:end_index + 1]

    def _convert_to_training_data(self, data, main_field_only):

        if (main_field_only):
            return data[self.main_field].to_numpy()

        return np.stack([data[field].to_numpy() for field in self.field_list], axis=1)


    def get_data_with_start_date(self, start_date, count, main_field_only):

        if start_date > self.default_end_date:
            return None

        data = self._get_range_data(start_date=start_date)[:count]

        return self._convert_to_training_data(data, main_field_only)

    def get_data_with_end_date(self, end_date, count, main_field_only):
        
        if end_date < self.default_start_date:
            return None

        data = self._get_range_data(end_date=end_date)[-count:]
        
        return self._convert_to_training_data(data, main_field_only)

    def get_data_with_range_date(self, start_date, end_date, main_field_only):
        
        if start_date > self.default_end_date or end_date < self.default_start_date:
            return None

        data = self._get_range_data(start_date=start_date, end_date=end_date)
        
        return self._convert_to_training_data(data, main_field_only)        

    def has_data(self, date) -> bool:
        return (self.history_data.index == str(date)).any()

    def get_raw_close_data(self, date):
        return self.history_data.at[str(date), 'Raw Close']

    def get_field_data_with_end_date(self, field, end_date, count):

        if end_date < self.default_start_date:
            return None

        data = self._get_range_data(end_date=end_date)[-count:]
        
        return data[field].to_numpy()



    # This function return series of stock data for training or evaluation
    # start_date: (datetime) the start date of retrieved data
    # end_date: (datetime) the end date of retrieved data
    # fit_length: (int) the length of each data
    # period: (int) the interval of start dates of each data
    # count: (int) specify the maximum used data count. Use 'None' to ignore this option.
    def get_training_and_evaluation_data(self, start_date, end_date, fit_length, eval_length, period, output_type, count=None):
        
        if start_date > self.default_end_date or end_date < self.default_start_date:
            return None

        orig_data_list = self._get_range_data(start_date, end_date)

        data_source_count = len(orig_data_list)

        if (count is None):
            used_data_count = data_source_count
            data_list = orig_data_list
        else:
            used_data_count = period * count + fit_length + eval_length

            # Only keep necessary data and drop others
            if (used_data_count <= data_source_count):
                data_list = orig_data_list[0:used_data_count]
            else:
                used_data_count = data_source_count
                data_list = orig_data_list

        # Array of final output
        data_list_all_field = []
        data_list_certain_field = []

        for i in range(used_data_count):
            fit_range = (i * period, i * period + fit_length)
            eval_range = (fit_range[1], fit_range[1] + eval_length)
            
            if eval_range[1] > used_data_count:
                # The index is out of range
                break
            
            data_all = self._convert_to_training_data(data_list[fit_range[0]:fit_range[1]], False)
            data_list_all_field.append(data_all)

            data_field = self._convert_to_training_data(data_list[eval_range[0]:eval_range[1]], True)
            if (output_type == 'Trend'):
                data_list_certain_field.append(data_field)
            elif (output_type == 'Decision'):
                ratio_list = Utils.restore_ratio_list(data_field)
                decision = np.array(Utils.make_decision_by_ratio(ratio_list), dtype=float)
                data_list_certain_field.append(decision)
            else:
                raise NameError('There is no such type %s'%(output_type))

        data_array_all_field = np.stack(data_list_all_field, axis=0)
        data_array_certain_field = np.stack(data_list_certain_field, axis=0)

        return (data_array_all_field, data_array_certain_field, data_list.axes[0])
        

    