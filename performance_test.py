
# system
from datetime import date, datetime
from datetime import timedelta
from os import path
import time

# math
import math
from utils import Utils
import numpy as np
from tensorflow.python.keras.engine.training import Model

# lib
from data_manager import DataManager
from models import StockModel
from model_settings import ModelSettings
from utils import Utils

class Assets:

    def __init__(self) -> None:
        self.deposit = 100000.0   # K
        self.own_stock = {}
        for stock_id in ModelSettings.STOCK_ID_LIST:
            self.own_stock[stock_id] = 0

    def _buy_stock(self, stock_id, price, number):
        self.deposit -= price * number
        self.own_stock[stock_id] += number

    def _sell_stock(self, stock_id, price, number):
        self.deposit += price * number * 0.995
        self.own_stock[stock_id] -= number

    def buy_all(self, stock_id, price):
        number = math.floor(self.deposit / price)
        self._buy_stock(stock_id, price, number)

        return number

    def sell_all(self, stock_id, price):
        number = self.own_stock[stock_id]
        self._sell_stock(stock_id, price, number)

        return number

    def can_buy(self, price):
        return self.deposit > price

    def can_sell(self, stock_id):
        return self.own_stock[stock_id] > 0


def calculate_decision(first_price, price_list) -> int:

    count = 0

    for i in range(len(price_list)):
        ratio = price_list[i] / first_price - 1.0

        threshold = 0.03 + 0.001 * i
        # threshold = 0.03
        # threshold = 0.01 + 0.001 * i

        if (ratio > threshold):
            count += 1
        elif (ratio < -threshold):
            count -= 1
        else:
            count = 0

        if (count > 2):
            return 1
        if (count < -5):
            return -1

    return 0



def main():

    output_log_list = []
    
    for stock_id in ModelSettings.STOCK_ID_LIST:
        if ModelSettings.DEBUG_MODE:
            run_stock(stock_id, False, False, output_log_list)
            if ModelSettings.RUN_EVALUATION:
                run_stock(stock_id, False, True, output_log_list)
                run_stock(stock_id, True, False, output_log_list)
        else:
            try:
                run_stock(stock_id, False, False, output_log_list)
                if ModelSettings.RUN_EVALUATION:
                    run_stock(stock_id, False, True, output_log_list)
                    run_stock(stock_id, True, False, output_log_list)
            except:
                print('An error occurs while executing stock %s. Skipped!'%(stock_id))
        time.sleep(5 if not ModelSettings.DEBUG_MODE else 1)

    print('========================= Summary =========================')

    for str in output_log_list:
        print(str)

def run_stock(stock_id, evaluation, reverse, output_log_list):

    op_start_date = ModelSettings.EVALUATION_START_DATE - timedelta(365 if evaluation else 0)
    op_end_date = ModelSettings.EVALUATION_END_DATE - timedelta(365 if evaluation else 0)

    data_manager = DataManager(stock_id)
    my_assets = Assets()
    
    # TODO: The reason of getting this data is only for the input/output shape of training model.
    #       It should be removed and use other reasonable solution for it.
    test_data = data_manager.get_training_and_evaluation_data(
        start_date=ModelSettings.TRAINING_START_DATE,
        end_date=ModelSettings.TRAINING_END_DATE,
        fit_length=ModelSettings.FIT_LENGTH, 
        eval_length=ModelSettings.EVAL_LEGNTH, 
        period=ModelSettings.PERIOD,
        output_type=ModelSettings.MODEL_TYPE
        )

    input_shape = test_data[0].shape[1:]
    output_length = test_data[1].shape[1]

    model = StockModel(input_shape, output_length, type=ModelSettings.MODEL_TYPE)
    model_file_name = ModelSettings.get_load_name(stock_id)
    
    if (path.exists(model_file_name)):
        model.load_from_file(model_file_name)

        print("Successfully load stock model")

        price = 0
        first_price = -1
        op_date = op_start_date
        while (op_date <= op_end_date):
            if (data_manager.has_data(op_date)): # It's a dealing day
                price = data_manager.get_raw_close_data(op_date)

                # record the first price
                if (first_price < 0):
                    first_price = price

                evaluate_input = data_manager.get_data_with_end_date(op_date, ModelSettings.FIT_LENGTH, False)
                prediction = model.predict_single_data(evaluate_input)

                if (ModelSettings.MODEL_TYPE == 'Trend'):
                    restored_price = data_manager.ratio_to_price(op_date+timedelta(1), 'Adj Close', prediction)

                    # decision = calculate_decision(price, restored_price)
                    decision = Utils.make_decision_by_price(price, restored_price)
                elif (ModelSettings.MODEL_TYPE == 'Decision'):
                    decision = np.argmax(prediction) - 1

                if reverse:
                    decision = -decision

                if (decision > 0 and my_assets.can_buy(price)):
                    number = my_assets.buy_all(stock_id, price)
                    print('=== [%s] Buy %d stock %s with price %f. Left deposit %f===  %s'%(op_date, number, stock_id, price, my_assets.deposit, prediction))
                elif (decision < 0 and my_assets.can_sell(stock_id)):
                    number = my_assets.sell_all(stock_id, price)
                    print('=== [%s] Sell %d stock %s with price %f. Left deposit %f===  %s'%(op_date, number, stock_id, price, my_assets.deposit, prediction))
                
                # print('>> Date: %10s Price: %8f buy:%6f sell:%6f'%(op_date, price, prediction[2], prediction[0]))

            op_date += timedelta(1)
        
        number = my_assets.sell_all(stock_id, price)
        print('=== [%s] Sell %d stock %s with price %f. Left deposit %f==='%(op_date, number, stock_id, price, my_assets.deposit))

        
        # record the last price
        last_price = price

        output_log = '%s[%s] The stock [%s]: final deposit: %f, price %s: %f%% %s'%(
            '\x1b[36m' if evaluation else '\x1b[32m' if reverse else '\x1b[33m',
            'EVAL' if evaluation else 'REVR' if reverse else 'PRED',
            stock_id,
            my_assets.deposit,
            'increased' if last_price > first_price else 'decreased', 
            (last_price - first_price) / first_price * 100.0,
            '\x1b[0m',
        )

        print(output_log)
        output_log_list.append(output_log)
        
    del model
    del data_manager


if __name__ == '__main__':
    main()

