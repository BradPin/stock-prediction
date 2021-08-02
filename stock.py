# system
from datetime import date, datetime
from datetime import timedelta
from os import path
from os import system

# math
import numpy as np

# visualize
import matplotlib.pyplot as plt

# lib
from data_manager import DataManager
from models import StockModel
from model_settings import ModelSettings

def main():

    run_auto_process()

    #run_trend_and_plot()


def run_auto_process():
    
    system('py ./model_builder.py')
    system('py ./performance_test.py')

def run_trend_and_plot():

    ### settings ###
    STOCK_ID = '2379'

    TRAINING_START_DATE = ModelSettings.TRAINING_START_DATE
    TRAINING_END_DATE = ModelSettings.TRAINING_END_DATE
    FIT_LENGTH = ModelSettings.FIT_LENGTH
    EVAL_LEGNTH = ModelSettings.EVAL_LEGNTH
    PERIOD = ModelSettings.PERIOD
    # COUNT = ModelSettings.COUNT
    BATCH_SIZE = ModelSettings.BATCH_SIZE
    # EPOCHS = ModelSettings.EPOCHS
    EPOCHS = 20

    PREDICT_DATE = date.today()

    ### data handling ###
    data_manager = DataManager(STOCK_ID)

    test_data = data_manager.get_training_and_evaluation_data(
        start_date=TRAINING_START_DATE, 
        end_date=TRAINING_END_DATE,
        fit_length=FIT_LENGTH, 
        eval_length=EVAL_LEGNTH, 
        period=PERIOD,
        output_type='Trend',
        count=None,
        )

    input_shape = test_data[0].shape[1:]
    output_length = test_data[1].shape[1]
    trainging_data_count = test_data[0].shape[0]

    ### setup training model structure ###
    model = StockModel(input_shape, output_length, type='Trend')
    model.print_summary()

    ### train / load model ###
    str = input('Load existing model?(Y/n)')
    do_model_fitting = True
    # model_file_name = './model/model%s_%s_%d_%d_%d_%d_%d_%d.mdl'%(STOCK_ID, TRAINING_START_DATE, FIT_LENGTH, EVAL_LEGNTH, PERIOD, COUNT, BATCH_SIZE, EPOCHS)
    model_file_name = ModelSettings.get_load_name(STOCK_ID)
    if (str.lower() != 'n'):
        if (path.exists(model_file_name)):
            model.load_from_file(model_file_name)
            do_model_fitting = False
        else:
            print('Failed to find existing model, run fitting process instead.')
    
    if (do_model_fitting):
        model.fit(test_data[0], test_data[1], batch_size=BATCH_SIZE, epochs=EPOCHS)
        model.evaluate(test_data[0], test_data[1])
        str = input('Save model?(Y/n)')
        if (str.lower() != 'n'):
            model.save_to_file(model_file_name)

    ### visualize the evaluation result ###
    def plot_price_result(prediction=None, ground_truth=None):
        if (prediction is not None):
            plt.plot(data_manager.restore_price(prediction), label='Prediction')
        if (ground_truth is not None):
            plt.plot(data_manager.restore_price(ground_truth), label='Ground Truth')
        plt.legend()
        plt.show()

    def plot_ratio_result(start_date, prediction=None, ground_truth=None):
        if (prediction is not None):
            plt.plot(data_manager.ratio_to_price(start_date, 'Adj Close', prediction), label='Prediction')
        if (ground_truth is not None):
            plt.plot(data_manager.ratio_to_price(start_date, 'Adj Close', ground_truth), label='Ground Truth')
        plt.legend()
        plt.show()

    ### test results with training data (it should have high accuracy) ###
    while (True):
        str = input('Select an index(0 to %d, n=next):'%(trainging_data_count-1))
        if (str == '' or str.lower() == 'n'):
            break
        prediction = model.predict_multi_data(test_data[0])
        ground_truth = test_data[1]
        index = int(str)
        if (index < len(prediction)):
            print('Date:', test_data[2][index*PERIOD], ' || ', test_data[2][index*PERIOD+FIT_LENGTH], ' || ', test_data[2][index*PERIOD+FIT_LENGTH+EVAL_LEGNTH])
            # plot_price_result(prediction[index], ground_truth[index])
            plot_ratio_result(test_data[2][index*PERIOD+FIT_LENGTH].date(), prediction[index], ground_truth[index])
    
    # evaluate the performance of prediction
    print('Final date:', test_data[2][-1])
    while (True):
        str = input('Select date to evalution(n=next)')
        if (str == '' or str.lower() == 'n'):
            break
        try:
            evaluate_date = date.fromisoformat(str)
        except:
            print('Cannot convert input string to date, please input again.')
        else:
            evaluate_input = data_manager.get_data_with_end_date(evaluate_date-timedelta(1), FIT_LENGTH, False)
            evaluate_ground_truth = data_manager.get_data_with_start_date(evaluate_date, EVAL_LEGNTH, True)
            # model.predict_and_compare(evaluate_input, evaluate_ground_truth)
            prediction = model.predict_single_data(evaluate_input)
            # plot_price_result(prediction, evaluate_ground_truth)
            plot_ratio_result(evaluate_date, prediction, evaluate_ground_truth)

    
    # actual prediction (no ground truth)
    predict_input = data_manager.get_data_with_end_date(PREDICT_DATE, FIT_LENGTH, False)
    prediction = model.predict_single_data(predict_input)
    # plot_price_result(prediction)
    plot_ratio_result(PREDICT_DATE, prediction)


    print("=====END=====")




if __name__ == '__main__':
    main()