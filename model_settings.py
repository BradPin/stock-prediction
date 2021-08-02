
from datetime import date

class ModelSettings:

    DEBUG_MODE = False

    version = 'v0.2.4'
    
    TRAINING_START_DATE = date(2006, 1, 1)
    TRAINING_END_DATE = date(2020, 12, 31)
    EVALUATION_START_DATE = date(2021, 1, 1)
    EVALUATION_END_DATE = date.today()
    
    FIT_LENGTH = 200
    EVAL_LEGNTH = 30
    PERIOD = 1
    BATCH_SIZE = 20
    EPOCHS = 50

    MODEL_TYPE = 'Decision'     # 'Trend', 'Decision'
    MIX_TRAINING = True
    RUN_EVALUATION = True

    # TODO: Add '.TW' in stock id  (test 3105.TWO / 3105.TW)
    STOCK_ID_LIST_TEST = [
        '3105.TWO', '2454.TW'
    ]

    # STOCK_ID_LIST = ['2330', '2454', '3037', '3034', '2412']

    STOCK_ID_LIST_COMMON = [
        '2330.TW',  '2454.TW',  '3037.TW',  '3034.TW',  '2379.TW', 
        '8046.TW',  '6213.TW',  '2412.TW',  '5880.TW',  '2603.TW', 
        '2609.TW',
    ]

    STOCK_ID_LIST_ELEC = [
        '2330.TW',  '3034.TW',  '2454.TW',  '6213.TW',  '2383.TW', 
        '2379.TW',  '3037.TW',  '3105.TWO', '8046.TW',  '6533.TW', 
        '2317.TW',  '2376.TW',  '2353.TW',  '3008.TW',  '3481.TW', 
        '2303.TW',  
    ]

    STOCK_ID_LIST_MIX = [
        '2330.TW',  '3034.TW',  '2454.TW',  '6213.TW',  '2383.TW', 
        '2379.TW',  '3037.TW',  '3105.TWO', '8046.TW',  '6533.TW', 
        '2317.TW',  '2376.TW',  '2353.TW',  '3008.TW',  '3481.TW', 
        '2303.TW',  '2610.TW',  '8454.TW',  '2884.TW',  '6230.TW', 
        '2603.TW',  '2618.TW',  '3035.TW',  '2881.TW',  '2609.TW', 
        '2345.TW',  '1477.TW',  '3324.TW',  '5471.TW',  '3122.TW', 
    ]
    
    STOCK_ID_LIST = STOCK_ID_LIST_MIX



    def get_save_name(stock_id):

        build_date = date.today()

        # return './model/model%s_%s_%s_%s_%s.mdl'%(stock_id, begin_date, end_date, build_date, ModelSettings.version)
        return './model/model%s_%s.mdl'%('all_stock' if ModelSettings.MIX_TRAINING else stock_id, ModelSettings.version)
        
    def get_load_name(stock_id):
        """ It should parse existing models and choose the nearest one """
        
        build_date = date.today()

        return './model/model%s_%s.mdl'%('all_stock' if ModelSettings.MIX_TRAINING else stock_id, ModelSettings.version)
