
from datetime import date

class ModelSettings:

    DEBUG_MODE = False

    version = 'v0.2.1'
    
    TRAINING_START_DATE = date(2006, 1, 1)
    TRAINING_END_DATE = date(2017, 12, 31)
    # EVALUATION_DATE = date(2018, 11, 16)
    EVALUATION_DATE = date(2018, 1, 1)
    
    FIT_LENGTH = 150
    EVAL_LEGNTH = 20
    PERIOD = 1
    # COUNT = 3000
    # COUNT = 1800
    BATCH_SIZE = 20
    EPOCHS = 200

    MODEL_TYPE = 'Decision'
    
    STOCK_ID_LIST = [
        '2330', '2454', '3037', '3034', '2379', '8046', '6213', '3105',
        '2412', '5880', '2603', '2609',
        '0050', '0056', '00878',
    ]

    # STOCK_ID_LIST = ['3037']


    def get_save_name(stock_id, begin_date, end_date):

        build_date = date.today()

        # return './model/model%s_%s_%s_%s_%s.mdl'%(stock_id, begin_date, end_date, build_date, ModelSettings.version)
        return './model/model%s_%s.mdl'%(stock_id, ModelSettings.version)
        
    def get_load_name(stock_id):
        """ It should parse existing models and choose the nearest one """
        
        build_date = date.today()

        return './model/model%s_%s.mdl'%(stock_id, ModelSettings.version)
