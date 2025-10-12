import argparse
import torch
from experiments.exp_long_term_forecasting import Exp_Long_Term_Forecast
import random
import numpy as np
import os
import sys
import logging
import socket


# Redirect stdout and stderr to logging
class StreamToLogger:
    def __init__(self, logger, level):
        self.logger = logger
        self.level = level
        self.linebuf = ''
    
    def write(self, buf):
        for line in buf.rstrip().splitlines():
            self.logger.log(self.level, line)
    
    def flush(self):
        pass
    
def model_log(args):
    if args.strategy == "Decouple":
        setting = '{}_{}'.format(
            args.model_id,
            args.strategy)
        setting += f'_mlp{args.decouple_mlp_layers}_norm{args.decouple_include_normalized}_time{args.decouple_include_timestamp}'
        setting += f'_ve{args.decouple_use_ve}_dim{args.decouple_ve_dim}'
    else:
        setting = '{}_{}'.format(
            args.model_id,
            args.strategy)
    
    # 检查des中是否包含'time'，如果是则追加embed信息
    if 'time' in args.des.lower():
        setting += f'_{args.embed}'
        
    return setting

def log_config(args):
    dataset = args.model_id.split('_')[0]
    folder_path = f"{args.resultsPath}/terminal/" + args.model + '/' + dataset + '/'
    if not os.path.exists(folder_path):
        os.makedirs(folder_path)
    logger_file = folder_path + f"{model_log(args)}.txt"
    with open(logger_file, "w") as file:
        file.truncate(0)
    # Configure logging
    logging.basicConfig(
        level=logging.INFO,  # Adjust level as needed (e.g., DEBUG, WARNING)
        format='%(message)s',
        handlers=[
            logging.FileHandler(logger_file),
            logging.StreamHandler(sys.stdout)
        ]
    )
    sys.stdout = StreamToLogger(logging.getLogger('STDOUT'), logging.INFO)
    sys.stderr = StreamToLogger(logging.getLogger('STDERR'), logging.ERROR)

def configure_normalization_strategy(args, strategy):
    """配置不同的归一化策略"""
    # 重置所有归一化参数
    args.use_norm = False
    args.use_RevINAffine = False
    args.use_RevINStd = False
    args.use_SINorm = False
    args.use_decouple = False
    
    if strategy == "RevIN_no_affine":
        # RevIN 无affine: 成比例方差
        args.use_norm = True
        args.use_RevINStd = True
        args.use_RevINAffine = False
        
    elif strategy == "RevIN_with_affine":
        # RevIN 有affine: 可学习参数
        args.use_norm = True
        args.use_RevINStd = True
        args.use_RevINAffine = True
        
    elif strategy == "RevIN_mean_only":
        # RevIN 只去均值: 固定方差
        args.use_norm = True
        args.use_RevINStd = False
        args.use_RevINAffine = False
        
    elif strategy == "SIN":
        # SIN: 选择性归一化
        args.use_SINorm = True
        
    elif strategy == "Decouple":
        # SIN: 选择性归一化
        args.use_decouple = True
        
    return args

if __name__ == '__main__':
    fix_seed = 2023
    random.seed(fix_seed)
    torch.manual_seed(fix_seed)
    np.random.seed(fix_seed)

    parser = argparse.ArgumentParser(description='iTransformer')

    # basic config
    parser.add_argument('--is_training', type=int, required=True, default=1, help='status')
    parser.add_argument('--model_id', type=str, required=True, default='test', help='model id')
    parser.add_argument('--model', type=str, required=True, default='iTransformer',
                        help='model name, options: [iTransformer, iInformer, iReformer, iFlowformer, iFlashformer]')

    # data loader
    parser.add_argument('--data', type=str, required=True, default='custom', help='dataset type')
    parser.add_argument('--root_path', type=str, default='./data/electricity/', help='root path of the data file')
    parser.add_argument('--data_path', type=str, default='electricity.csv', help='data csv file')
    parser.add_argument('--features', type=str, default='M',
                        help='forecasting task, options:[M, S, MS]; M:multivariate predict multivariate, S:univariate predict univariate, MS:multivariate predict univariate')
    parser.add_argument('--target', type=str, default='OT', help='target feature in S or MS task')
    parser.add_argument('--freq', type=str, default='h',
                        help='freq for time features encoding, options:[s:secondly, t:minutely, h:hourly, d:daily, b:business days, w:weekly, m:monthly], you can also use more detailed freq like 15min or 3h')
    parser.add_argument('--checkpoints', type=str, default='./checkpoints/', help='location of model checkpoints')

    # forecasting task
    parser.add_argument('--seq_len', type=int, default=96, help='input sequence length')
    parser.add_argument('--label_len', type=int, default=48, help='start token length') # no longer needed in inverted Transformers
    parser.add_argument('--pred_len', type=int, default=96, help='prediction sequence length')

    # model define
    parser.add_argument('--enc_in', type=int, default=7, help='encoder input size')
    parser.add_argument('--dec_in', type=int, default=7, help='decoder input size')
    parser.add_argument('--c_out', type=int, default=7, help='output size') # applicable on arbitrary number of variates in inverted Transformers
    parser.add_argument('--d_model', type=int, default=512, help='dimension of model')
    parser.add_argument('--n_heads', type=int, default=8, help='num of heads')
    parser.add_argument('--e_layers', type=int, default=2, help='num of encoder layers')
    parser.add_argument('--d_layers', type=int, default=1, help='num of decoder layers')
    parser.add_argument('--d_ff', type=int, default=2048, help='dimension of fcn')
    parser.add_argument('--moving_avg', type=int, default=25, help='window size of moving average')
    parser.add_argument('--factor', type=int, default=1, help='attn factor')
    parser.add_argument('--distil', action='store_false',
                        help='whether to use distilling in encoder, using this argument means not using distilling',
                        default=True)
    parser.add_argument('--dropout', type=float, default=0.1, help='dropout')
    parser.add_argument('--embed', type=str, default='timeF',
                        help='time features encoding, options:[timeF, fixed, learned]')
    parser.add_argument('--activation', type=str, default='gelu', help='activation')
    parser.add_argument('--output_attention', action='store_true', help='whether to output attention in ecoder')

    # optimization
    parser.add_argument('--num_workers', type=int, default=10, help='data loader num workers')
    parser.add_argument('--itr', type=int, default=1, help='experiments times')
    parser.add_argument('--train_epochs', type=int, default=10, help='train epochs')
    parser.add_argument('--batch_size', type=int, default=32, help='batch size of train input data')
    parser.add_argument('--patience', type=int, default=3, help='early stopping patience')
    parser.add_argument('--learning_rate', type=float, default=0.0001, help='optimizer learning rate')
    parser.add_argument('--des', type=str, default='test', help='exp description')
    parser.add_argument('--loss', type=str, default='MSE', help='loss function')
    parser.add_argument('--lradj', type=str, default='type1', help='adjust learning rate')
    parser.add_argument('--use_amp', action='store_true', help='use automatic mixed precision training', default=False)

    # GPU
    parser.add_argument('--use_gpu', type=bool, default=True, help='use gpu')
    parser.add_argument('--gpu', type=int, default=0, help='gpu')
    parser.add_argument('--use_multi_gpu', action='store_true', help='use multiple gpus', default=False)
    parser.add_argument('--devices', type=str, default='0,1,2,3', help='device ids of multile gpus')

    # iTransformer
    parser.add_argument('--exp_name', type=str, required=False, default='MTSF',
                        help='experiemnt name, options:[MTSF, partial_train]')
    parser.add_argument('--channel_independence', type=bool, default=False, help='whether to use channel_independence mechanism')
    parser.add_argument('--inverse', action='store_true', help='inverse output data', default=False)
    parser.add_argument('--target_root_path', type=str, default='./data/electricity/', help='root path of the data file')
    parser.add_argument('--target_data_path', type=str, default='electricity.csv', help='data file')
    parser.add_argument('--efficient_training', type=bool, default=False, help='whether to use efficient_training (exp_name should be partial train)') # See Figure 8 of our paper for the detail
    parser.add_argument('--use_norm', type=int, default=True, help='use norm and denorm')
    parser.add_argument('--partial_start_index', type=int, default=0, help='the start index of variates for partial training, '
                                                                           'you can select [partial_start_index, min(enc_in + partial_start_index, N)]')
    
    parser.add_argument('--strategy', type=str, default='RevIN_no_affine', help='["RevIN_no_affine", "RevIN_with_affine", "RevIN_mean_only", "SIN", "Decouple"]')
    parser.add_argument('--use_RevINAffine', type=int, default=False)
    parser.add_argument('--use_RevINStd', type=int, default=True)
    parser.add_argument('--use_SINorm', type=int, default=False)
    parser.add_argument('--SINorm_tau', type=float, default=0.9, help='tau in SINorm')
    parser.add_argument('--use_decouple', type=int, default=False)
    parser.add_argument('--use_eps_in_denorm', type=int, default=True, help='whether to use eps in RevIN denormalization')
    parser.add_argument('--test_zero_input', type=int, default=False, help='whether to test with zero input for RevIN')
    parser.add_argument('--resultsPath', type=str, default='./results')
    parser.add_argument('--decouple_mlp_layers', type=int, default=2)
    parser.add_argument('--decouple_include_normalized', type=int, default=True)
    parser.add_argument('--decouple_include_timestamp', type=int, default=True)
    parser.add_argument('--decouple_use_ve', type=int, default=True)
    parser.add_argument('--decouple_ve_dim', type=int, default=256)
    parser.add_argument('--d_mark', type=int, default=8)
    
    

    args = parser.parse_args()
    args.use_gpu = True if torch.cuda.is_available() and args.use_gpu else False

    if args.use_gpu and args.use_multi_gpu:
        args.devices = args.devices.replace(' ', '')
        device_ids = args.devices.split(',')
        args.device_ids = [int(id_) for id_ in device_ids]
        args.gpu = args.device_ids[0]

    args = configure_normalization_strategy(args, args.strategy)

    if args.test_zero_input:
        args.use_eps_in_denorm = False

    Exp = Exp_Long_Term_Forecast

    # args.train_epochs = 1
    # args.is_training = 0

    if args.is_training:
        log_config(args)
    print('Args in experiment:')
    print(args)
    if args.is_training:
        for ii in range(args.itr):
            # setting record of experiments
            setting = '{}_{}'.format(model_log(args), ii)

            exp = Exp(args)  # set experiments
            print('>>>>>>>start training : {}>>>>>>>>>>>>>>>>>>>>>>>>>>'.format(setting))
            exp.train(setting)

            print('>>>>>>>testing : {}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<'.format(setting))
            exp.test(setting)
            # exp.PlotFigures(setting)

            torch.cuda.empty_cache()
    else:
        ii = 0
        setting = '{}_{}'.format(model_log(args), ii)

        exp = Exp(args)  # set experiments
        print('>>>>>>>testing : {}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<'.format(setting))
        exp.test(setting, test=1)
        
        # exp.PlotFigures(setting)
        # exp.plot_model_comparison()

        # exp.plot_theory_validation(setting)

        exp.plot_decouple_comparison(setting)

        torch.cuda.empty_cache()
