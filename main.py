import numpy as np
import torch
import argparse
import os
import pickle
import sys
import traceback
import shutil
from time import time
from tensorboard_logger import configure, log_value
from aj_ode.model_aj import AJ_MIMO
from aj_ode.train import EpochTrainer
from util import SimpleLogger, init_weights, array_operate_with_nan, get_Dataset, visualize_prediction, t2np, \
    draw_table, draw_table_all, calculation_ms, get_Dataset_one, get_bouncing_ball_dataset, \
    visualize_bouncing_ball_prediction
from datetime import timezone, timedelta,datetime


GPU = torch.cuda.is_available()
parent = os.path.dirname(sys.path[0])
sys.path.append(parent)
"""
potentially varying input parameters
"""
parser = argparse.ArgumentParser(description='Models for Continuous Stirred Tank dataset')
# model architecture
parser.add_argument("--k_h", type=int, default=20, help="dimension of hidden state")
# in case method == 'variable'
RKchoices = ['euler', 'midpoint', 'rk4']
parser.add_argument("--scheme", type=str, default='euler', choices=RKchoices, help='Runge-Kutta training scheme')
# training
parser.add_argument("--batch_size", type=int, default=4000, help="batch size")
parser.add_argument("--visualization_len", type=int, default=2000, help="The length of visualization.")
parser.add_argument("--epochs", type=int, default=200, help="Number of epochs")
parser.add_argument("--lr", type=float, default=0.005, help="learning rate")
parser.add_argument("--bptt", type=int, default=800, help="bptt")
parser.add_argument("--l2", type=float, default=0., help="L2 regularization")
parser.add_argument("--save", type=str, default='results', help="experiment logging folder")
parser.add_argument("--eval_epochs", type=int, default=10, help="validation every so many epochs")
parser.add_argument("--seed", type=int, default=None, help="random seed")
parser.add_argument("--powertime", type=int, default=1800, help="powertime")

# ODE_AJ
parser.add_argument("--aj_yaml", type=str, default='aj_ns', help="The setting of aj ode")
parser.add_argument("--aj_known", action="store_true",
                    help="The states of aj for each positions are known in test and evaluation.")
# during development
parser.add_argument("--reset", action="store_true", help="reset even if same experiment already finished")
parser.add_argument("--debug", action="store_true", help="debug mode, for acceleration")

#files = ['P-1.7k.csv','P-3.8K.csv','P-4.2k.csv','P-6.3k.csv']
parser.add_argument("--datasets_folder", type=str, default='./data')
parser.add_argument("--datasets", type=list, default=['P-1.7k','P-3.8k','P-4.2k','P-6.3k'], help="datasets")
parser.add_argument("--mymodel", type=str, default='merge', choices=['merge', 'rnn', 'one','cde'])
parser.add_argument("--dataset_type", type=str, default='cooling', choices=['cooling', 'bouncing_ball'],
                    help="Choose which dataset pipeline to use.")
paras = parser.parse_args()
hard_reset = paras.reset

datasets_folder = paras.datasets_folder
# if paras.save already exists and contains log.txt:
# reset if not finished, or if hard_reset
paras.save = os.path.join('results', paras.save)
log_file = os.path.join(paras.save, 'log.txt')
if os.path.isfile(log_file):
    with open(log_file, 'r', encoding='utf-8', errors='ignore') as f:
        content = f.read()
        completed = 'Finished' in content
        if 'tmp' not in paras.save and completed and not hard_reset:
            print('Exit; already completed and no hard reset asked.')
            sys.exit()  # do not overwrite folder with current experiment
        else:  # reset folder
            shutil.rmtree(paras.save, ignore_errors=True)



# setup logging
logging = SimpleLogger(log_file) #log to file
configure(paras.save) #tensorboard logging
logging('Args: {}'.format(paras))





"""
fixed input parameters
"""
GPU = torch.cuda.is_available()
logging('Using GPU?', GPU)

# set random seed for reproducibility
if paras.seed is None:
    paras.seed = np.random.randint(1000000)
torch.manual_seed(paras.seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(paras.seed)
np.random.seed(paras.seed)

logging('Random seed', paras.seed)

"""
Load data
"""

datasets = paras.datasets if paras.dataset_type == 'cooling' else ['bouncing_ball']
all_sqe_nums = {}
bouncing_splits = {}
len_sqe = []
if paras.debug and paras.dataset_type == 'cooling': # Using short dataset for acceleration
    Xtrain, Ytrain, ttrain, strain = [df.to_numpy(dtype=np.float32) for df in get_Dataset(datasets_folder+'/train_P-1.7k.csv')]
    Xdev, Ydev, tdev, sdev = [df.to_numpy(dtype=np.float32) for df in get_Dataset(datasets_folder+'/P-1.7k.csv')]
    len_sqe.append(0)
    len_sqe.append(int(Xtrain.size / 2))
    all_sqe_nums['train'] =len_sqe
elif paras.dataset_type == 'bouncing_ball':
    train_path = os.path.join(datasets_folder, 'bouncing_ball.npz')
    test_path = os.path.join(datasets_folder, 'bouncing_ball_test.npz')
    Xtrain, Ytrain, ttrain, strain, bb_seq_len, bb_seq_num = get_bouncing_ball_dataset(train_path)
    bouncing_splits['train'] = (Xtrain, Ytrain, ttrain, strain, bb_seq_len, bb_seq_num)
    bouncing_splits['dev'] = get_bouncing_ball_dataset(test_path)
    bouncing_splits['test'] = bouncing_splits['dev']
    for seq_idx in range(bb_seq_num):
        start = seq_idx * bb_seq_len
        end = start + bb_seq_len
        all_sqe_nums[f'{datasets[0]}_{seq_idx}'] = [start, end]
    paras.bptt = min(paras.bptt, max(1, bb_seq_len // 2))
    paras.visualization_len = min(paras.visualization_len, bb_seq_len)
else:
    Xtrain=[]
    Ytrain=[]
    ttrain=[]
    strain=[]
    Xtrain =np.array(Xtrain)
    for everdata in datasets:
        len_sqe = []
        len_sqe.append(int(Xtrain.size/2))
        if paras.mymodel == 'one':
            X, Y, t, s = [df.to_numpy(dtype=np.float32) for df in get_Dataset_one(datasets_folder+'/train_' + everdata + '.csv')]
        else:
            X, Y, t, s = [df.to_numpy(dtype=np.float32) for df in get_Dataset(datasets_folder+'/train_'+everdata+'.csv')]
        Xtrain = np.append(Xtrain,X).reshape(-1, 2)
        Ytrain = np.append(Ytrain,Y).reshape(-1, 3)
        ttrain = np.append(ttrain,t).reshape(-1, 1)
        strain = np.append(strain,s).reshape(-1, 1)
        len_sqe.append(int(Xtrain.size / 2))
        all_sqe_nums[everdata] = len_sqe


dttrain = np.append(ttrain[1:] - ttrain[:-1], ttrain[1]-ttrain[0]).reshape(-1, 1)
dttrain[dttrain < -0.1] = 0.1


k_in = Xtrain.shape[1]
k_out = Ytrain.shape[1]


Ntrain = Xtrain.shape[0]


def load_raw_split(dataset_name, split):
    if paras.dataset_type == 'bouncing_ball':
        key = 'train' if split == 'train' else 'dev' if split == 'dev' else 'test'
        return bouncing_splits[key][:4]
    loader = get_Dataset_one if paras.mymodel == 'one' else get_Dataset
    prefix = 'train_' if split == 'train' else ''
    path = os.path.join(datasets_folder, '{}{}.csv'.format(prefix, dataset_name))
    return [df.to_numpy(dtype=np.float32) for df in loader(path)]


def normalize_split(X, Y, t, s):
    dt = np.append(t[1:] - t[:-1], t[1] - t[0]).reshape(-1, 1)
    dt[dt < -0.1] = 0.1
    Y_norm = (Y - Y_mean) / Y_std
    X_norm = (X - X_mean) / X_std
    return X_norm, Y_norm, dt, s


def compute_duration_metrics(model, X_tn, Y_tn, dt_tn, s_tn):
    """
    Evaluate stop-time prediction (state duration) using the auxiliary predictor in states_classification.
    Returns a dict with mae/rmse/count or None if the model/config does not provide stop-time outputs.
    """
    with torch.no_grad():
        outputs_posterior, states_posterior = model.forward_posterior(
            X_tn, torch.cat([X_tn, Y_tn], dim=-1), aj_states=s_tn, dt=dt_tn)

        prev_states = torch.cat([states_posterior[:, :1, :], states_posterior[:, :-1, :]], dim=1)
        yt_ht = prev_states[..., :-2]
        cum_t = prev_states[..., -2:-1] + dt_tn
        s_prev = prev_states[..., -1:]
        s_cum = torch.sigmoid(cum_t)

        _, _, extra_info = model.states_classification(
            torch.cat([yt_ht, cum_t, s_prev], dim=-1),
            inputs=X_tn, t=s_cum
        )
        if 'predicted_stop_cum_time' not in extra_info:
            return None

        stop_time_label = torch.zeros_like(extra_info['real_cum_time']) * float('nan')
        stop_time_label_tmp = torch.zeros_like(stop_time_label[:, 0]) * float('nan')
        for l in reversed(range(stop_time_label.size()[1])):
            updated_place = (s_tn[:, l] != s_prev[:, l]).squeeze(dim=1)
            if torch.any(updated_place):
                stop_time_label_tmp[updated_place] = extra_info['real_cum_time'][updated_place, l]
                stop_time_label[:, l] = stop_time_label_tmp.detach().clone()

        not_null_indices = ~torch.logical_or(
            torch.isnan(stop_time_label),
            torch.isnan(extra_info['predicted_stop_cum_time']),
        )
        if not torch.any(not_null_indices):
            return None

        diff = extra_info['predicted_stop_cum_time'][not_null_indices] - stop_time_label[not_null_indices]
        mae = diff.abs().mean().item()
        rmse = torch.sqrt((diff ** 2).mean()).item()
        count = int(not_null_indices.sum().item())
        return {'mae': mae, 'rmse': rmse, 'count': count}


"""
evaluation function
RRSE error
"""
def prediction_error(truth, prediction):
    length = min(truth.shape[0], prediction.shape[0])
    truth, prediction = truth[-length:], prediction[-length:]
    if len(truth.shape) == 1:
        indices = np.logical_and(~np.isnan(truth), ~np.isnan(prediction))
        truth, prediction = truth[indices], prediction[indices]
        se = np.sum((truth - prediction) ** 2, axis=0)  # summed squared error per channel
        rse = se / np.sum((truth - np.mean(truth, axis=0))**2)  # relative squared error
        rrse = np.mean(np.sqrt(rse))  # square root, followed by mean over channels
        return 100 * rrse  # in percentage
    results = [prediction_error(truth[:, i], prediction[:, i]) for i in range(truth.shape[-1])]
    return np.mean(results)



Y_mean, Y_std = array_operate_with_nan(Ytrain, np.mean), array_operate_with_nan(Ytrain, np.std)
Ytrain = (Ytrain - Y_mean) / Y_std

X_mean, X_std = array_operate_with_nan(Xtrain, np.mean), array_operate_with_nan(Xtrain, np.std)
Xtrain = (Xtrain - X_mean) / X_std
dt_mean = np.mean(dttrain)




# Generating a new model
import yaml
if paras.dataset_type == 'bouncing_ball' and paras.aj_yaml == 'aj_ns':
    logging('Dataset type is bouncing_ball; switching aj_yaml to bouncing_ball.')
    paras.aj_yaml = 'bouncing_ball'

fs = open('./aj_ode/transformations/{}.yaml'.format(paras.aj_yaml), encoding='UTF-8', mode='r')
aj_setting = yaml.load(fs, Loader=yaml.FullLoader)
for ode in aj_setting['odes']:
    if 'y_type' in ode and len(ode['y_type']) != k_out:
        logging('Adjusting y_type length from {} to {}'.format(len(ode['y_type']), k_out))
        ode['y_type'] = ode['y_type'][:k_out]

model = AJ_MIMO(aj_setting['ode_nums'], 1, k_in, k_out, paras.k_h, y_mean=Y_mean, y_std=Y_std,
                 odes_para=aj_setting['odes'],
                 ode_2order=aj_setting['ode_2order'],
                 transformations=aj_setting['transformations'],
                 state_transformation_predictor=aj_setting['predictors'], cell_type=paras.mymodel,
                 Ly_share=aj_setting['Ly_share'],
                scheme=paras.scheme)

model.apply(init_weights)




if GPU:
    model = model.cuda()

params = sum([np.prod(p.size()) for p in model.parameters()])
logging('\n(scheme %s) with %d trainable parameters' % (paras.scheme, params))
for n, p in model.named_parameters():
    p_params = np.prod(p.size())
    print('\t%s\t%d (cuda: %s)'%(n, p_params, str(p.is_cuda)))

logging('Architecture: ', model)
log_value('model/params', params, 0)

optimizer = torch.optim.Adam(model.parameters(), lr=paras.lr, weight_decay=paras.l2)



trainer = EpochTrainer(model, optimizer, paras.epochs, Xtrain, Ytrain, strain, dttrain,
                       batch_size=paras.batch_size, gpu=GPU, bptt=paras.bptt,all_sqe_nums=all_sqe_nums, save_dir=paras.save,
                       logging=logging, debug=paras.debug,mymodel = paras.mymodel)  #dttrain ignored for all but 'variable' methods
t00 = time()
best_dev_error = 1.e5
best_dev_epoch = 1
error_test = -1
error_test_sum = float('nan')

max_epochs_no_decrease = 30  # If error in dev does not decrease in long time, the training will be paused early.


try:  # catch error and redirect to logger

    for epoch in range(1, paras.epochs + 1):
        mse_train = trainer(epoch)
        if epoch % paras.eval_epochs == 0:
            with torch.no_grad():
                model.eval()
                error_dev_sum = 0
                # corresponding test result:
                for everdata in datasets:
                    Xtrain_raw, Ytrain_raw, ttrain_raw, strain = load_raw_split(everdata, 'train')
                    Xdev_raw, Ydev_raw, tdev_raw, sdev = load_raw_split(everdata, 'dev')

                    Xtrain_norm, Ytrain_norm, dttrain, strain = normalize_split(Xtrain_raw, Ytrain_raw, ttrain_raw, strain)
                    Xdev_norm, Ydev_norm, dtdev, sdev = normalize_split(Xdev_raw, Ydev_raw, tdev_raw, sdev)

                    Xtrain_tn = torch.tensor(Xtrain_norm, dtype=torch.float).unsqueeze(0)  # (1, Ntrain, k_in)
                    Ytrain_tn = torch.tensor(Ytrain_norm, dtype=torch.float).unsqueeze(0)  # (1, Ntrain, k_out)
                    dttrain_tn = torch.tensor(dttrain, dtype=torch.float).unsqueeze(0)  # (1, Ntrain, 1)
                    strain_tn = torch.tensor(strain, dtype=torch.int).unsqueeze(0)  # (1, Ntrain, 1)
                    Xdev_tn = torch.tensor(Xdev_norm, dtype=torch.float).unsqueeze(0)  # (1, Ndev, k_in)
                    Ydev_tn = torch.tensor(Ydev_norm, dtype=torch.float).unsqueeze(0)  # (1, Ndev, k_out)
                    dtdev_tn = torch.tensor(dtdev, dtype=torch.float).unsqueeze(0)  # (1, Ndev, 1)
                    sdev_tn = torch.tensor(sdev, dtype=torch.int).unsqueeze(0)  # (1, Ntrain, 1)
                    if GPU:
                        Xtrain_tn = Xtrain_tn.cuda()
                        Ytrain_tn = Ytrain_tn.cuda()
                        dttrain_tn = dttrain_tn.cuda()
                        Xdev_tn = Xdev_tn.cuda()
                        Ydev_tn = Ydev_tn.cuda()
                        dtdev_tn = dtdev_tn.cuda()
                        strain_tn, sdev_tn = [s.cuda() for s in [strain_tn, sdev_tn]]

                    Ytrain_pred, htrain_pred = model.encoding_plus_predict(
                        Xtrain_tn,  dttrain_tn,  Ytrain_tn[:, :paras.bptt], strain_tn[:, :paras.bptt], paras.bptt,
                        strain_tn[:, paras.bptt:])
                    error_train = prediction_error(Ytrain_norm[paras.bptt:], t2np(Ytrain_pred))

                    if not os.path.exists('{}/predict_seq'.format(paras.save)):
                        os.mkdir('{}/predict_seq'.format(paras.save))
                    train_path = os.path.join(paras.save, 'predict_seq/visualizations-train-{}'.format(best_dev_epoch))
                    if not os.path.exists(train_path):
                        os.mkdir(train_path)
                    if paras.dataset_type == 'bouncing_ball':
                        visualize_bouncing_ball_prediction(
                            Ytrain_raw[paras.bptt:] * Y_std + Y_mean, t2np(Ytrain_pred) * Y_std + Y_mean, strain[paras.bptt:],
                            os.path.join(paras.save, 'predict_seq'),
                            seg_length=paras.visualization_len, dir_name='visualizations-train-%s/%s' % (str(best_dev_epoch), everdata))
                    else:
                        visualize_prediction(
                            Ytrain_raw[paras.bptt:] * Y_std + Y_mean, t2np(Ytrain_pred) * Y_std + Y_mean, strain[paras.bptt:],Xtrain_raw[paras.bptt:,0]* X_std[0] + X_mean[0],
                            os.path.join(paras.save, 'predict_seq'),
                            seg_length=paras.visualization_len, dir_name='visualizations-train-%s/%s' % (str(best_dev_epoch), everdata))

                    Ydev_pred, hdev_pred = model.encoding_plus_predict(
                        Xdev_tn,  dtdev_tn,  Ydev_tn[:, :paras.bptt], sdev_tn[:, :paras.bptt], paras.bptt,
                        sdev_tn[:, paras.bptt:])
                    mse_dev = model.criterion(Ydev_pred, Ydev_tn[:, paras.bptt:]).item()
                    error_dev = prediction_error(Ydev_norm[paras.bptt:], t2np(Ydev_pred))
                    error_dev_sum += error_dev
                    logging(
                        'epoch %04d |%s| rrse %d '%(epoch, everdata,error_dev))
                    dev_path = os.path.join(paras.save, 'predict_seq/visualizations-dev-{}'.format(epoch))
                    if not os.path.exists(dev_path):
                        os.mkdir(dev_path)
                    duration_metrics = compute_duration_metrics(model, Xdev_tn, Ydev_tn, dtdev_tn, sdev_tn)
                    if duration_metrics is not None:
                        logging('epoch %04d |%s| state_duration mae %.4f rmse %.4f (n=%d)' % (
                            epoch, everdata, duration_metrics['mae'], duration_metrics['rmse'], duration_metrics['count']
                        ))
                    if paras.dataset_type == 'bouncing_ball':
                        visualize_bouncing_ball_prediction(
                            Ydev_raw[paras.bptt:] * Y_std + Y_mean, t2np(Ydev_pred) * Y_std + Y_mean, sdev[paras.bptt:],
                            os.path.join(paras.save, 'predict_seq'),
                            seg_length=paras.visualization_len, dir_name='visualizations-dev-%s/%s' %( str(epoch), everdata))
                    else:
                        visualize_prediction(
                            Ydev_raw[paras.bptt:] * Y_std + Y_mean, t2np(Ydev_pred) * Y_std + Y_mean, sdev[paras.bptt:],Xdev_raw[paras.bptt:,0]* X_std[0] + X_mean[0],
                            os.path.join(paras.save, 'predict_seq'),
                            seg_length=paras.visualization_len, dir_name='visualizations-dev-%s/%s' %( str(epoch), everdata))
                logging('epoch %04d| rrse_all %d ' % (epoch, error_dev_sum))
                # update best dev model
                if error_dev_sum < best_dev_error:
                    best_dev_error = error_dev_sum
                    best_dev_epoch = epoch
                    log_value('dev/best_error', best_dev_error, epoch)
                    logging('new best dev error %.3f' % best_dev_error)
                    error_all_mae = []
                    error_all_mape = []
                    error_test_sum = 0

                    for everdata in datasets:

                        Xtest_raw, Ytest_raw, ttest_raw, stest = load_raw_split(everdata, 'test')
                        Xtest_norm, Ytest_norm, dttest, stest = normalize_split(Xtest_raw, Ytest_raw, ttest_raw, stest)

                        Xtest_tn = torch.tensor(Xtest_norm, dtype=torch.float).unsqueeze(0)
                        Ytest_tn = torch.tensor(Ytest_norm, dtype=torch.float).unsqueeze(0)
                        dttest_tn = torch.tensor(dttest, dtype=torch.float).unsqueeze(0)
                        stest_tn = torch.tensor(stest, dtype=torch.int).unsqueeze(0)  # (1, Ntrain, 1)

                        Xtest_tn = Xtest_tn.cuda()
                        Ytest_tn = Ytest_tn.cuda()
                        dttest_tn = dttest_tn.cuda()

                        stest_tn = stest_tn.cuda()

                        Ytest_pred, test_state_pred = model.encoding_plus_predict(
                            Xtest_tn,  dttest_tn,  Ytest_tn[:, :paras.bptt], stest_tn[:, :paras.bptt], paras.bptt,
                            stest_tn[:, paras.bptt:] if paras.aj_known else None)
                        test_aj_state_pred_array = model.select_aj_states(test_state_pred[0]).int().detach().cpu().numpy()
                        predict_path = os.path.join(paras.save, 'predict_seq/visualizations-test-{}'.format(epoch))
                        if not os.path.exists(predict_path):
                            os.mkdir(predict_path)
                        if paras.dataset_type == 'bouncing_ball':
                            visualize_bouncing_ball_prediction(
                                Ytest_raw[paras.bptt:] * Y_std + Y_mean, t2np(Ytest_pred) * Y_std + Y_mean, test_aj_state_pred_array,
                                os.path.join(paras.save, 'predict_seq'),
                                seg_length=paras.visualization_len, dir_name='visualizations-test-%s/%s' % (str(best_dev_epoch) , everdata))
                        else:
                            visualize_prediction(
                                Ytest_raw[paras.bptt:] * Y_std + Y_mean, t2np(Ytest_pred) * Y_std + Y_mean, test_aj_state_pred_array,Xtest_raw[paras.bptt:,0]* X_std[0] + X_mean[0],
                                os.path.join(paras.save, 'predict_seq'),
                                seg_length=paras.visualization_len, dir_name='visualizations-test-%s/%s' % (str(best_dev_epoch) , everdata))

                        duration_metrics_test = compute_duration_metrics(model, Xtest_tn, Ytest_tn, dttest_tn, stest_tn)
                        if duration_metrics_test is not None:
                            logging('test |%s| state_duration mae %.4f rmse %.4f (n=%d)' % (
                                everdata, duration_metrics_test['mae'], duration_metrics_test['rmse'], duration_metrics_test['count']
                            ))
                        if paras.dataset_type != 'bouncing_ball':
                            integral,error = calculation_ms(Ytest_raw[paras.bptt:, 2] * Y_std[2] + Y_mean[2],
                                              t2np(Ytest_pred)[:, 2] * Y_std[2] + Y_mean[2],dttest,paras.powertime)

                            if (int(len(integral[0])) != 0):
                                draw_table(everdata, integral, error, paras.powertime,  os.path.join(paras.save, 'predict_seq'), dir_name='visualizations-test-%s/%s' % (str(best_dev_epoch) , everdata))
                            error_all_mae.append(str(error[0][0])+" ± "+str(error[1][0]))
                            error_all_mape.append(str(error[0][1])+" ± "+str(error[1][1]))
                    torch.save(model, os.path.join(paras.save, 'best_dev_model.pt'))
                    if paras.dataset_type != 'bouncing_ball':
                        error_all=[error_all_mae,error_all_mape]
                        draw_table_all(datasets, error_all , os.path.join(paras.save, 'predict_seq'))
                elif epoch - best_dev_epoch > max_epochs_no_decrease:
                    logging('Development error did not decrease over %d epochs -- quitting.'%max_epochs_no_decrease)
                    break


    log_value('finished/best_dev_error', best_dev_error, 0)
    log_value('finished/corresp_test_error', error_test_sum, 0)

    logging('Finished: best dev error', best_dev_error,
              'at epoch', best_dev_epoch,
              'with corresp. test error', error_test_sum)

except:
    var = traceback.format_exc()
    logging(var)
