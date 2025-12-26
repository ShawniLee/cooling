import numpy as np
import torch
from util import TimeRecorder
import random
from random import shuffle
import os


"""
EpochTrainer for training recurrent models on single sequence of inputs and outputs,
by chunking into bbtt-long segments.
"""

class EpochTrainer(object):
    def __init__(self, model, optimizer, epochs, X, Y, states, dt, batch_size=1, gpu=False, bptt=50,all_sqe_nums=False,
                 save_dir='./', short_encoding=False, logging=None, debug=False,mymodel=None):

        tr = TimeRecorder()
        self.model = model
        self.optimizer = optimizer
        self.epochs = epochs
        self.X, self.Y, self.states, self.dt = X, Y, states, dt
        self.batch_size = batch_size
        self.gpu = gpu
        self.k_in = X.shape[1]
        self.k_out = Y.shape[1]
        self.Xtrain, self.Ytrain = None, None
        self.all_sqe_nums = all_sqe_nums
        self.bptt = bptt  # for now: constant segment length, hence constant train indices
        self.w = min(bptt, X.shape[0]//2)
        self.class_criterion = torch.nn.CrossEntropyLoss()
        self.all_states = None
        self.rnn_states = None
        self.debug = debug
        self.logging = logging
        self.short_encoding = short_encoding
        self.save_dir = save_dir
        self.mymodel = mymodel
        self.logging('Trainer initialization')

        with tr('set_train_tensor'):
            self.set_train_tensors()

        self.logging('Initialized epoch trainer: original shape for X', self.X.shape, 'and for Y', self.Y.shape)
        self.logging('and segmented size (segments, bptt, in) for X', self.Xtrain.size(),
              'and (segments, bptt, out) for Y', self.Ytrain.size())
        self.logging('for batch size', self.batch_size)
        self.logging('Time cost {}'.format(tr))

    def set_train_tensors(self):

        tr = TimeRecorder()
        raw_spans = {k: v[:] for k, v in self.all_sqe_nums.items()}
        min_seq_len = min([tail - head for head, tail in raw_spans.values()])
        self.w = min(self.w, max(1, min_seq_len // 2))

        with tr('batch data generation'):
            X_segments = []
            Y_segments = []
            dt_segments = []
            states_segments = []
            new_spans = {}
            for key, (head, tail) in raw_spans.items():
                N = tail - head
                num_segments = max(1, N - self.w + 1)
                dataset_start = len(X_segments)
                for i in range(num_segments):
                    start = head + i
                    end = start + self.w
                    X_segments.append(self.X[start:end, :])
                    Y_segments.append(self.Y[start:end, :])
                    dt_segments.append(self.dt[start:end, :])
                    states_segments.append(self.states[start:end, :])
                new_spans[key] = [dataset_start, dataset_start + (num_segments - self.w)]

            self.all_sqe_nums = new_spans
            Xtrain = torch.tensor(np.stack(X_segments), dtype=torch.float)
            Ytrain = torch.tensor(np.stack(Y_segments), dtype=torch.float)
            dttrain = torch.tensor(np.stack(dt_segments), dtype=torch.float)
            states_train = torch.tensor(np.stack(states_segments), dtype=torch.long)

        self.train_list = self.random_list();
        with tr('batch data to cuda'):
            self.Xtrain = Xtrain.cuda() if self.gpu else Xtrain
            self.Ytrain = Ytrain.cuda() if self.gpu else Ytrain
            self.dttrain = dttrain.cuda() if self.gpu else dttrain
            self.states_train = states_train.cuda() if self.gpu else states_train
            self.train_inds = list(range(self.Xtrain.size(0)-self.w))  # all instances, minus w to prepare historical seq

        with tr('long seq data generation'):
            Xtrain1 = torch.tensor(self.X, dtype=torch.float).unsqueeze(0)  # (1, seq_len, n_in)  all lengths
            Ytrain1 = torch.tensor(self.Y, dtype=torch.float).unsqueeze(0)  # (1, seq_len, n_out)  all lengths
            dttrain1 = torch.tensor(self.dt, dtype=torch.float).unsqueeze(0)
            states_train1 = torch.tensor(self.states, dtype=torch.long).unsqueeze(0)
            self.Xtrain1 = Xtrain1.cuda() if self.gpu else Xtrain1
            self.Ytrain1 = Ytrain1.cuda() if self.gpu else Ytrain1
            self.dttrain1 = dttrain1.cuda() if self.gpu else dttrain1
            self.states_train1 = states_train1.cuda() if self.gpu else states_train1

        self.logging('preparing data: {}'.format(tr))
    def random_list(self):
        train_list=[]
        for key in self.all_sqe_nums:
            a = [i for i in range(self.all_sqe_nums[key][0],(self.all_sqe_nums[key][1]))]
            if len(a)==0:
                continue
            print(a[-1])
            train_list += a
        return train_list
    def __call__(self, epoch) -> object:
        cum_bs = 0
        epoch_loss = 0.
        np.random.shuffle(self.train_list)
        train_inds = self.train_list
        tr = TimeRecorder()
        self.model.train()
        self.model.zero_grad()
        aj_states_classifications_pred_all = []
        aj_states_classifications_label_all = []

        if len(train_inds) == 0:
            self.logging('No training windows available; consider reducing bptt.')
            return 0.0

        for i in range(int(np.ceil(len(train_inds) / self.batch_size))):
            # get indices for next batch
            iter_inds = train_inds[i * self.batch_size: (i + 1) * self.batch_size]
            iter_inds_next = [x+self.w for x in iter_inds]
            bs = len(iter_inds)
            cum_bs += bs
            pre_X = self.Xtrain[iter_inds, :, :]  # (batch, bptt, k_in)
            pre_dt = self.dttrain[iter_inds, :, :]  # (batch, bptt, 1)
            pre_Y_target = self.Ytrain[iter_inds, :, :]
            pre_s = self.states_train[iter_inds, :, :]
            X = self.Xtrain[iter_inds_next, :, :]  # (batch, bptt, k_in)
            dt = self.dttrain[iter_inds_next, :, :]  # (batch, bptt, 1)
            Y_target = self.Ytrain[iter_inds_next, :, :]
            s = self.states_train[iter_inds_next]
            # training

            self.model.train()
            self.model.zero_grad()

            pre_outputs, pre_states = self.model.forward_posterior(pre_X,torch.cat([pre_X, pre_Y_target], dim=-1),aj_states=pre_s, dt=pre_dt)
            state0 = pre_states[:, -1]

            with tr('forward'):
                Y_pred, states_pred = self.model.forward_prediction(X, state0=state0, aj_states=s, dt=dt)
            ht = state0[:,3:-2]
            loss_h = torch.norm(ht,p = 2,dim =1).sum()/4000
            loss_pred = self.model.criterion(
                torch.cat([pre_outputs, Y_pred], dim=1),
                torch.cat([pre_Y_target, Y_target], dim=1)
            )

            if self.mymodel != 'one':
                # The model determines the aj states at time t by itself based on h(t-1), state(t-1), x(t).
                states_last_step = torch.cat([state0.unsqueeze(dim=1), states_pred[:,:-1, :]], dim=1)
                yt_ht_for_state_transform = states_last_step[..., :-2]
                cum_t_for_state_transform = states_last_step[..., -2:-1] + dt
                s_for_state_transform = states_last_step[..., -1:]

                s_cum_t_for_state_transform = torch.sigmoid(cum_t_for_state_transform)
                all_aj_states_tag, all_aj_states_prob, extra_info = self.model.states_classification(
                    torch.cat([
                        yt_ht_for_state_transform,
                        cum_t_for_state_transform,
                        s_for_state_transform
                    ], dim=-1),
                    inputs=X,t=s_cum_t_for_state_transform
                )

                states_label = s
                if 'predicted_stop_cum_time' in extra_info.keys():
                    stop_time_label = torch.zeros_like(extra_info['real_cum_time']) * float('nan')
                    stop_time_label_tmp = torch.zeros_like(stop_time_label[:,0]) * float('nan') # make a nan Tensor with shape (bs, 1)
                    for l in reversed(range(stop_time_label.size()[1])):
                        updated_place = (states_label[:, l] != s_for_state_transform[:, l]).squeeze(dim=1)
                        if torch.any(updated_place):
                            stop_time_label_tmp[updated_place] = extra_info['real_cum_time'][updated_place, l]
                            stop_time_label[:, l] = stop_time_label_tmp.detach().clone()

                    not_null_indices = ~torch.logical_or(
                        torch.isnan(stop_time_label),
                        torch.isnan(extra_info['predicted_stop_cum_time']),
                    )
                    loss_classification = torch.nn.functional.mse_loss(
                        stop_time_label[not_null_indices],
                        extra_info['predicted_stop_cum_time'][not_null_indices]
                    )
                else:
                    loss_classification = self.class_criterion(
                        all_aj_states_prob.reshape(-1, all_aj_states_prob.shape[-1]).contiguous(),
                        states_label.reshape(-1).contiguous(),
                    )

                aj_states_classifications_pred_all.append(all_aj_states_tag.reshape(-1).detach().cpu())
                aj_states_classifications_label_all.append(states_label.reshape(-1).detach().cpu())
            if self.mymodel != 'one':
                loss = loss_classification + loss_pred+loss_h
            else:
                loss = loss_pred+loss_h

            with tr('backward'):
                loss.backward()

            # debug: observe gradients
            self.optimizer.step()

            epoch_loss += loss.item() * bs
            if self.mymodel == 'one':
                self.logging('Epoch {}, iters {}-{}, train_size {} ,loss {:.4f}, loss_pred {:.4f},time {}'.format(
                    epoch, i+1, int(np.ceil((len(train_inds)-1) / self.batch_size)), bs , float(loss.item()),
                    float(loss_pred.item()), tr
                ))
            else:
                self.logging('Epoch {}, iters {}-{}, train_size {} ,loss {:.4f} loss_h {:.4f},loss_pred {:.4f}, loss_class {:.4f},time {}'.format(
                    epoch, i+1, int(np.ceil((len(train_inds)-1) / self.batch_size)), bs , float(loss.item()),
                    float(loss_h),float(loss_pred.item()), float(loss_classification.item()), tr
                ))
            if self.debug and i>=1:
                break
        epoch_loss /= cum_bs
        return epoch_loss




