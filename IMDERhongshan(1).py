import logging
import numpy as np
import torch
import torch.nn as nn
from torch import optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm
from ..utils import MetricsTop, dict_to_str
import warnings
import math
warnings.filterwarnings('ignore', category=RuntimeWarning)
import pickle
import json
import os
import pandas as pd

logger = logging.getLogger('MMSA')
def _save_banzhaf_to_csv(banzhaf_data,banzhaf_save_path):
        # 转换为DataFrame（单行）
        df = pd.DataFrame([banzhaf_data])
        # 追加写入：文件不存在则创建并写表头，存在则仅追加数据
        df.to_csv(
            banzhaf_save_path,
            mode='a',
            header=not os.path.exists(banzhaf_save_path),
            index=False,
            encoding='utf-8'  # 避免中文/特殊字符乱码
        )

def mask(missing_l, missing_v, missing_a, batch_size, device='cpu'):
    """
    1 表示缺失 0 表示存在 随机最普通的缺失
    """
    probs_vector = torch.tensor([missing_l, missing_v, missing_a], device=device)
    probs = probs_vector.unsqueeze(1).expand(3, batch_size)
    mask = torch.bernoulli(probs)
    return mask

class IMDER():
    def __init__(self, args):
        torch.cuda.empty_cache()
        self.args = args
        self.criterion = nn.L1Loss() if args.train_mode == 'regression' else nn.CrossEntropyLoss()
        self.metrics = MetricsTop(args.train_mode).getMetics(args.dataset_name)

    def do_train(self, model, dataloader, return_epoch_results=False,para_alpha=0.1,alpha=1,beta=1):
        optimizer = optim.Adam(model.parameters(), lr=self.args.learning_rate)
        scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.8, verbose=True, patience=self.args.patience)
        # initilize results
        epochs, best_epoch = 0, 0
        if return_epoch_results:
            epoch_results = {
                'train': [],
                'valid': [],
                'test': []
            }
        banzhaf1 = {'maska.numel()': [],
                    'maskv.numel()': [],
                    'maskl.numel()': [],
                    'crit0':[],
                    'ACC_2':[],
                    'f1macro': [],
                    'crit0': [],
                    'train_loss': []
                    }
        min_or_max = 'min' if self.args.KeyEval in ['Loss'] else 'max'
        best_valid = 1e8 if min_or_max == 'min' else 0
        
        # load pretrained
        # origin_model = torch.load('/data01/student6/Score/IMDer-main_copy1 (1)/pt/imder-mosi.pth'.format(self.args.dataset_name))
        # net_dict = model.state_dict()
        # new_state_dict = {}
        # for k, v in origin_model.items():
        #     k = k.replace('Model.', '')
        #     new_state_dict[k] = v
        # net_dict.update(new_state_dict)
        # model.load_state_dict(net_dict,strict=False)

        avi_ids0 = mask(self.args.missingrate_l,self.args.missingrate_v,self.args.missingrate_a,self.args.batch_size)
        # torch.save(avi_ids0, 'avi_ids0.pth')
        loss_score_l_sum,loss_score_a_sum,loss_score_v_sum,loss_rec_sum = [],[],[],[]
        
        while True:
            epochs += 1
            # train
            y_pred, y_true = [], []
            losses = []
            model.train()
            train_loss = 0.0
            miss_one, miss_two = 0, 0  # num of missing one modal and missing two modal
            left_epochs = self.args.update_epochs
            idx = 0           
            banl,banv,bana, bancrit0 = 0,0,0,0
            total_batches = len(dataloader['train'])
            # with tqdm(dataloader['train']) as td:
            last_correlation = torch.tensor(0.0, device=self.args.device)  # 保存上一次的correlation

            with tqdm(dataloader['train'], total=total_batches, desc=f"Epoch {epochs} | Training", ncols=120  ) as td: 
                t = 0
                for batch_data in td:

                    t = t+1

                    if left_epochs == self.args.update_epochs:
                        optimizer.zero_grad()
                    left_epochs -= 1
                    
                    vision = batch_data['vision'].to(self.args.device)
                    audio = batch_data['audio'].to(self.args.device)
                    text = batch_data['text'].to(self.args.device)
                    # labels = batch_data['labels'].to(self.args.device)  #FOR IMP
                    labels = batch_data['labels']['M'].to(self.args.device)
                    if self.args.train_mode == 'classification':
                        labels = labels.view(-1).long()
                    else:
                        labels = labels.view(-1, 1)
                    # if text.size()[0] == self.args.batch_size:
                    #     avi_ids = avi_ids0
                    # else:
                    avi_ids = mask(self.args.missingrate_l,self.args.missingrate_v,self.args.missingrate_a,text.size()[0])
                    # if t==1:
                    #     outputs,banzhaf,_ = model(text, audio, vision, avi_ids,t==1)
                    # else:
                    outputs,banzhaf,_ = model(text, audio, vision, avi_ids,t=t,epoch=epochs,is_train = True)
                    idx = idx + 1
                    # compute loss
                    task_loss = self.criterion(outputs['M'], labels)
                    loss_score_l = outputs['loss_score_l']
                    loss_score_l_sum.append(loss_score_l)              
                    loss_score_v = outputs['loss_score_v']
                    loss_score_v_sum.append(loss_score_v)  
                    loss_score_a = outputs['loss_score_a']
                    loss_score_a_sum.append(loss_score_a)   
                    loss_rec = outputs['loss_rec']
                    correlation = torch.tensor(0.0, device=task_loss.device)  

                    # current_corr = outputs['correlation']
                    # if torch.is_tensor(current_corr) and current_corr != 0:
                    #     correlation = current_corr
                    #     last_correlation = correlation.detach()  # 更新last_corr，切断旧图关联
                    # else:
                    #     # 复用上次值，强制开启梯度追踪（保证梯度传播）
                    #     correlation = last_correlation.requires_grad_(True)

                    loss_rec_sum.append(loss_rec)
                    combine_loss = 100*( task_loss) + 0.1*( loss_score_l + loss_score_v + loss_score_a ) + 100*loss_rec #or 1*correlation  258组合
                #   mosei lms  combine_loss = 0.001*loss_rec+ 100*( task_loss) + 0.001*( loss_score_l + loss_score_v + loss_score_a ) + 10*correlation
                    # combine_loss = 0.001*loss_rec+ alpha*( task_loss) + beta*( loss_score_l + loss_score_v + loss_score_a ) + 10*correlation

                    # backward
                    combine_loss.backward()
                    if self.args.grad_clip != -1.0:
                        nn.utils.clip_grad_value_([param for param in model.parameters() if param.requires_grad],
                                                  self.args.grad_clip)
                    # store results
                    train_loss += combine_loss.item()
                    y_pred.append(outputs['M'].cpu())
                    y_true.append(labels.cpu())

                    banl +=(banzhaf['maskl.numel()'])
                    banv +=(banzhaf['maskv.numel()'])
                    bana +=(banzhaf['maska.numel()'])
                    # bancrit0 +=(banzhaf['crit0'])
                    
                    if not left_epochs:
                        optimizer.step()
                        left_epochs = self.args.update_epochs

                if not left_epochs:
                    # update
                    optimizer.step()
                

            train_loss = train_loss / len(dataloader['train'])
            
            pred, true = torch.cat(y_pred), torch.cat(y_true)
            train_results = self.metrics(pred, true)
            logger.info(
                f"TRAIN-({self.args.model_name}) [{epochs - best_epoch}/{epochs}/{self.args.cur_seed}] "
                f">> loss: {round(train_loss, 4)} "
                f"{dict_to_str(train_results)}"
            )
            # validation
            val_results,_ = self.do_test(model, dataloader['valid'], mode="VAL",trainepoch=epochs)
            test_results,_ = self.do_test(model, dataloader['test'], mode="TEST",trainepoch=epochs)

            cur_valid = val_results[self.args.KeyEval]
            # scheduler.step(val_results['Loss'])
            # save each epoch model
            model_save_path = 'pt/' + str(epochs) + '.pth'
            torch.save(model.state_dict(), model_save_path)
            
            # if epochs == 10:
            #     best_valid = 1e8 if min_or_max == 'min' else 0
            #     best_epoch = 10
            # save best model
            isBetter = cur_valid <= (best_valid - 1e-6) if min_or_max == 'min' else cur_valid >= (best_valid + 1e-6)
            if isBetter:
                best_valid, best_epoch = cur_valid, epochs
                # save model
                torch.save(model.cpu().state_dict(), self.args.model_save_path)
                model.to(self.args.device)

            #banzhaf
            # banzhaf1['maskl.numel()'].append(banl/bancrit0)
            # banzhaf1['maskv.numel()'].append(banv/bancrit0)
            # banzhaf1['maska.numel()'].append(bana/bancrit0)
            # banzhaf1['crit0'].append(bancrit0)
            # # banzhaf1['ACC_2'].append(test_results['Acc_2'])
            # banzhaf1['f1macro'].append(test_results['f1macro'])
            # banzhaf1['train_loss'].append(train_loss)
            # # epoch results
            # if return_epoch_results:
            #     train_results["Loss"] = train_loss
            #     epoch_results['train'].append(train_results)
            #     epoch_results['valid'].append(val_results)
            #     test_results = self.do_test(model, dataloader['test'], mode="TEST")
            #     epoch_results['test'].append(test_results)
            # early stop
            if epochs - best_epoch >= self.args.early_stop or epochs > self.args.max_epoch:
            # if epochs > 40:
                loss_score_l_sum_np = [x.detach().cpu().numpy() for x in loss_score_l_sum]
                loss_score_v_sum_np = [x.detach().cpu().numpy() for x in loss_score_v_sum]
                loss_score_a_sum_np = [x.detach().cpu().numpy() for x in loss_score_a_sum]
                with open("loss_score_l_sum_np.txt", "w") as file:
                    for array in loss_score_l_sum_np:
                        array_str = str(array)
                        file.write(array_str + "\n")
                with open("loss_score_v_sum_np.txt", "w") as file:
                    for array in loss_score_v_sum_np:
                        array_str = str(array)
                        file.write(array_str + "\n")
                with open("loss_score_a_sum_np.txt", "w") as file:
                    for array in loss_score_a_sum_np:
                        array_str = str(array)
                        file.write(array_str + "\n")        
                # return epoch_results if return_epoch_results else None , banzhaf1
                return train_results,None

    def do_test(self, model, dataloader, mode="VAL", return_sample_results=False,trainepoch=100):
        model.eval()
        y_pred, y_true = [], []
        miss_one, miss_two = 0, 0

        eval_loss = 0.0
        if return_sample_results:
            ids, sample_results = [], []
            all_labels = []
            features = {
                "Feature_t": [],
                "Feature_a": [],
                "Feature_v": [],
                "Feature_f": [],
            }
        
        epoch = -1
        banl=torch.tensor(0).cuda().float()
        banv=torch.tensor(0).cuda().float()
        bana=torch.tensor(0).cuda().float()
        bancrit0=torch.tensor(0).cuda()
        with torch.no_grad():
            with tqdm(dataloader) as td:
                t = torch.tensor([0])
                for batch_data in td:
                    t = t+1 
                    epoch = epoch+1
                    vision = batch_data['vision'].to(self.args.device)
                    audio = batch_data['audio'].to(self.args.device)
                    text = batch_data['text'].to(self.args.device)
                    labels = batch_data['labels']['M'].to(self.args.device)
                    # labels = batch_data['labels'].to(self.args.device)
                    if self.args.train_mode == 'classification':
                        labels = labels.view(-1).long()
                    else:
                        labels = labels.view(-1, 1)
                    # miss_2 = [0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 1.0]
                    # miss_1 = [0.1, 0.2, 0.3, 0.2, 0.1, 0.0, 0.0]
                    # if miss_two / (np.round(len(dataloader) / 10) * 10) < miss_2[int(self.args.mr * 10 - 1)]:  # missing two modal
                    #     outputs = model(text, audio, vision, num_modal=1)
                    #     miss_two += 1
                    # elif miss_one / (np.round(len(dataloader) / 10) * 10) < miss_1[int(self.args.mr * 10 - 1)]:  # missing one modal
                    #     outputs = model(text, audio, vision, num_modal=2)
                    #     miss_one += 1
                    # else:  # no missing
                        # outputs = model(text, audio, vision, num_modal=3)
                    # if text.size()[0] == self.args.batch_size:
                    #     avi_ids = torch.load('avi_ids0.pth')
                    # else:
                    avi_ids = mask(self.args.missingrate_l,self.args.missingrate_v,self.args.missingrate_a,text.size()[0])
                    outputs,banzhaf,_ = model(text, audio, vision, avi_ids,t=t,epoch=trainepoch)

                    if return_sample_results:
                        ids.extend(batch_data['id'])
                        for item in features.keys():
                            features[item].append(outputs[item].cpu().detach().numpy())
                        all_labels.extend(labels.cpu().detach().tolist())
                        preds = outputs["M"].cpu().detach().numpy()
                        sample_results.extend(preds.squeeze())

                    loss = self.criterion(outputs['M'], labels)
                    eval_loss += loss.item()
                    y_pred.append(outputs['M'].cpu())
                    y_true.append(labels.cpu())
                    banl+=banzhaf['maskl.numel()']
                    banv+=banzhaf['maskv.numel()']
                    bana+=banzhaf['maska.numel()']
                    # bancrit0+=banzhaf['crit0']
        
        eval_loss = eval_loss / len(dataloader)
        pred, true = torch.cat(y_pred), torch.cat(y_true)

        eval_results = self.metrics(pred, true)
        eval_results["Loss"] = round(eval_loss, 4)
        logger.info(f"{mode}-({self.args.model_name}) >> {dict_to_str(eval_results)}")

        if return_sample_results:
            eval_results["Ids"] = ids
            eval_results["SResults"] = sample_results
            for k in features.keys():
                features[k] = np.concatenate(features[k], axis=0)
            eval_results['Features'] = features
            eval_results['Labels'] = all_labels
        banzhaf1 = {
            'maska.numel()': bana.cpu().item() if isinstance(bana.cpu(), torch.Tensor) else bana,
            'maskv.numel()': banv.cpu().item() if isinstance(banv.cpu(), torch.Tensor) else banv,
            'maskl.numel()': banl.cpu().item() if isinstance(banl.cpu(), torch.Tensor) else banl,
            'crit0': bancrit0.cpu().item() if isinstance(bancrit0, torch.Tensor) else bancrit0,
            'Acc_2': eval_results['Acc_2'].cpu().item() if isinstance(eval_results['Acc_2'], torch.Tensor) else eval_results['Acc_2'],
            'f1macro': eval_results['F1_score'].cpu().item() if isinstance(eval_results['F1_score'], torch.Tensor) else eval_results['F1_score']
        }
        if mode== "VAL":
            banzhaf_save_path = "/data01/student6/Score/IMDer-main_copy(1)copy0402/result/epoch_banzhaf_mse_results.csv"
            _save_banzhaf_to_csv(banzhaf1, banzhaf_save_path)

        return eval_results,banzhaf1
    
    def do_test1(self, model, dataloader, mode="VAL", return_sample_results=False,missl=0,missv=0,missa=0):
        model.eval()
        y_pred, y_true = [], []

        eval_loss = 0.0
        if return_sample_results:
            ids, sample_results = [], []
            all_labels = []
            features = {
                "Feature_t": [],
                "Feature_a": [],
                "Feature_v": [],
                "Feature_f": [],
            }
        
        epoch = -1
        banl=0
        banv=0
        bana=0
        bancrit0=0
        with torch.no_grad():
            recovereda,recoveredl,recoveredv, truea,truel,truev = [],[],[],[],[],[]
            with tqdm(dataloader) as td:
                for batch_data in td:
                    epoch = epoch+1
                    vision = batch_data['vision'].to(self.args.device)
                    audio = batch_data['audio'].to(self.args.device)
                    text = batch_data['text'].to(self.args.device)
                    labels = batch_data['labels']['M'].to(self.args.device)
                    # labels = batch_data['labels'].to(self.args.device)
                    if self.args.train_mode == 'classification':
                        labels = labels.view(-1).long()
                    else:
                        labels = labels.view(-1, 1)
                    # miss_2 = [0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 1.0]
                    # miss_1 = [0.1, 0.2, 0.3, 0.2, 0.1, 0.0, 0.0]
                    # if miss_two / (np.round(len(dataloader) / 10) * 10) < miss_2[int(self.args.mr * 10 - 1)]:  # missing two modal
                    #     outputs = model(text, audio, vision, num_modal=1)
                    #     miss_two += 1
                    # elif miss_one / (np.round(len(dataloader) / 10) * 10) < miss_1[int(self.args.mr * 10 - 1)]:  # missing one modal
                    #     outputs = model(text, audio, vision, num_modal=2)
                    #     miss_one += 1
                    # else:  # no missing
                        # outputs = model(text, audio, vision, num_modal=3)
                    # if text.size()[0] == self.args.batch_size:
                    #     avi_ids = torch.load('avi_ids0.pth')
                    # else:
                    avi_ids = mask(self.args.missingrate_l,self.args.missingrate_v,self.args.missingrate_a,text.size()[0])
                    outputs,banzhaf,retr = model(text, audio, vision, avi_ids,t==0)

                    if return_sample_results:
                        ids.extend(batch_data['id'])
                        for item in features.keys():
                            features[item].append(outputs[item].cpu().detach().numpy())
                        all_labels.extend(labels.cpu().detach().tolist())
                        preds = outputs["M"].cpu().detach().numpy()
                        sample_results.extend(preds.squeeze())

                    loss = self.criterion(outputs['M'], labels)
                    eval_loss += loss.item()
                    y_pred.append(outputs['M'].cpu())
                    y_true.append(labels.cpu())
                    banl +=(banzhaf['maskl.numel()'])
                    banv+=(banzhaf['maskv.numel()'])
                    bana+=(banzhaf['maska.numel()'])
                    bancrit0+=(banzhaf['crit0'])

                    reafurel = retr['recovered_l'].view(retr['recovered_l'].size(0), -1)
                    true = retr['truel'].view(retr['truel'].size(0), -1)
                    recoveredl.append(reafurel)
                    truel.append(true)

                    reafurev = retr['recovered_v'].view(retr['recovered_v'].size(0), -1)
                    true = retr['truev'].view(retr['truev'].size(0), -1)
                    recoveredv.append(reafurev)
                    truev.append(true)

                    reafurea = retr['recovered_a'].view(retr['recovered_a'].size(0), -1)
                    true = retr['truea'].view(retr['truea'].size(0), -1)
                    recovereda.append(reafurea)
                    truea.append(true)



        eval_loss = eval_loss / len(dataloader)
        pred, true = torch.cat(y_pred), torch.cat(y_true)

        eval_results = self.metrics(pred, true)
        eval_results["Loss"] = round(eval_loss, 4)
        logger.info(f"{mode}-({self.args.model_name}) >> {dict_to_str(eval_results)}")

        if return_sample_results:
            eval_results["Ids"] = ids
            eval_results["SResults"] = sample_results
            for k in features.keys():
                features[k] = np.concatenate(features[k], axis=0)
            eval_results['Features'] = features
            eval_results['Labels'] = all_labels
        banzhaf1 = {'maskl.numel()': banl,
                    'maskv.numel()': banv,
                    'maska.numel()': bana,
                    'crit0':bancrit0,
                    # 'ACC_2': eval_results['Acc_2'],
                    'f1macro': eval_results['f1macro']
                    }
        retr1 = {
            'recoveredl':recoveredl,
            'recoveredv':recoveredv,
            'recovereda':recovereda,
            'truel':truel,
            'truev':truev,
            'truea':truea,
            'label': true
        }
        pklname = f"./result/retr{''.join(map(str, [int(missl * 10), int(missv * 10), int(missa * 10)]))}.pkl"
        os.makedirs(os.path.dirname(pklname), exist_ok=True)
        with open(pklname, 'wb') as file:
            pickle.dump(retr1, file)
        # with open('retr1.pkl', 'rb') as file:
        #     retr1_loaded = pickle.load(file)
        return eval_results,banzhaf1
    
    def do_test4visualize(self, model, mode="VAL", return_sample_results=False,missl=0,missv=0,missa=0):
        label_path  = '/data01/student6/Score/MoMKE-main/dataset/IEMOCAP/IEMOCAP/IEMOCAP_features_raw_4way.pkl'
        videoIDs, videoLabels, videoSpeakers, videoSentences, trainVids,testVids = pickle.load(open(label_path, "rb"), encoding='latin1')
        index = videoIDs['Ses05M_script01_1b'] #list
        # vision1,text1,audio1,label1 = [],[],[],[]
        # selected_names1 = []
        # with tqdm(dataloader['valid']) as td:
        #     for batch_data in td:
        #         vision = batch_data['vision'].to(self.args.device)
        #         audio = batch_data['audio'].to(self.args.device)
        #         text = batch_data['text'].to(self.args.device)
        #         # labels = batch_data['labels']['M'].to(self.args.device)
        #         labels = batch_data['labels'].to(self.args.device)
        #         matched_indices = [i for i, name in enumerate(batch_data['int2name']) if name in index]
        #         selected_names = [batch_data['int2name'][i] for i in matched_indices]
        #         if len(matched_indices) !=0:
        #             selected_names1.append(selected_names)
        #             vision1.append(vision[matched_indices])
        #             text1.append(text[matched_indices])
        #             audio1.append(audio[matched_indices])
        #             label1.append(labels[matched_indices])
        # with tqdm(dataloader['test']) as td:
        #     for batch_data in td:
        #         vision = batch_data['vision'].to(self.args.device)
        #         audio = batch_data['audio'].to(self.args.device)
        #         text = batch_data['text'].to(self.args.device)
        #         # labels = batch_data['labels']['M'].to(self.args.device)
        #         labels = batch_data['labels'].to(self.args.device)
        #         matched_indices = [i for i, name in enumerate(batch_data['int2name']) if name in index]
        #         selected_names = [batch_data['int2name'][i] for i in matched_indices]
        #         if len(matched_indices) !=0:
        #             selected_names1.append(selected_names)
        #             vision1.append(vision[matched_indices])
        #             text1.append(text[matched_indices])
        #             audio1.append(audio[matched_indices])
        #             label1.append(labels[matched_indices])
        
        # torch.save(vision1, '/data01/student6/Score/IMDer-main_copy1 (1)/saved_features/vision.pth')
        # torch.save(audio1, '/data01/student6/Score/IMDer-main_copy1 (1)/saved_features/audio.pth')
        # torch.save(text1, '/data01/student6/Score/IMDer-main_copy1 (1)/saved_features/text.pth')
        # torch.save(label1, '/data01/student6/Score/IMDer-main_copy1 (1)/saved_features/label.pth')
        # torch.save(selected_names1, '/data01/student6/Score/IMDer-main_copy1 (1)/saved_features/selected_names.pth')
        
        text1 = torch.load('/data01/student6/Score/IMDer-main_copy1 (1)/saved_features/text.pth')
        text = torch.cat(text1, dim=0).to(self.args.device)
        audio1 = torch.load('/data01/student6/Score/IMDer-main_copy1 (1)/saved_features/audio.pth')
        audio = torch.cat(audio1, dim=0).to(self.args.device)
        vision1 = torch.load('/data01/student6/Score/IMDer-main_copy1 (1)/saved_features/vision.pth')
        vision = torch.cat(vision1, dim=0).to(self.args.device)
        labels1 = torch.load('/data01/student6/Score/IMDer-main_copy1 (1)/saved_features/label.pth')
        labels = torch.cat(labels1, dim=0).to(self.args.device)
        selected_names = torch.load('/data01/student6/Score/IMDer-main_copy1 (1)/saved_features/selected_names.pth')
        int2name = [tensor for sublist in selected_names for tensor in sublist]
        dataloader= {
            'text':text,
            'audio':audio,
            'vision':vision,
            'labels':labels,
            'int2name':int2name
        }
        model.eval()
        y_pred, y_true = [], []
        miss_one, miss_two = 0, 0

        eval_loss = 0.0
        if return_sample_results:
            ids, sample_results = [], []
            all_labels = []
            features = {
                "Feature_t": [],
                "Feature_a": [],
                "Feature_v": [],
                "Feature_f": [],
            }
        
        epoch = -1
        with torch.no_grad():
            batch_data = dataloader
            epoch = epoch+1
            vision = batch_data['vision'].to(self.args.device)
            audio = batch_data['audio'].to(self.args.device)
            text = batch_data['text'].to(self.args.device)
            labels = batch_data['labels']['M'].to(self.args.device)
            # labels = batch_data['labels'].to(self.args.device)
            if self.args.train_mode == 'classification':
                labels = labels.view(-1).long()
            else:
                labels = labels.view(-1, 1)

            # if text.size()[0] == self.args.batch_size:
            #     avi_ids = torch.load('avi_ids0.pth')
            # else:
            avi_ids = mask(self.args.missingrate_l,self.args.missingrate_v,
            self.args.missingrate_a,text.size()[0])
            outputs,banzhaf,_ = model(text, audio, vision, avi_ids,self.args.missingmost)

            if return_sample_results:
                ids.extend(batch_data['id'])
                for item in features.keys():
                    features[item].append(outputs[item].cpu().detach().numpy())
                all_labels.extend(labels.cpu().detach().tolist())
                preds = outputs["M"].cpu().detach().numpy()
                sample_results.extend(preds.squeeze())

            loss = self.criterion(outputs['M'], labels)
            eval_loss += loss.item()
            y_pred.append(outputs['M'].cpu())
            y_true.append(labels.cpu())
        eval_loss = eval_loss / len(dataloader)
        pred, true = torch.cat(y_pred), torch.cat(y_true)

        eval_results = self.metrics(pred, true)
        eval_results["Loss"] = round(eval_loss, 4)
        logger.info(f"{mode}-({self.args.model_name}) >> {dict_to_str(eval_results)}")

        if return_sample_results:
            eval_results["Ids"] = ids
            eval_results["SResults"] = sample_results
            for k in features.keys():
                features[k] = np.concatenate(features[k], axis=0)
            eval_results['Features'] = features
            eval_results['Labels'] = all_labels

        torch.save(pred, '/data01/student6/Score/IMDer-main_copy1 (1)/saved_features/pred4ori.pth')
        ind = [int2name.index(item) for item in index]
        pre = torch.index_select(pred, dim=0, index=torch.tensor(ind, dtype=torch.long))
        print(1)
        return eval_results