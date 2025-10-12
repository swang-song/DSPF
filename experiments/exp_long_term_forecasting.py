from data_provider.data_factory import data_provider
from experiments.exp_basic import Exp_Basic
from utils.tools import EarlyStopping, adjust_learning_rate, visual
from utils.metrics import metric
import torch
import torch.nn as nn
from torch import optim
import os
import time
import warnings
import numpy as np
import matplotlib.pyplot as plt

warnings.filterwarnings('ignore')


class Exp_Long_Term_Forecast(Exp_Basic):
    def __init__(self, args):
        super(Exp_Long_Term_Forecast, self).__init__(args)

    def _build_model(self):
        model = self.model_dict[self.args.model].Model(self.args).float()

        if self.args.use_multi_gpu and self.args.use_gpu:
            model = nn.DataParallel(model, device_ids=self.args.device_ids)
        return model

    def _get_data(self, flag):
        data_set, data_loader = data_provider(self.args, flag)
        if flag == 'train' and self.args.use_SINorm:
            self.model.SIN.SVD_Init(data_set.SINorm_Stats)
        return data_set, data_loader

    def _select_optimizer(self):
        model_optim = optim.Adam(self.model.parameters(), lr=self.args.learning_rate)
        return model_optim

    def _select_criterion(self):
        criterion = nn.MSELoss()
        return criterion

    def vali(self, vali_data, vali_loader, criterion):
        total_loss = []
        self.model.eval()
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(vali_loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                if ('PEMS' in self.args.data or 'Solar' in self.args.data) and (not self.args.use_decouple):
                    batch_x_mark = None
                    batch_y_mark = None
                else:
                    batch_x_mark = batch_x_mark.float().to(self.device)
                    batch_y_mark = batch_y_mark.float().to(self.device)

                # decoder input
                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)
                # encoder - decoder
                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        if self.args.output_attention:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                        else:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                else:
                    if self.args.output_attention:
                        outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                    else:
                        outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                f_dim = -1 if self.args.features == 'MS' else 0
                outputs = outputs[:, -self.args.pred_len:, f_dim:]
                batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)

                pred = outputs.detach().cpu()
                true = batch_y.detach().cpu()

                loss = criterion(pred, true)

                total_loss.append(loss)
        total_loss = np.average(total_loss)
        self.model.train()
        return total_loss

    def train(self, setting):
        train_data, train_loader = self._get_data(flag='train')
        vali_data, vali_loader = self._get_data(flag='val')
        test_data, test_loader = self._get_data(flag='test')
        print(self.model)

        path = os.path.join(f"{self.args.resultsPath}/checkpoints/", setting)
        if not os.path.exists(path):
            os.makedirs(path)

        time_now = time.time()

        train_steps = len(train_loader)
        early_stopping = EarlyStopping(patience=self.args.patience, verbose=True)

        model_optim = self._select_optimizer()
        criterion = self._select_criterion()

        if self.args.use_amp:
            scaler = torch.cuda.amp.GradScaler()

        for epoch in range(self.args.train_epochs):
            iter_count = 0
            train_loss = []

            self.model.train()
            epoch_time = time.time()
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(train_loader):
                iter_count += 1
                model_optim.zero_grad()
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                if ('PEMS' in self.args.data or 'Solar' in self.args.data) and (not self.args.use_decouple):
                    batch_x_mark = None
                    batch_y_mark = None
                else:
                    batch_x_mark = batch_x_mark.float().to(self.device)
                    batch_y_mark = batch_y_mark.float().to(self.device)

                # decoder input
                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)

                # encoder - decoder
                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        if self.args.output_attention:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                        else:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)

                        f_dim = -1 if self.args.features == 'MS' else 0
                        outputs = outputs[:, -self.args.pred_len:, f_dim:]
                        batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)
                        loss = criterion(outputs, batch_y)
                        train_loss.append(loss.item())
                else:
                    if self.args.output_attention:
                        outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                    else:
                        outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)

                    f_dim = -1 if self.args.features == 'MS' else 0
                    outputs = outputs[:, -self.args.pred_len:, f_dim:]
                    batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)
                    loss = criterion(outputs, batch_y)
                    train_loss.append(loss.item())

                if (i + 1) % 100 == 0:
                    print("\titers: {0}, epoch: {1} | loss: {2:.7f}".format(i + 1, epoch + 1, loss.item()))
                    speed = (time.time() - time_now) / iter_count
                    left_time = speed * ((self.args.train_epochs - epoch) * train_steps - i)
                    print('\tspeed: {:.4f}s/iter; left time: {:.4f}s'.format(speed, left_time))
                    iter_count = 0
                    time_now = time.time()

                if self.args.use_amp:
                    scaler.scale(loss).backward()
                    scaler.step(model_optim)
                    scaler.update()
                else:
                    loss.backward()
                    model_optim.step()

            print("Epoch: {} cost time: {}".format(epoch + 1, time.time() - epoch_time))
            train_loss = np.average(train_loss)
            vali_loss = self.vali(vali_data, vali_loader, criterion)
            test_loss = self.vali(test_data, test_loader, criterion)

            print("Epoch: {0}, Steps: {1} | Train Loss: {2:.7f} Vali Loss: {3:.7f} Test Loss: {4:.7f}".format(
                epoch + 1, train_steps, train_loss, vali_loss, test_loss))
            early_stopping(vali_loss, self.model, path)
            if early_stopping.early_stop:
                print("Early stopping")
                break

            adjust_learning_rate(model_optim, epoch + 1, self.args)

            # get_cka(self.args, setting, self.model, train_loader, self.device, epoch)

        best_model_path = path + '/' + 'checkpoint.pth'
        self.model.load_state_dict(torch.load(best_model_path))

        return self.model

    def test(self, setting, test=0):
        test_data, test_loader = self._get_data(flag='test')
        del test_data
        if test:
            print('loading model')
            self.model.load_state_dict(torch.load(os.path.join(f"{self.args.resultsPath}/checkpoints/" + setting, 'checkpoint.pth')))

        # 初始化累积变量
        total_mse = 0.0
        total_mae = 0.0
        total_samples = 0
        
        preds = []
        trues = []
        inputs= []
        folder_path = f"{self.args.resultsPath}/test_results/" + setting + '/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)

        self.model.eval()
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(test_loader):

                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)

                if ('PEMS' in self.args.data or 'Solar' in self.args.data) and (not self.args.use_decouple):
                    batch_x_mark = None
                    batch_y_mark = None
                else:
                    batch_x_mark = batch_x_mark.float().to(self.device)
                    batch_y_mark = batch_y_mark.float().to(self.device)

                # decoder input
                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)

                if hasattr(self.args, 'test_zero_input') and self.args.test_zero_input:
                    batch_x0 = batch_x
                    batch_x = torch.zeros_like(batch_x)

                # encoder - decoder
                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        if self.args.output_attention:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                        else:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                else:
                    if self.args.output_attention:
                        outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]

                    else:
                        outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)

                f_dim = -1 if self.args.features == 'MS' else 0
                outputs = outputs[:, -self.args.pred_len:, f_dim:]
                batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)
                outputs = outputs.detach().cpu().numpy()
                batch_y = batch_y.detach().cpu().numpy()
                # if test_data.scale and self.args.inverse:
                #     shape = outputs.shape
                #     outputs = test_data.inverse_transform(outputs.squeeze(0)).reshape(shape)
                #     batch_y = test_data.inverse_transform(batch_y.squeeze(0)).reshape(shape)

                pred = outputs
                true = batch_y

                # 计算当前batch的MSE和MAE
                batch_mse = np.mean((pred - true) ** 2)
                batch_mae = np.mean(np.abs(pred - true))
                
                # 累积MSE、MAE和样本数
                total_mse += batch_mse * pred.shape[0]
                total_mae += batch_mae * pred.shape[0]
                total_samples += pred.shape[0]


                if 'solar' in self.args.model_id:
                    # 计算当前batch的input标准差，按dim=1 (B,L,C) -> (B,C)
                    batch_input = batch_x.detach().cpu().numpy()  # (B, L, C)
                    if hasattr(self.args, 'test_zero_input') and self.args.test_zero_input:
                        batch_std = np.std(batch_x0.detach().cpu().numpy(), axis=1)  # (B, C)
                    else:
                        batch_std = np.std(batch_input, axis=1)  # (B, C)
    
                    # 检查所有变量的标准差是否有0
                    zero_std_mask = (batch_std <= 1e-5)  # (B, C)
                    has_zero_std = np.any(zero_std_mask)
                    
                    # 如果找到0标准差，开始保存并记录变量
                    if has_zero_std and not hasattr(self, 'solar_saving_started'):
                        self.solar_saving_started = True
                        self.solar_saved_count = 0
                        self.solar_start_batch = i
                        
                        # 找到第一个有0标准差的变量
                        zero_positions = np.where(zero_std_mask)
                        self.solar_zero_variable = zero_positions[1][0]  # 第一个变量索引
                        print(f"Solar: Found zero mean in variable {self.solar_zero_variable} at batch {i}, starting to save...")
                    
                    # 如果已经开始保存且未超过300个点
                    if hasattr(self, 'solar_saving_started') and self.solar_saving_started:
                        if self.solar_saved_count < 300:
                            preds.append(pred)
                            trues.append(true)
                            inputs.append(batch_input)
                            self.solar_saved_count += batch_input.shape[0]
                            if self.solar_saved_count >= 300:
                                self.solar_saving_started = False
                else:
                    preds.append(pred)
                    trues.append(true)
                    inputs.append(batch_x.detach().cpu().numpy())

        # 清理test_loader
        del test_loader

        preds = np.concatenate(preds, axis=0)
        trues = np.concatenate(trues, axis=0)
        inputs = np.concatenate(inputs, axis=0)
        print('test shape:', preds.shape, trues.shape, inputs.shape)
        preds = preds.reshape(-1, preds.shape[-2], preds.shape[-1])
        trues = trues.reshape(-1, trues.shape[-2], trues.shape[-1])
        inputs = inputs.reshape(-1, inputs.shape[-2], inputs.shape[-1])
        print('test shape:', preds.shape, trues.shape, inputs.shape)

        # result save
        folder_path = f"{self.args.resultsPath}/results/" + setting + '/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)


        # 计算最终平均MSE和MAE
        mse = total_mse / total_samples
        mae = total_mae / total_samples
        # mae, mse, rmse, mape, mspe = metric(preds, trues)
        print('mse:{}, mae:{}'.format(mse, mae))
        f = open("result_long_term_forecast.txt", 'a')
        f.write(setting + "  \n")
        f.write('mse:{}, mae:{}'.format(mse, mae))
        f.write('\n')
        f.write('\n')
        f.close()

        np.save(folder_path + 'pred.npy', preds)
        np.save(folder_path + 'true.npy', trues)
        np.save(folder_path + 'inputs.npy', inputs)
        # np.save(folder_path + 'metrics.npy', np.array([mae, mse, 0, 0, 0]))

        # 根据数据集类型决定metrics后面的值
        if 'solar' in self.args.model_id:
            # Solar数据集：存储开始batch位置、记录总数、零均值变量索引
            start_pos = getattr(self, 'solar_start_batch', 0)
            saved_count = getattr(self, 'solar_saved_count', 0)
            zero_variable = getattr(self, 'solar_zero_variable', -1)
            np.save(folder_path + 'metrics.npy', np.array([mae, mse, start_pos, saved_count, zero_variable]))
        else:
            # 其他数据集：保持原来的0
            np.save(folder_path + 'metrics.npy', np.array([mae, mse, 0, 0, 0]))


        return
    
    def PlotFigures(self, setting):
        folder_path = f"{self.args.resultsPath}/results/" + setting + '/'
        preds = np.load(folder_path + 'pred.npy')
        trues = np.load(folder_path + 'true.npy')
        inputs = np.load(folder_path + 'inputs.npy')
        metrics = np.load(folder_path + 'metrics.npy')

        start_pos = metrics[2]
        saved_count = metrics[3]
        
        folder_path = f"{self.args.resultsPath}/test_results/" + setting + '/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)
        
        # print("Start plotting figures...")
        # if 'solar' in self.args.model_id:
        #     plotInterval = 2
        # else:
        #     plotInterval = 20
        # for i in range(preds.shape[0]):
        #     if i % plotInterval == 0:
        #         gt = np.concatenate((inputs[i, :, -1], trues[i, :, -1]), axis=0)
        #         pd = np.concatenate((inputs[i, :, -1], preds[i, :, -1]), axis=0)
        #         visual(gt, pd, os.path.join(folder_path, str(i) + '.pdf'))
        # print("Finished plotting figures...")

        # self.plot_paper_results(inputs, trues, preds, setting)
            

    def plot_theory_validation(self, setting):
        """
        验证理论预测与实际预测均值分布的一致性
        
        Args:
            inputs (np.array): Input data, shape (B, L, C).
            trues (np.array): Ground truth data, shape (B, H, C).
            preds (np.array): Prediction data, shape (B, H, C).
            setting (str): A string for naming the output folder and files.
        """
        print("Plotting theory validation for predicted mean distribution...")

        if self.args.strategy == "Decouple":
            return

        folder_path = f"{self.args.resultsPath}/results/" + setting + '/'
        preds = np.load(folder_path + 'pred.npy')
        trues = np.load(folder_path + 'true.npy')
        inputs = np.load(folder_path + 'inputs.npy')
        metrics = np.load(folder_path + 'metrics.npy')
        
        # Ensure the data is 3D
        if inputs.ndim == 2:
            inputs = np.expand_dims(inputs, axis=-1)
        if trues.ndim == 2:
            trues = np.expand_dims(trues, axis=-1)
        if preds.ndim == 2:
            preds = np.expand_dims(preds, axis=-1)

        num_variables = inputs.shape[2]
        print(f"Found {num_variables} variable(s).")

        # 获取理论系数
        K_mu_theorys, K_sigma_theorys = self._get_theoretical_coeffs()
        print(f"K_mu_theorys.shape: {K_mu_theorys.shape}")

        for c in range(num_variables):
            print(f"--- Processing Variable {c} ---")

            # 获取当前变量的理论系数
            if K_mu_theorys.size > 1:
                K_mu_theory = K_mu_theorys[c]
            else:
                K_mu_theory = K_mu_theorys[0]
            
            # 提取当前变量的数据
            inputs_c = inputs[:, :, c]
            preds_c = preds[:, :, c]

            # 计算统计量
            input_mean = np.mean(inputs_c, axis=1)  # (B,)
            input_std = np.std(inputs_c, axis=1, ddof=0)  # (B,)
            pred_mean = np.mean(preds_c, axis=1)  # (B,)

            # 计算理论预测的均值
            theoretical_pred_mean = K_mu_theory
            
            # 创建保存目录
            folder_path = f"{self.args.resultsPath}/theory_validation/{setting}/"
            if not os.path.exists(folder_path):
                os.makedirs(folder_path)

            # 画图：pred_mean分布 + 理论预测线
            plt.figure(figsize=(8, 6))
            
            # 画pred_mean的分布
            n_bins = 50
            plt.hist(pred_mean, bins=n_bins, alpha=0.7, density=True, 
                    label='Actual Predicted Mean Distribution', color='skyblue', edgecolor='black')
            
            # 画理论预测线
            plt.axvline(theoretical_pred_mean, color='red', linestyle='--', linewidth=3,
                    label=f'Theoretical Prediction: {theoretical_pred_mean:.4f}')
            
            # 画实际均值线作为对比
            actual_mean = np.mean(pred_mean)
            plt.axvline(actual_mean, color='blue', linestyle='-', linewidth=2,
                    label=f'Actual Mean: {actual_mean:.4f}')
            
            # 计算误差
            error = abs(theoretical_pred_mean - actual_mean)
            error_percentage = (error / abs(actual_mean)) * 100 if actual_mean != 0 else float('inf')
            
            # plt.title(f'Theory Validation: Predicted Mean Distribution - Variable {c}\n'
            #         f'Error: {error:.4f} ({error_percentage:.2f}%)')
            plt.xlabel('Predicted Mean Value')
            plt.ylabel('Density')
            plt.legend()
            plt.grid(True, alpha=0.3)
            
            # 保存图片
            save_path = os.path.join(folder_path, f'theory_validation_var{c}.png')
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            plt.close()
            
            print(f"Variable {c}: Theoretical={theoretical_pred_mean:.4f}, "
                f"Actual={actual_mean:.4f}, Error={error:.4f} ({error_percentage:.2f}%)")

        print("Theory validation plots completed!")

    def _get_theoretical_coeffs(self):
        strategy = self.args.strategy
        model = self.model

        # 获取测试数据来计算真实的E[σ_x]和E[μ_x]
        test_data, test_loader = self._get_data(flag='test')
        
        # 收集所有的μ_x和σ_x
        all_mu_x = []  # 存储所有 (B, C) 的均值
        all_sigma_x = []  # 存储所有 (B, C) 的标准差
        total_samples = 0
        
        print("Calculating E[σ_x] and E[μ_x] from test data...")
        
        for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(test_loader):
            batch_x = batch_x.float().to(self.device)  # (B, L, C)
            
            # 一次性计算所有样本所有channel的均值和标准差
            mu_x = torch.mean(batch_x, dim=1).detach().cpu().numpy()  # (B, C)
            sigma_x = torch.std(batch_x, dim=1).detach().cpu().numpy()  # (B, C)
            
            all_mu_x.append(mu_x)
            all_sigma_x.append(sigma_x)
            total_samples += batch_x.shape[0]
        
        # 合并所有batch的结果
        all_mu_x = np.concatenate(all_mu_x, axis=0)  # (total_samples, C)
        all_sigma_x = np.concatenate(all_sigma_x, axis=0)  # (total_samples, C)
        
        # 计算每个channel的期望值
        E_mu_x = np.mean(all_mu_x, axis=0)  # (C,)
        E_sigma_x = np.mean(all_sigma_x, axis=0)  # (C,)
        
        print(f"Processed {total_samples} samples with {all_mu_x.shape[1]} channels each")
        print(f"E_mu_x.shape: {E_mu_x.shape}")
        print(f"E_sigma_x.shape: {E_sigma_x.shape}")
        print(f"E[μ_x] range: [{E_mu_x.min():.6f}, {E_mu_x.max():.6f}]")
        print(f"E[σ_x] range: [{E_sigma_x.min():.6f}, {E_sigma_x.max():.6f}]")
        
        # 清理测试数据
        # del test_loader
        
        # 获取模型参数
        W = model.projector.weight              # (dout, din)
        b = model.projector.bias.unsqueeze(1)   # (dout, 1)
        alpha = model.encoder.norm.bias.unsqueeze(1)  # (din, 1)
        beta  = model.encoder.norm.weight.unsqueeze(1)    # (din, 1)
        
        print(f"W.shape: {W.shape}")
        print(f"b.shape: {b.shape}")
        print(f"alpha.shape: {alpha.shape}")
        print(f"beta.shape: {beta.shape}")
        
        v = W @ alpha + b                # (dout, 1)
        A = W @ torch.diag(beta.squeeze(1))       # (dout, din)

        # 计算 K_mu = mean(v)
        K_mu = torch.mean(v, dim=0)  # (1,)
        K_mu_value = K_mu.detach().cpu().numpy().item()
        
        print(f"K_μ = {K_mu_value:.6f}")
        
        if strategy == "RevIN_no_affine":
            # E[μ_y] = E[σ_x] * K_μ + E[μ_x] 
            ratio_mu_theory = E_sigma_x * K_mu_value + E_mu_x  # (C,)
            
        elif strategy == "RevIN_with_affine":
            gamma = model.RevIN.affine_weight  # (C,)
            delta = model.RevIN.affine_bias    # (C,)
            print(f"gamma.shape: {gamma.shape}")
            print(f"delta.shape: {delta.shape}")

            gamma_value = gamma.detach().cpu().numpy()  # (C,)
            delta_value = delta.detach().cpu().numpy()  # (C,)
            
            # E[μ_y] = E[σ_x] * (K_μ - δ_c) / γ_c + E[μ_x]
            ratio_mu_theory = E_sigma_x * (K_mu_value - delta_value) / gamma_value + E_mu_x  # (C,)
            
        elif strategy == "RevIN_mean_only":
            # E[μ_y] = K_μ + E[μ_x]
            ratio_mu_theory = K_mu_value + E_mu_x  # (C,)
            
        # elif strategy == "SIN":
        #     # SIN在没有强季节性的数据集上类似于mean-only方法
        #     # E[μ_y] = K_μ + E[μ_x]
        #     ratio_mu_theory = K_mu_value + E_mu_x  # (C,)
        elif strategy == "SIN":
            # SIN需要考虑U、phi、V参数的影响
            # E[μ_y] = K_μ + E[x*U*phi*V]
            
            # 获取SIN模块的参数
            sin_module = self.model.SIN
            U = sin_module.U  # (C, L, m_max)
            V = sin_module.V  # (C, H, m_max)
            phi = sin_module.phi  # (C, m_max)
            scale = sin_module.scale  # scalar
            Y_means = sin_module.Y_means  # (H, C)
            
            print(f"SIN parameters - U.shape: {U.shape}, V.shape: {V.shape}, phi.shape: {phi.shape}")
            print(f"Y_means.shape: {Y_means.shape}")  # 添加这行调试
            
            # 计算E[x*U*phi*V]的期望
            # 收集所有projection数据，然后一起计算均值
            all_projections = []
            
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(test_loader):
                if i >= 50:  # 限制计算量
                    break
                batch_x = batch_x.float().to(self.device)  # (B, L, C)
                
                # 模拟SIN的normalize过程
                x_centered = batch_x - sin_module.X_means.T
                theta_x = torch.einsum('blc,clm->bcm', x_centered, U)  # (B, C, m_max)
                
                # 模拟denormalize的投影部分
                theta_y = phi[None, :, :sin_module.m_max] * theta_x  # (B, C, m_max)
                projection = scale * torch.einsum('bcm,chm->bhc', theta_y, V)  # (B, H, C)
                
                # 收集所有的projection数据
                all_projections.append(projection.detach().cpu().numpy())
            
            # 将所有batch的projection数据拼接起来，然后计算均值
            all_projections = np.concatenate(all_projections, axis=0)  # (total_samples, H, C)
            print(f"all_projections.shape: {all_projections.shape}")  # 添加这行调试
            sin_correction = np.mean(all_projections, axis=(0, 1))  # (C,)
            print(f"sin_correction.shape: {sin_correction.shape}")  # 添加这行调试
            
            # E[μ_y] = K_μ + E[SIN_correction] + E[Y_means]
            # # 修正这里的计算
            # if Y_means.shape[0] == Y_means.shape[1]:  # 如果是方阵，可能需要转置
            #     Y_means_value = Y_means.mean().detach().cpu().numpy()  # 标量
            # else:
            #     # 如果Y_means是(H,C)，我们要计算每个C的均值
            #     Y_means_value = Y_means.mean(dim=0).detach().cpu().numpy()  # (C,)
            
            # 修正这里的计算
            # Y_means形状是(C, H)，我们要计算每个C的均值
            Y_means_value = Y_means.mean(dim=1).detach().cpu().numpy()  # (C,)

            print(f"Y_means_value.shape: {Y_means_value.shape if hasattr(Y_means_value, 'shape') else 'scalar'}")  # 添加这行调试
            
            ratio_mu_theory = K_mu_value + sin_correction + Y_means_value  # (C,)
            
            print(f"SIN correction shape: {sin_correction.shape}")
            print(f"Total samples used: {all_projections.shape[0]}")
            print(f"SIN correction range: [{sin_correction.min():.6f}, {sin_correction.max():.6f}]")
            
        # sigma_theory 直接设为1
        ratio_sigma_theory = np.ones_like(ratio_mu_theory)  # (C,)
        
        print(f"ratio_mu_theory.shape: {ratio_mu_theory.shape}")
        print(f"Theoretical μ_y range: [{ratio_mu_theory.min():.6f}, {ratio_mu_theory.max():.6f}]")
            
        return ratio_mu_theory, ratio_sigma_theory        

    def plot_model_comparison(self, strategies=["RevIN_no_affine", "RevIN_with_affine", "RevIN_mean_only", "SIN"]):
        """
        Compare multiple models on the same dataset and plot the results.
        
        Args:
            model_id (str): The model identifier (e.g., 'ETTh1_96_96')
            strategies (list): List of strategies to compare
        """
        print("Plotting model comparison for multiple strategies...")
        
        # Read data from different strategies
        all_preds = {}
        inputs = None
        trues = None

        model_id = self.args.model_id
        
        for strategy in strategies:
            setting = f"{model_id}_{strategy}_0"  # Assuming iteration 0
            folder_path = f"{self.args.resultsPath}/results/{setting}/"
            
            try:
                preds = np.load(folder_path + 'pred.npy')
                all_preds[strategy] = preds
                
                # inputs and trues should be the same across all strategies
                if inputs is None:
                    trues = np.load(folder_path + 'true.npy')
                    inputs = np.load(folder_path + 'inputs.npy')
                    
                print(f"Loaded {strategy}: preds shape {preds.shape}")
                    
            except FileNotFoundError:
                print(f"Warning: Results for {strategy} not found at {folder_path}")
                continue
        
        if inputs is None or len(all_preds) == 0:
            print("No valid data found for comparison")
            return
        
        # Create output directory
        output_folder = f"{self.args.resultsPath}/paperCompare/{model_id}/"
        if not os.path.exists(output_folder):
            os.makedirs(output_folder)

        # Define colors and line styles for different strategies
        strategy_styles = {
            'RevIN_no_affine': {'color': 'gold', 'linestyle': '-', 'alpha': 0.8, 'linewidth': 2},
            'RevIN_with_affine': {'color': 'red', 'linestyle': '-', 'alpha': 0.8, 'linewidth': 2},
            'RevIN_mean_only': {'color': 'green', 'linestyle': '--', 'alpha': 0.8, 'linewidth': 2},
            'SIN': {'color': 'purple', 'linestyle': '--', 'alpha': 0.8, 'linewidth': 2}
        }
        
        # Plot comparison figures (similar to PlotFigures but with multiple models)
        print("Start plotting comparison figures...")
        
        if 'solar' in model_id:
            plotInterval = 2
        else:
            plotInterval = 20
            
        for i in range(trues.shape[0]):  # Limit to first 100 samples
            if i % plotInterval == 0:
                plt.figure(figsize=(8, 6))
                
                # Plot ground truth (solid blue line, thickest)
                gt = np.concatenate((inputs[i, :, -1], trues[i, :, -1]), axis=0)
                x_axis = np.arange(len(gt))
                plt.plot(x_axis, gt, color='blue', linewidth=2, label='Ground Truth', linestyle='-')
                
                # Plot predictions from different strategies
                for strategy in strategies:
                    if strategy in all_preds:
                        pred = all_preds[strategy][i, :, -1]
                        pd = np.concatenate((inputs[i, :, -1], pred), axis=0)
                        style = strategy_styles[strategy]
                        plt.plot(x_axis, pd, 
                                color=style['color'], 
                                linestyle=style['linestyle'],
                                linewidth=style['linewidth'],
                                alpha=style['alpha'],
                                label=f'{strategy}')
                
                # Add vertical line to separate input and prediction regions
                input_len = inputs.shape[1]
                plt.axvline(x=input_len-1, color='red', linestyle=':', alpha=0.5, linewidth=1.2)
                
                plt.title(f'Model Comparison - Sample {i}')
                plt.xlabel('Time Steps')
                plt.ylabel('Value')
                plt.legend()
                plt.grid(True, alpha=0.3)
                
                # Save figure
                save_path = os.path.join(output_folder, f'comparison_{i}.png')
                plt.savefig(save_path, dpi=150, bbox_inches='tight')
                plt.close()
        
        print("Finished plotting comparison figures...")
        
    def plot_decouple_comparison(self, setting, strategies=["RevIN_no_affine", "RevIN_with_affine", "RevIN_mean_only", "SIN"]):
        """
        Compare Decouple model with other strategies and plot the results.
        For solar dataset, align with Decouple's saved array positions.
        
        Args:
            strategies (list): List of strategies to compare with Decouple
        """
        print("Plotting Decouple comparison with other strategies...")

        # 如果策略不是Decouple，则不进行比较
        if self.args.strategy != "Decouple":
            return
        
        model_id = self.args.model_id
        plot_variable = -1  # 默认使用最后一个变量
        
        # 首先读取Decouple策略的信息
        decouple_setting = setting
        decouple_folder = f"{self.args.resultsPath}/results/{decouple_setting}/"
        
        # 初始化all_preds字典
        all_preds = {}
        
        try:
            decouple_preds = np.load(decouple_folder + 'pred.npy')
            all_preds['Decouple'] = decouple_preds
            trues = np.load(decouple_folder + 'true.npy')
            inputs = np.load(decouple_folder + 'inputs.npy')
            
            # For solar, read the variable index and alignment info
            if 'solar' in model_id:
                try:
                    metrics = np.load(decouple_folder + 'metrics.npy')
                    if len(metrics) >= 5:
                        decouple_start_pos = int(metrics[2])
                        decouple_saved_count = int(metrics[3])
                        # decouple_saved_count = decouple_preds.shape[0]
                        zero_variable = int(metrics[4])
                        
                        if zero_variable >= 0:
                            plot_variable = zero_variable
                            print(f"Solar: Using variable {plot_variable} (found zero mean)")
                        else:
                            plot_variable = -1
                            print(f"Solar: Using last variable (no zero mean found)")
                        
                        print(f"Solar Decouple: start_pos={decouple_start_pos}, saved_count={decouple_saved_count}")
                except:
                    print("Warning: Could not read Decouple metrics for solar alignment")
            
            print(f"Loaded Decouple: preds shape {decouple_preds.shape}")
            
        except FileNotFoundError:
            print(f"Error: Decouple results not found at {decouple_folder}")
            return
        
        # Then load other strategies
        for strategy in strategies:
            setting = f"{model_id}_{strategy}_0"  # Assuming iteration 0
            folder_path = f"{self.args.resultsPath}/results/{setting}/"
            
            try:
                preds = np.load(folder_path + 'pred.npy')
                
                # For solar, align with Decouple's position
                if 'solar' in model_id and decouple_saved_count > 0:
                    # Calculate the corresponding slice for alignment
                    # Assuming each batch has the same size, we need to extract the same samples
                    # that Decouple saved (starting from decouple_start_pos batch)
                    # start_sample = decouple_start_pos * self.args.batch_size
                    start_sample = 0
                    end_sample = start_sample + decouple_saved_count
                    end_sample = min(end_sample, preds.shape[0])  # Don't exceed available data
                    
                    preds = preds[start_sample:end_sample]
                    print(f"Solar {strategy}: aligned to samples [{start_sample}:{end_sample}], shape {preds.shape}")
                
                all_preds[strategy] = preds
                print(f"Loaded {strategy}: preds shape {preds.shape}")
                    
            except FileNotFoundError:
                print(f"Warning: Results for {strategy} not found at {folder_path}")
                continue
        
        if inputs is None or len(all_preds) == 0:
            print("No valid data found for comparison")
            return
        
        # Create output directory
        output_folder = f"{self.args.resultsPath}/paperCompare/{model_id}_decouple/"
        if not os.path.exists(output_folder):
            os.makedirs(output_folder)

        # Define colors and line styles for different strategies
        strategy_styles = {
            'Decouple': {'color': 'blue', 'linestyle': '-', 'alpha': 0.9, 'linewidth': 1.5, 'label': 'DSPF (Ours)'},  # Thickest for main strategy
            'RevIN_no_affine': {'color': 'gold', 'linestyle': '-', 'alpha': 0.8, 'linewidth': 1.5, 'label': 'RevIN_no_affine'},
            'RevIN_with_affine': {'color': 'red', 'linestyle': '-', 'alpha': 0.8, 'linewidth': 1.5, 'label': 'RevIN_with_affine'},
            'RevIN_mean_only': {'color': 'green', 'linestyle': '--', 'alpha': 0.8, 'linewidth': 1.5, 'label': 'RevIN_mean_only'},
            'SIN': {'color': 'purple', 'linestyle': '--', 'alpha': 0.8, 'linewidth': 1.5, 'label': 'SIN'}
        }
        
        # Plot comparison figures
        print("Start plotting Decouple comparison figures...")
        
        if 'solar' in model_id:
            plotInterval = 1
        else:
            plotInterval = 20
            
        # Use the minimum number of samples across all strategies for fair comparison
        min_samples = min([pred.shape[0] for pred in all_preds.values()])
        print(f"Plotting {min_samples} samples with interval {plotInterval}")
            
        for i in range(min_samples):
            if i % plotInterval == 0:
                plt.figure(figsize=(10, 6))
                
                # Plot ground truth
                gt = np.concatenate((inputs[i, :, plot_variable], trues[i, :, plot_variable]), axis=0)
                x_axis = np.arange(len(gt))
                plt.plot(x_axis, gt, color='black', linewidth=3, label='Ground Truth', linestyle='-')
                
                # Plot predictions from different strategies
                plot_order = ['Decouple'] + strategies
                for strategy in plot_order:
                    if strategy in all_preds:
                        pred = all_preds[strategy][i, :, plot_variable]
                        pd = np.concatenate((inputs[i, :, plot_variable], pred), axis=0)
                        style = strategy_styles[strategy]
                        plt.plot(x_axis, pd, 
                                color=style['color'], 
                                linestyle=style['linestyle'],
                                linewidth=style['linewidth'],
                                alpha=style['alpha'],
                                label=f'{style["label"]}')
                
                # Add vertical line to separate input and prediction regions
                input_len = inputs.shape[1]
                plt.axvline(x=input_len-1, color='red', linestyle=':', alpha=0.5, linewidth=1.2)
                
                # plt.title(f'Decouple vs Others - Sample {i}')
                plt.xlabel('Time Steps')
                plt.ylabel('Value')
                plt.legend()
                plt.grid(True, alpha=0.3)
                
                # Save figure
                save_path = os.path.join(output_folder, f'decouple_comparison_{i}.png')
                plt.savefig(save_path, dpi=150, bbox_inches='tight')
                plt.close()
        
        print("Finished plotting Decouple comparison figures...")

