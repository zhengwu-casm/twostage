import math
import pandas as pd
import torch
import numpy as np
from matplotlib import pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from torch.utils.data import DataLoader, Dataset
from sklearn.model_selection import GroupShuffleSplit
import torch.nn as nn
import torch.optim as optim
import os
import csv
import random
import time
from datetime import datetime

import torch.nn.functional as F
# 请确保这些自定义模块的路径正确
from MultiHeadDifferentialTransformerLayer import DiffTransformerLayer
from InvertedDataEmbedding import DataEmbedding_inverted
from MPLs import MPLsModel
from Transformer_Decoder import Decoder

# ===================== 全局配置 =====================
# 基础配置
BASE_CONFIG = {
    "data_path": r'/twostage/data/train_dataset.csv',
    "pre_data_path": r'/twostage/data/test_dataset.csv',
    "base_result_path": r'/twostage/result',
    "fix_seed": 1045,
    "seg_len": 5,
    "timesteps": 11,
    "pre_len": 3,
    "batch_size": 64,
    "num_epochs": 1000,
    "learning_rate": 0.001,
    "model_dim": 128,
    "num_heads": 8,
    "num_layers": 3,
    "hidden_dim": 64,
    "dropout": 0.1,
    "chunk_size": 3,
    # 早停相关配置
    "patience": 80,  # 容忍多少轮验证损失不下降
    "min_delta": 0.000001,  # 最小改进值，小于该值视为无改进
    "restore_best_weights": True,  # 是否恢复最佳权重
    "warmup_epochs": 50,  # 新增：早停预热轮数（前50轮不监控）
    "train_val_size": 0.8,
    "train_size": 0.875
}

# 设置设备
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"使用设备: {device}")
print(f"PyTorch版本: {torch.__version__}")


# ===================== 工具函数 =====================
def same_seed(seed):
    """设置随机种子"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def create_directory(path):
    """创建目录（如果不存在）"""
    if not os.path.exists(path):
        os.makedirs(path)
    return path


def get_timestamp():
    """获取时间戳，用于区分不同运行结果"""
    return datetime.now().strftime("%Y%m%d_%H%M%S")


# ===================== 早停类 =====================
class EarlyStopping:
    """早停类：增加预热轮数，前N轮不监控早停，避免初期随机波动触发"""

    def __init__(self, patience=50, min_delta=1e-6, restore_best_weights=True, warmup_epochs=50):
        self.patience = patience  # 容忍轮数
        self.min_delta = min_delta  # 最小改进阈值
        self.restore_best_weights = restore_best_weights  # 是否恢复最佳权重
        self.warmup_epochs = warmup_epochs  # 预热轮数（前N轮不监控早停）

        self.counter = 0  # 计数：验证损失未改进的轮数
        self.best_loss = None  # 最佳验证损失
        self.best_epoch = 0  # 最佳轮数
        self.early_stop = False  # 是否触发早停
        self.best_model_state = None  # 最佳模型权重
        self.current_epoch = 0  # 当前轮数（新增）

    def __call__(self, val_loss, model):
        """
        每轮验证后调用，更新早停状态
        :param val_loss: 当前验证损失
        :param model: 模型实例
        """
        self.current_epoch += 1  # 累计当前轮数

        # 预热期内（前warmup_epochs轮）：只记录最佳损失，不触发早停
        if self.current_epoch <= self.warmup_epochs:
            # if self.best_loss is None or val_loss < self.best_loss - self.min_delta:
            #     self.best_loss = val_loss
            #     self.best_model_state = model.state_dict()
            #     self.best_epoch = self.current_epoch
            print(f"预热期 [{self.current_epoch}/{self.warmup_epochs}] - 暂不监控早停，当前验证损失: {val_loss:.6f}")
            return  # 预热期直接返回，不执行后续早停逻辑

        # 预热期结束后，执行正常早停逻辑
        # 初始化最佳损失（预热期后）
        if self.best_loss is None:
            self.best_loss = val_loss
            self.best_model_state = model.state_dict()
            self.best_epoch = self.current_epoch
        # 验证损失改进（下降）
        elif val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.best_model_state = model.state_dict()
            self.best_epoch = self.current_epoch
            self.counter = 0  # 重置计数器
        # 验证损失未改进
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
                print(f"\n早停触发！最佳轮数: {self.best_epoch}, 最佳验证损失: {self.best_loss:.6f}")
                # 恢复最佳权重
                if self.restore_best_weights and self.best_model_state is not None:
                    model.load_state_dict(self.best_model_state)

    def get_best_info(self):
        """返回最佳模型信息"""
        return {
            "best_epoch": self.best_epoch,
            "best_loss": self.best_loss,
            "early_stop_triggered": self.early_stop,
            "warmup_epochs": self.warmup_epochs,  # 新增：返回预热轮数
            "total_epochs_run": self.current_epoch  # 新增：返回总运行轮数
        }


# ===================== 数据处理 =====================
def data_original(data_path, seg_len=5, pre_len=3, return_groups=True):
    """加载原始数据集"""
    data_all = pd.read_csv(data_path)
    x, y, groups = [], [], []
    df = pd.DataFrame(data_all)

    for t in range(1, 5):
        for i in range(1, 3044):
            df1 = df[(df['id'] == i) & ((df['time'] == t) | (df['time'] == t + 1) |
                                        (df['time'] == t + 2) | (df['time'] == t + 3) |
                                        (df['time'] == t + 4))].iloc[:, 4:]
            x.append(df1.values.astype(np.float64))

            df2 = df[(df['id'] == i) & ((df['time'] == t + 5) | (df['time'] == t + 6) |
                                        (df['time'] == t + 7))][['mz']]
            y.append(df2.values.astype(np.float64))
            group_id = df[(df['id'] == i) & (df['time'] == t)]['group_id'].iloc[0]
            # group_id = i
            groups.append(group_id)

    x = torch.tensor(np.array(x), dtype=torch.float)
    y = torch.tensor(np.array(y), dtype=torch.float)
    if return_groups:
        return x, y, np.array(groups)
    return x, y


def pre_data(pre_data_path, seg_len=5):
    """加载预测数据集"""
    data_all = pd.read_csv(pre_data_path)
    a = []
    df = pd.DataFrame(data_all)
    t = 7
    for i in range(1, 3044):
        df1 = df[(df['id'] == i) & ((df['time'] == t) | (df['time'] == t + 1) |
                                    (df['time'] == t + 2) | (df['time'] == t + 3) |
                                    (df['time'] == t + 4))].iloc[:, 2:]
        a.append(df1.values.astype(np.float64))
    a = torch.tensor(np.array(a), dtype=torch.float)
    return a


class JZDataset(Dataset):
    """数据集类"""

    def __init__(self, x, y=None):
        self.x = torch.FloatTensor(x)
        self.y = torch.FloatTensor(y) if y is not None else None

    def __getitem__(self, idx):
        if self.y is None:
            return self.x[idx]
        else:
            return self.x[idx], self.y[idx]

    def __len__(self):
        return len(self.x)


# ===================== 模型定义 =====================
class PositionalEncoding(nn.Module):
    """位置编码类"""

    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super(PositionalEncoding, self).__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1)
        div_term = torch.exp((torch.arange(0, d_model, 2, dtype=float) * (-math.log(10000.0) / d_model)))
        pe[:, 0::2] = torch.sin(position.float() * div_term)
        pe[:, 1::2] = torch.cos(position.float() * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        self.register_buffer('pe', pe)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, src_emb):
        return self.dropout(src_emb + self.pe[:src_emb.size(0), :])


class TwostageHybridModel(nn.Module):
    """TwostageHybridModel模型"""

    def __init__(self, input_dim, model_dim, num_heads, num_layers, hidden_dim, output_dim,
                 dropout=0.1, pre_len=3, seg_len=5, chunk_size=3):
        super(TwostageHybridModel, self).__init__()
        self.pred_len = pre_len
        self.length_size = seg_len

        # Embedding
        self.embedding = DataEmbedding_inverted(self.length_size, model_dim, None, None, dropout)

        # MPLsModel模型
        self.lightts = MPLsModel(seq_len=seg_len, pred_len=pre_len, d_model=model_dim,
                                    enc_in=input_dim, dropout=dropout, chunk_size=chunk_size)

        # Transformer Decoder
        self.transformer_decoder = Decoder(
            [DiffTransformerLayer(d_model=model_dim, num_heads=num_heads, depth=l)
             for l in range(num_layers)],
            norm_layer=torch.nn.LayerNorm(model_dim)
        )

        self.projection = nn.Linear(model_dim, self.length_size, bias=True)

        # Dense层
        self.dense = nn.Linear(input_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.decoder = nn.Linear(hidden_dim, output_dim)

        # 初始化权重
        self.init_weights()

    def init_weights(self):
        initrange = 0.1
        self.embedding.value_embedding.weight.data.uniform_(-initrange, initrange)
        self.decoder.bias.data.zero_()
        self.decoder.weight.data.uniform_(-initrange, initrange)

    def forward(self, src):
        # Normalization
        means = src.mean(1, keepdim=True).detach()
        x_enc = src - means
        stdev = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
        x_enc /= stdev
        _, _, N = x_enc.shape

        # Embedding
        enc_out = self.embedding(x_enc, None)

        # Transformer Decoder
        enc_out = self.transformer_decoder(enc_out)
        dec_out = self.projection(enc_out).permute(0, 2, 1)[:, :, :N]

        # De-Normalization
        dec_out = dec_out * (stdev[:, 0, :].unsqueeze(1).repeat(1, self.length_size, 1))
        dec_out = dec_out + (means[:, 0, :].unsqueeze(1).repeat(1, self.length_size, 1))

        # LightTS处理
        dec_out = self.lightts(dec_out, None, None, None, None)

        # Dense层和输出
        dense_output = self.dense(dec_out)
        dense_output = self.relu(dense_output)
        output = self.decoder(dense_output)

        return output


# ===================== 训练和评估函数 =====================
def train_one_epoch(model, criterion, optimizer, train_loader, device):
    """训练一轮"""
    model.train()
    epoch_loss = 0.0
    for x_batch, y_batch in train_loader:
        x_batch, y_batch = x_batch.float().to(device), y_batch.float().to(device)
        optimizer.zero_grad()
        output = model(x_batch).to(device)
        loss = criterion(output.view(-1, output.size(-1)), y_batch.view(-1, y_batch.size(-1)))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1000)
        optimizer.step()
        epoch_loss += loss.item()
    return epoch_loss / len(train_loader)


def validate_one_epoch(model, criterion, val_loader, device):
    """验证一轮"""
    model.eval()
    val_loss = 0.0
    with torch.no_grad():
        for x_batch, y_batch in val_loader:
            x_batch, y_batch = x_batch.float().to(device), y_batch.float().to(device)
            output = model(x_batch).to(device)
            loss = criterion(output.view(-1, output.size(-1)), y_batch.view(-1, y_batch.size(-1)))
            val_loss += loss.item()
    return val_loss / len(val_loader)


def train_model(model, criterion, optimizer, train_dataloader, val_dataloader, num_epoch, loss_csv_path, device,
                config):
    """训练模型（集成早停，支持预热轮数）"""
    train_losses = []
    val_losses = []
    create_directory(os.path.dirname(loss_csv_path))

    # 初始化早停（传入预热轮数）
    early_stopping = EarlyStopping(
        patience=config['patience'],
        min_delta=config['min_delta'],
        restore_best_weights=config['restore_best_weights'],
        warmup_epochs=config['warmup_epochs']  # 传入预热轮数
    )

    # 写入CSV表头（包含验证损失）
    with open(loss_csv_path, mode='w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['Epoch', 'Train_Loss', 'Val_Loss'])

    # 开始训练
    start_time = time.time()
    for epoch in range(num_epoch):
        # 训练
        train_loss = train_one_epoch(model, criterion, optimizer, train_dataloader, device)
        # 验证
        val_loss = validate_one_epoch(model, criterion, val_dataloader, device)

        train_losses.append(train_loss)
        val_losses.append(val_loss)

        # 写入loss
        with open(loss_csv_path, mode='a', newline='') as file:
            writer = csv.writer(file)
            writer.writerow([epoch + 1, train_loss, val_loss])

        # 检查早停（包含预热逻辑）
        early_stopping(val_loss, model)
        if early_stopping.early_stop:
            break

        # 每50轮打印一次进度
        if (epoch + 1) % 50 == 0:
            elapsed_time = time.time() - start_time
            print(
                f'Epoch: {epoch + 1:04d}, Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}, Time: {elapsed_time:.2f}s')

    # 绘制损失曲线（包含训练和验证损失）
    plt.figure(figsize=(10, 6))
    plt.plot(range(1, len(train_losses) + 1), train_losses, label='Training Loss', color='b')
    plt.plot(range(1, len(val_losses) + 1), val_losses, label='Validation Loss', color='r')
    # 标记最佳点
    if early_stopping.best_epoch > 0:
        plt.scatter(early_stopping.best_epoch, early_stopping.best_loss,
                    color='green', s=100, label=f'Best Val Loss (Epoch {early_stopping.best_epoch})')
    # 标记预热期结束点
    plt.axvline(x=early_stopping.warmup_epochs, color='orange', linestyle='--', label=f'Warmup End (Epoch {early_stopping.warmup_epochs})')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.title(f'Training & Validation Loss Curve (Run Time: {get_timestamp()})')
    plt.legend()
    plt.grid(True)
    loss_fig_path = loss_csv_path.replace('.csv', '_loss.png')
    plt.savefig(loss_fig_path)
    plt.close()

    # 返回训练结果和早停信息
    return {
        'train_losses': train_losses,
        'val_losses': val_losses,
        'early_stop_info': early_stopping.get_best_info()
    }


def evaluate_model(model, criterion, dataloader, device):
    """评估模型"""
    model.eval()
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for x_batch, y_batch in dataloader:
            x_batch, y_batch = x_batch.float().to(device), y_batch.float().to(device)
            output = model(x_batch).to(device)
            all_preds.append(np.squeeze(output.cpu().numpy()))
            all_labels.append(np.squeeze(y_batch.cpu().numpy()))

    all_preds = np.vstack(all_preds)
    all_labels = np.vstack(all_labels)

    mae = mean_absolute_error(all_labels, all_preds)
    rmse = mean_squared_error(all_labels, all_preds, squared=False)
    r2 = r2_score(all_labels, all_preds)

    return {
        'mae': mae,
        'rmse': rmse,
        'r2': r2,
        'predictions': all_preds,
        'labels': all_labels
    }


def predict(model, predict_dataloader, device):
    """预测"""
    model.eval()
    all_preds = []
    with torch.no_grad():
        for x_batch in predict_dataloader:
            x_batch = x_batch.float().to(device)
            output = model(x_batch).to(device)
            all_preds.append(np.squeeze(output.cpu().numpy()))
    return np.vstack(all_preds)


# ===================== 主运行函数 =====================
def run_experiment(run_id, config=None):
    """
    运行单次实验
    :param run_id: 运行标识（数字）
    :param config: 配置字典，如果为None则使用BASE_CONFIG
    :return: 运行结果字典
    """
    # 使用配置
    if config is None:
        config = BASE_CONFIG.copy()

    # 设置随机种子（每个运行使用不同的种子偏移）
    run_seed = config['fix_seed'] + run_id - 1
    same_seed(run_seed)

    # 创建结果目录
    timestamp = get_timestamp()
    run_dir = create_directory(
        os.path.join(config['base_result_path'], f'run_{run_id}_{timestamp}')
    )

    print(f"\n{'=' * 50}")
    print(f"开始运行实验 {run_id} (时间戳: {timestamp})")
    print(f"结果保存路径: {run_dir}")
    print(f"使用随机种子: {run_seed}")
    print(f"早停预热轮数: {config['warmup_epochs']}")
    print(f"{'=' * 50}")

    # 1. 加载数据
    print("加载数据...")
    x, y, spatial_groups = data_original(config['data_path'], config['seg_len'], config['pre_len'])
    a = pre_data(config['pre_data_path'], config['seg_len'])
    print(f"总样本数: {len(x)}, 空间ID数: {len(np.unique(spatial_groups))}")

    # ===================== 核心：空间无泄露划分 =====================
    gss = GroupShuffleSplit(n_splits=1, train_size=config['train_val_size'], random_state=run_seed)
    train_val_idx, test_idx = next(gss.split(X=x, y=y, groups=spatial_groups))
    x_train_val, y_train_val = x[train_val_idx], y[train_val_idx]
    x_test, y_test = x[test_idx], y[test_idx]

    # 验证无空间泄露
    train_val_ids = set(spatial_groups[train_val_idx])
    test_ids = set(spatial_groups[test_idx])
    assert len(train_val_ids & test_ids) == 0, "存在空间泄露！"
    print("✅ 划分完成：训练集_验证集/测试集无空间ID重叠")


    groups_train_val = spatial_groups[train_val_idx]

    # ----------------------
    # 3. 第二步：从【训练集】中拆分出【验证集】（占原训练集≈25%组 → 全集≈20%）
    # ----------------------
    gss_val = GroupShuffleSplit(n_splits=1, train_size=config['train_size'], random_state=run_seed)
    train_idx, val_idx = next(gss_val.split(x_train_val, y_train_val, groups=groups_train_val))

    x_train, x_val = x_train_val[train_idx], x_train_val[val_idx]
    y_train, y_val = y_train_val[train_idx], y_train_val[val_idx]

    # 验证无空间泄露
    train_ids = set(groups_train_val[train_idx])
    val_ids = set(groups_train_val[val_idx])
    assert len(train_ids & val_ids) == 0, "存在空间泄露！"
    print("✅ 划分完成：训练集/验证集无空间ID重叠")

    # 2. 创建数据集和数据加载器
    # 数据集
    train_dataset = JZDataset(x_train, y_train)
    valid_dataset = JZDataset(x_val, y_val)
    test_dataset = JZDataset(x_test, y_test)

    predict_dataset = JZDataset(a)

    # train_dataset, valid_dataset = random_split(dataset, [train_size, valid_size])

    train_dataloader = DataLoader(train_dataset, batch_size=config['batch_size'], shuffle=True)
    valid_dataloader = DataLoader(valid_dataset, batch_size=config['batch_size'], shuffle=False)
    test_dataloader = DataLoader(test_dataset, batch_size=config['batch_size'], shuffle=False)
    predict_dataloader = DataLoader(predict_dataset, batch_size=config['batch_size'], shuffle=False)

    # 3. 初始化模型
    print("初始化模型...")
    input_dim = x.shape[2]
    output_dim = y.shape[2]

    model = TwostageHybridModel(
        input_dim=input_dim,
        model_dim=config['model_dim'],
        num_heads=config['num_heads'],
        num_layers=config['num_layers'],
        hidden_dim=config['hidden_dim'],
        output_dim=output_dim,
        dropout=config['dropout'],
        pre_len=config['pre_len'],
        seg_len=config['seg_len'],
        chunk_size=config['chunk_size']
    ).to(device)

    criterion = nn.MSELoss().to(device)
    optimizer = optim.SGD(model.parameters(), lr=config['learning_rate'], momentum=0.99)

    # 4. 训练模型（传入验证集）
    print("开始训练...")
    loss_csv_path = os.path.join(run_dir, f'run_{run_id}_training_loss.csv')
    train_results = train_model(
        model=model,
        criterion=criterion,
        optimizer=optimizer,
        train_dataloader=train_dataloader,
        val_dataloader=valid_dataloader,
        num_epoch=config['num_epochs'],
        loss_csv_path=loss_csv_path,
        device=device,
        config=config
    )

    # 5. 评估模型
    print("评估模型...")
    train_metrics = evaluate_model(model, criterion, train_dataloader, device)
    valid_metrics = evaluate_model(model, criterion, valid_dataloader, device)
    test_metrics = evaluate_model(model, criterion, test_dataloader, device)

    print(f"训练集 - MAE: {train_metrics['mae']:.4f}, RMSE: {train_metrics['rmse']:.4f}, R²: {train_metrics['r2']:.4f}")
    print(f"验证集 - MAE: {valid_metrics['mae']:.4f}, RMSE: {valid_metrics['rmse']:.4f}, R²: {valid_metrics['r2']:.4f}")
    print(f"测试集 - MAE: {test_metrics['mae']:.4f}, RMSE: {test_metrics['rmse']:.4f}, R²: {test_metrics['r2']:.4f}")
    print(f"早停信息 - 最佳轮数: {train_results['early_stop_info']['best_epoch']}, "
          f"最佳验证损失: {train_results['early_stop_info']['best_loss']:.6f}, "
          f"是否触发早停: {train_results['early_stop_info']['early_stop_triggered']}, "
          f"预热轮数: {train_results['early_stop_info']['warmup_epochs']}, "
          f"总运行轮数: {train_results['early_stop_info']['total_epochs_run']}")

    # 6. 保存评估结果（包含早停信息）
    metrics_path = os.path.join(run_dir, f'run_{run_id}_metrics.csv')
    with open(metrics_path, mode='w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['Set', 'MAE', 'RMSE', 'R2'])
        writer.writerow(['Train', train_metrics['mae'], train_metrics['rmse'], train_metrics['r2']])
        writer.writerow(['Valid', valid_metrics['mae'], valid_metrics['rmse'], valid_metrics['r2']])
        writer.writerow(['Test', test_metrics['mae'], test_metrics['rmse'], test_metrics['r2']])
        # 写入早停信息（新增预热相关）
        writer.writerow([])
        writer.writerow(['Early_Stopping_Metric', 'Value'])
        writer.writerow(['Best_Epoch', train_results['early_stop_info']['best_epoch']])
        writer.writerow(['Best_Val_Loss', train_results['early_stop_info']['best_loss']])
        writer.writerow(['Early_Stop_Triggered', train_results['early_stop_info']['early_stop_triggered']])
        writer.writerow(['Warmup_Epochs', train_results['early_stop_info']['warmup_epochs']])
        writer.writerow(['Total_Epochs_Run', train_results['early_stop_info']['total_epochs_run']])

    # 7. 预测并保存结果
    print("进行预测...")
    preds = predict(model, predict_dataloader, device)
    pred_path = os.path.join(run_dir, f'run_{run_id}_predictions.csv')
    with open(pred_path, mode='w', newline='') as file:
        writer = csv.writer(file)
        writer.writerows(preds)

    # 8. 保存模型（包含早停信息）
    model_path = os.path.join(run_dir, f'run_{run_id}_model.pth')
    torch.save({
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'config': config,
        'train_losses': train_results['train_losses'],
        'val_losses': train_results['val_losses'],
        'early_stop_info': train_results['early_stop_info'],
        'train_metrics': train_metrics,
        'valid_metrics': valid_metrics,
        'test_metrics': test_metrics,
        'run_id': run_id,
        'timestamp': timestamp
    }, model_path)

    # 整理结果
    result = {
        'run_id': run_id,
        'timestamp': timestamp,
        'config': config,
        'train_losses': train_results['train_losses'],
        'val_losses': train_results['val_losses'],
        'early_stop_info': train_results['early_stop_info'],
        'train_metrics': train_metrics,
        'valid_metrics': valid_metrics,
        'test_metrics': test_metrics,
        'model_path': model_path,
        'predictions_path': pred_path,
        'metrics_path': metrics_path,
        'loss_path': loss_csv_path
    }

    print(f"\n实验 {run_id} 完成！")
    print(f"模型保存路径: {model_path}")
    print(f"预测结果路径: {pred_path}")

    return result


def run_multiple_experiments(num_runs, custom_configs=None):
    """
    运行多次实验
    :param num_runs: 运行次数
    :param custom_configs: 自定义配置列表，如果为None则使用BASE_CONFIG
    :return: 所有运行结果的列表
    """
    all_results = []
    summary_path = os.path.join(BASE_CONFIG['base_result_path'], f'experiments_summary_{get_timestamp()}.csv')

    # 创建汇总CSV表头（增加预热和总运行轮数）
    with open(summary_path, mode='w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow([
            'Run_ID', 'Timestamp', 'Train_MAE', 'Train_RMSE', 'Train_R2',
            'Valid_MAE', 'Valid_RMSE', 'Valid_R2', 'Test_MAE', 'Test_RMSE', 'Test_R2', 'Final_Train_Loss', 'Final_Val_Loss',
            'Best_Epoch', 'Best_Val_Loss', 'Early_Stop_Triggered', 'Warmup_Epochs',
            'Total_Epochs_Run', 'Model_Path'
        ])

    # 运行多次实验
    for run_id in range(1, num_runs + 1):
        try:
            # 使用自定义配置或基础配置
            config = None
            if custom_configs and run_id <= len(custom_configs):
                config = custom_configs[run_id - 1]

            # 运行单次实验
            result = run_experiment(run_id, config)

            # 记录结果
            all_results.append(result)

            # 更新汇总CSV
            final_train_loss = result['train_losses'][-1] if result['train_losses'] else None
            final_val_loss = result['val_losses'][-1] if result['val_losses'] else None
            with open(summary_path, mode='a', newline='') as file:
                writer = csv.writer(file)
                writer.writerow([
                    run_id,
                    result['timestamp'],
                    result['train_metrics']['mae'],
                    result['train_metrics']['rmse'],
                    result['train_metrics']['r2'],
                    result['valid_metrics']['mae'],
                    result['valid_metrics']['rmse'],
                    result['valid_metrics']['r2'],
                    result['test_metrics']['mae'],
                    result['test_metrics']['rmse'],
                    result['test_metrics']['r2'],
                    final_train_loss,
                    final_val_loss,
                    result['early_stop_info']['best_epoch'],
                    result['early_stop_info']['best_loss'],
                    result['early_stop_info']['early_stop_triggered'],
                    result['early_stop_info']['warmup_epochs'],
                    result['early_stop_info']['total_epochs_run'],
                    result['model_path']
                ])

        except Exception as e:
            print(f"\n运行实验 {run_id} 时出错: {str(e)}")
            continue

    # 打印汇总信息
    print(f"\n{'=' * 50}")
    print(f"所有实验完成！共运行 {len(all_results)} 次有效实验")
    print(f"汇总结果保存至: {summary_path}")

    # 计算平均指标
    if all_results:
        avg_train_mae = np.mean([r['train_metrics']['mae'] for r in all_results])
        avg_train_rmse = np.mean([r['train_metrics']['rmse'] for r in all_results])
        avg_train_r2 = np.mean([r['train_metrics']['r2'] for r in all_results])
        avg_valid_mae = np.mean([r['valid_metrics']['mae'] for r in all_results])
        avg_valid_rmse = np.mean([r['valid_metrics']['rmse'] for r in all_results])
        avg_valid_r2 = np.mean([r['valid_metrics']['r2'] for r in all_results])
        avg_test_mae = np.mean([r['test_metrics']['mae'] for r in all_results])
        avg_test_rmse = np.mean([r['test_metrics']['rmse'] for r in all_results])
        avg_test_r2 = np.mean([r['test_metrics']['r2'] for r in all_results])
        avg_best_epoch = np.mean([r['early_stop_info']['best_epoch'] for r in all_results])
        avg_best_val_loss = np.mean([r['early_stop_info']['best_loss'] for r in all_results])
        avg_total_epochs = np.mean([r['early_stop_info']['total_epochs_run'] for r in all_results])

        print(f"\n平均训练MAE: {avg_train_mae:.4f}")
        print(f"平均训练RMSE: {avg_train_rmse:.4f}")
        print(f"平均训练R²: {avg_train_r2:.4f}")
        print(f"平均验证MAE: {avg_valid_mae:.4f}")
        print(f"平均验证RMSE: {avg_valid_rmse:.4f}")
        print(f"平均验证R²: {avg_valid_r2:.4f}")
        print(f"平均测试MAE: {avg_test_mae:.4f}")
        print(f"平均测试RMSE: {avg_test_rmse:.4f}")
        print(f"平均测试R²: {avg_test_r2:.4f}")
        print(f"平均最佳轮数: {avg_best_epoch:.1f}")
        print(f"平均最佳验证损失: {avg_best_val_loss:.6f}")
        print(f"平均总运行轮数: {avg_total_epochs:.1f}")

    return all_results


# ===================== 运行入口 =====================
if __name__ == "__main__":
    # 配置运行次数
    NUM_RUNS = 30  # 修改这里来设置运行次数

    # 可选：自定义不同运行的配置
    # custom_configs = [
    #     BASE_CONFIG.copy(),  # 第一次运行使用基础配置
    #     {**BASE_CONFIG.copy(), 'model_dim': 128},  # 第二次运行修改学习率
    #     {**BASE_CONFIG.copy(), 'num_layers': 3}  # 第三次运行修改层数
    # ]

    # 运行多次实验
    # results = run_multiple_experiments(NUM_RUNS, custom_configs)

    # 使用基础配置运行多次
    results = run_multiple_experiments(NUM_RUNS)