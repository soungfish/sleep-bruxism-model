import os
import torch
import numpy as np
import librosa
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.preprocessing import RobustScaler  
from sklearn.utils.class_weight import compute_class_weight
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, Subset
import logging
from datetime import datetime
import pandas as pd
import scipy.signal as signal  # 仅保留巴特沃斯滤波所需的signal模块

# Windows多进程配置
import torch.multiprocessing as mp
try:
    mp.set_start_method('spawn', force=True)
except RuntimeError:
    pass

# ----------------------
# 核心配置（清理与删除特征相关的冗余参数）
# ----------------------
class Config:
    BASE_DIR = "D:/test/"
    LONG_AUDIO_EXAMPLE_PATH = os.path.join(BASE_DIR, "long_audio_example.wav")
    DATA_DIR = os.path.join(BASE_DIR, "sleep_sounds/")
    MODEL_DIR = os.path.join(BASE_DIR, "models/")
    PLOT_DIR = os.path.join(BASE_DIR, "plots/")
    RESULT_DIR = os.path.join(BASE_DIR, "results/")
    LOG_DIR = os.path.join(BASE_DIR, f"logs/{datetime.now().strftime('%Y%m%d-%H%M%S')}")
    REAL_NOISE_DIR = os.path.join(BASE_DIR, "real_noises/")
    
    DENOISE_MODEL_PATH = os.path.join(MODEL_DIR, "denoise_auto_autoencoder.pth")
    CV_SUMMARY_PATH = os.path.join(RESULT_DIR, "10fold_cv_summary.txt")
    LONG_AUDIO_REPORT_PATH = os.path.join(RESULT_DIR, "long_audio_analysis.txt")
    TRAIN_RESULT_EXCEL = os.path.join(RESULT_DIR, "训练结果汇总.xlsx")
    
    # 音频参数（保留核心，删除与指定特征相关的HIGH_FREQ_THRESHOLD等）
    SAMPLE_RATE = 44100
    AUDIO_DURATION = 2
    SAMPLES_PER_AUDIO = SAMPLE_RATE * AUDIO_DURATION
    RMS_THRESHOLD = 0.001
    
    # 巴特沃斯滤波器参数（保留）
    FILTER_TYPE = 'highpass'
    FILTER_CUTOFF = 500
    FILTER_ORDER = 4
    
    # 数据增强参数（保留）
    AUG_NOISE_LEVEL = 0.002
    AUG_TIME_STRETCH_RANGE = (0.95, 1.05)
    AUG_PITCH_SHIFT_RANGE = (-1, 2)
    AUG_CROP_PROB = 0.3
    
    # 模型训练参数（保留）
    BATCH_SIZE = 32
    EPOCHS = 100
    INIT_LR = 1e-4
    WEIGHT_DECAY = 1e-5
    PATIENCE = 15
    
    # 保留特征参数（仅Mel/MFCC/ZCR/频谱对比度/声压级相关，删除GFCC参数）
    N_MELS = 64
    N_MFCC = 20
    HOP_LENGTH = 512
    N_FFT = 2048  # 补充明确傅里叶点数，避免歧义
    
    # 分类类别（保留）
    LABELS = {"moya": 0, "dahan": 1, "huanjingyin": 2}
    LABEL_NAMES = list(LABELS.keys())

# 创建目录（保留原逻辑）
for dir_path in [Config.DATA_DIR, Config.MODEL_DIR, Config.PLOT_DIR, Config.RESULT_DIR, Config.LOG_DIR, Config.REAL_NOISE_DIR]:
    os.makedirs(dir_path, exist_ok=True)

# 日志和中文配置（保留）
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)
plt.rcParams["font.family"] = ["SimHei", "WenQuanYi Micro Hei", "Heiti TC"]
plt.rcParams["axes.unicode_minus"] = False

# 设备选择（保留）
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
logger.info(f"使用设备: {device}")

# ----------------------
# 巴特沃斯滤波器（保留原逻辑）
# ----------------------
def butterworth_filter(audio_signal, sample_rate):
    nyquist = 0.5 * sample_rate
    if isinstance(Config.FILTER_CUTOFF, (list, tuple)):
        normalized_cutoff = [freq / nyquist for freq in Config.FILTER_CUTOFF]
    else:
        normalized_cutoff = Config.FILTER_CUTOFF / nyquist
    
    b, a = signal.butter(
        N=Config.FILTER_ORDER,
        Wn=normalized_cutoff,
        btype=Config.FILTER_TYPE,
        analog=False
    )
    filtered_signal = signal.filtfilt(b, a, audio_signal)
    return filtered_signal

# ----------------------
# 1. 声音预处理（保留原逻辑）
# ----------------------
def preprocess_audio(file_path, label_name):
    try:
        raw_signal, _ = librosa.load(
            file_path, 
            sr=Config.SAMPLE_RATE,
            mono=True,
            dtype=np.float32
        )
        
        filtered_signal = butterworth_filter(
            audio_signal=raw_signal,
            sample_rate=Config.SAMPLE_RATE
        )
        
        target_length = Config.SAMPLES_PER_AUDIO
        if len(filtered_signal) < target_length:
            filtered_signal = np.pad(
                filtered_signal, 
                pad_width=(0, target_length - len(filtered_signal)), 
                mode='constant'
            )
        else:
            filtered_signal = filtered_signal[:target_length]
        
        if label_name != "huanjingyin":
            rms_energy = librosa.feature.rms(y=filtered_signal).mean()
            if rms_energy < Config.RMS_THRESHOLD:
                raise ValueError(
                    f"音频能量过低（RMS={rms_energy:.6f} < 阈值{Config.RMS_THRESHOLD}）"
                )
        
        return filtered_signal
    
    except Exception as e:
        if label_name == "huanjingyin":
            logger.debug(f"huanjingyin文件保留（低能量）: {file_path}，原因：{str(e)}")
            return filtered_signal
        else:
            logger.warning(f"预处理失败，跳过音频 {file_path}：{str(e)}")
            return None

# ----------------------
# 2. 数据增强（保留原逻辑）
# ----------------------
def audio_augmentation(audio_signal):
    augmented = audio_signal.copy()
    
    if np.random.random() < 0.3:
        noise = np.random.normal(0, Config.AUG_NOISE_LEVEL, len(augmented))
        augmented = augmented + noise
        augmented = np.clip(augmented, -1, 1)
    
    if np.random.random() < 0.3:
        rate = np.random.uniform(*Config.AUG_TIME_STRETCH_RANGE)
        augmented = librosa.effects.time_stretch(augmented, rate=rate)
        augmented = librosa.util.fix_length(augmented, size=Config.SAMPLES_PER_AUDIO)
    
    if np.random.random() < 0.3:
        n_steps = np.random.randint(*Config.AUG_PITCH_SHIFT_RANGE)
        augmented = librosa.effects.pitch_shift(augmented, sr=Config.SAMPLE_RATE, n_steps=n_steps)
        augmented = librosa.util.fix_length(augmented, size=Config.SAMPLES_PER_AUDIO)
    
    return augmented

# ----------------------
# 3. 特征提取（核心修改：删除所有指定特征，仅保留基础有效特征）
# ----------------------
def extract_features(audio_signal):
    # 1. Mel频谱（含一阶/二阶差分）- 保留
    mel = librosa.feature.melspectrogram(
        y=audio_signal,
        sr=Config.SAMPLE_RATE, 
        n_mels=Config.N_MELS, 
        hop_length=Config.HOP_LENGTH, 
        n_fft=Config.N_FFT
    )
    mel = librosa.power_to_db(mel, ref=np.max)
    mel_delta = librosa.feature.delta(mel)
    mel_delta2 = librosa.feature.delta(mel, order=2)
    
    # 2. MFCC（含一阶/二阶差分）- 保留
    mfcc = librosa.feature.mfcc(
        y=audio_signal,
        sr=Config.SAMPLE_RATE, 
        n_mfcc=Config.N_MFCC, 
        hop_length=Config.HOP_LENGTH, 
        n_fft=Config.N_FFT
    )
    mfcc_delta = librosa.feature.delta(mfcc)
    mfcc_delta2 = librosa.feature.delta(mfcc, order=2)
    
    # 3. 零交叉率（ZCR，含一阶/二阶差分）- 保留（非指定删除特征）
    zcr = librosa.feature.zero_crossing_rate(y=audio_signal, hop_length=Config.HOP_LENGTH)
    zcr_delta = librosa.feature.delta(zcr)
    zcr_delta2 = librosa.feature.delta(zcr, order=2)
    
    # 4. 频谱对比度（含一阶/二阶差分）- 保留（非指定删除特征）
    spectral_contrast = librosa.feature.spectral_contrast(
        y=audio_signal,
        sr=Config.SAMPLE_RATE, 
        hop_length=Config.HOP_LENGTH, 
        n_fft=Config.N_FFT
    )
    sc_mean = np.mean(spectral_contrast, axis=0, keepdims=True)  # 压缩维度，确保时间步一致
    sc_delta = librosa.feature.delta(sc_mean)
    sc_delta2 = librosa.feature.delta(sc_mean, order=2)
    
    # 5. 平均声压级（含一阶/二阶差分）- 保留（非指定删除特征）
    rms = librosa.feature.rms(y=audio_signal, hop_length=Config.HOP_LENGTH)
    avg_spl = 20 * np.log10(rms / 20e-6 + 1e-10)  # 声压级计算（避免log(0)）
    avg_spl_delta = librosa.feature.delta(avg_spl)
    avg_spl_delta2 = librosa.feature.delta(avg_spl, order=2)
    
    # 6. 峰值声压级（含一阶/二阶差分）- 保留（非指定删除特征）
    frames = librosa.util.frame(
        audio_signal,
        frame_length=Config.N_FFT, 
        hop_length=Config.HOP_LENGTH
    )
    peak_amplitude = np.max(np.abs(frames), axis=0, keepdims=True)
    peak_spl = 20 * np.log10(peak_amplitude / 20e-6 + 1e-10)
    peak_spl_delta = librosa.feature.delta(peak_spl)
    peak_spl_delta2 = librosa.feature.delta(peak_spl, order=2)
    
    # 整合保留特征（已删除所有指定特征：频谱质心/带宽/能量熵/F0/高频占比/ZCR统计量/振幅调制/GFCC）
    all_features = [
        mel, mel_delta, mel_delta2,
        mfcc, mfcc_delta, mfcc_delta2,
        zcr, zcr_delta, zcr_delta2,
        sc_mean, sc_delta, sc_delta2,
        avg_spl, avg_spl_delta, avg_spl_delta2,
        peak_spl, peak_spl_delta, peak_spl_delta2
    ]
    
    # 统一时间维度（防止不同特征帧数量不一致）
    min_time_steps = min(feat.shape[1] for feat in all_features)
    aligned_features = [feat[:, :min_time_steps] for feat in all_features]
    
    # 特征归一化（抗异常值）
    feature_concat = np.concatenate(aligned_features, axis=0)
    scaler = RobustScaler()
    feature_norm = scaler.fit_transform(feature_concat.T).T  # 按时间步归一化
    feature_norm = np.clip(feature_norm, -3, 3)  # 截断极端值，稳定训练
    
    return feature_norm[np.newaxis, ...].astype(np.float32)  # 增加通道维度（适配CNN输入）

# ----------------------
# 4. 数据集类（核心修改：修正Dummy特征维度，匹配删除后的特征总数）
# ----------------------
class AudioDataset(Dataset):
    def __init__(self, data_dir, labels_map, denoise_model=None, use_augmentation=False):
        self.data_dir = data_dir
        self.labels_map = labels_map
        self.denoise_model = denoise_model
        self.use_augmentation = use_augmentation
        self.samples = []
        
        for label_name, label_idx in labels_map.items():
            label_dir = os.path.join(data_dir, label_name)
            if not os.path.exists(label_dir):
                logger.warning(f"类别目录不存在: {label_dir}")
                continue
            files = [f for f in os.listdir(label_dir) if f.lower().endswith((".wav", ".mp3"))]
            if not files:
                logger.warning(f"类别{label_name}下未找到音频文件")
                continue
                
            for file in files:
                file_path = os.path.join(label_dir, file)
                audio_signal = preprocess_audio(file_path, label_name)
                if audio_signal is not None:
                    self.samples.append((audio_signal, label_idx))
        
        logger.info(f"预处理完成，有效样本数: {len(self.samples)}")
        if len(self.samples) < 10:
            logger.warning("样本数量过少，可能导致模型训练不稳定")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        try:
            audio_signal, label = self.samples[idx]
            if self.use_augmentation:
                audio_signal = audio_augmentation(audio_signal)
            feature = extract_features(audio_signal)
            return torch.tensor(feature), label
        except Exception as e:
            logger.error(f"处理样本时出错 (index={idx}): {str(e)}")
            # 修正Dummy维度：保留特征总维度=64*3(Mel)+20*3(MFCC)+1*3(ZCR)+1*3(频谱对比度)+1*3(平均声压级)+1*3(峰值声压级)=264
            dummy_feature = torch.zeros((1, 264, 169))
            return dummy_feature, 0

# ----------------------
# SE注意力模块（保留原逻辑）
# ----------------------
class SEBlock(nn.Module):
    def __init__(self, channel, reduction=16):
        super(SEBlock, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y

# ----------------------
# 5. 模型架构（保留原逻辑，适配新特征维度）
# ----------------------
class AudioClassifier(nn.Module):
    def __init__(self, num_classes=len(Config.LABELS)):
        super().__init__()
        self.conv_layers = nn.Sequential(
            nn.Conv2d(1, 8, kernel_size=(3, 3), stride=(1, 2), padding=(1, 1)),
            nn.BatchNorm2d(8),
            nn.ReLU(),
            SEBlock(channel=8),
            nn.MaxPool2d(kernel_size=(2, 2), stride=(2, 2)),
            
            nn.Conv2d(8, 16, kernel_size=(3, 3), stride=(1, 2), padding=(1, 1)),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            SEBlock(channel=16),
            nn.MaxPool2d(kernel_size=(2, 2), stride=(2, 2)),
            
            nn.Conv2d(16, 32, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1)),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            SEBlock(channel=32),
            nn.AdaptiveAvgPool2d((1, 1))
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, num_classes)
        )
        self._initialize_weights()
    
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.01)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.01)
    
    def forward(self, x):
        x = self.conv_layers(x)
        x = self.classifier(x)
        return x

# ----------------------
# 6. 模型评估工具（保留原逻辑）
# ----------------------
def analyze_confusion_details(y_true, y_pred, class_names, fold=None):
    cm = confusion_matrix(y_true, y_pred)
    n_classes = len(class_names)
    
    total_accuracy = np.trace(cm) / np.sum(cm) if np.sum(cm) > 0 else 0
    macro_f1 = f1_score(y_true, y_pred, average='macro')
    
    metrics = []
    for i in range(n_classes):
        tp = cm[i, i]
        fp = np.sum(cm[:, i]) - tp
        fn = np.sum(cm[i, :]) - tp
        support = np.sum(cm[i, :])
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        metrics.append({
            "类别": class_names[i], "精确率": precision, "召回率": recall,
            "F1分数": f1, "支持样本数": support
        })
    
    moya_idx = Config.LABELS["moya"]
    dahan_idx = Config.LABELS["dahan"]
    moya_to_dahan = cm[moya_idx, dahan_idx]
    moya_total = np.sum(cm[moya_idx, :])
    moya_to_dahan_rate = moya_to_dahan / moya_total if moya_total > 0 else 0
    
    dahan_to_moya = cm[dahan_idx, moya_idx]
    dahan_total = np.sum(cm[dahan_idx, :])
    dahan_to_moya_rate = dahan_to_moya / dahan_total if dahan_total > 0 else 0
    
    report = [f"===== 第{fold+1}折交叉验证结果 ====="] if fold is not None else ["===== 10折交叉验证平均结果 ====="]
    report.extend([
        f"总体准确率: {total_accuracy:.4f}",
        f"宏平均F1分数: {macro_f1:.4f}",
        "\n每类性能指标:",
        f"{'类别':<10} {'精确率':<10} {'召回率':<10} {'F1分数':<10} {'支持样本数'}",
        "-" * 60
    ])
    for m in metrics:
        report.append(f"{m['类别']:<10} {m['精确率']:.4f}    {m['召回率']:.4f}    {m['F1分数']:.4f}    {m['支持样本数']}")
    
    report.extend([
        "\n重点混淆情况分析（moya与dahan）",
        f"moya被误分为dahan的比例: {moya_to_dahan_rate:.2%}",
        f"dahan被误分为moya的比例: {dahan_to_moya_rate:.2%}",
        "=" * 60 + "\n"
    ])
    
    return {
        "accuracy": total_accuracy, "macro_f1": macro_f1, "metrics": metrics,
        "moya_to_dahan_rate": moya_to_dahan_rate, "dahan_to_moya_rate": dahan_to_moya_rate,
        "report": "\n".join(report)
    }

# ----------------------
# 7. 长音频分析（保留原逻辑，适配新特征提取）
# ----------------------
def analyze_long_audio(file_path, model):
    if not os.path.exists(file_path):
        logger.warning(f"长音频文件不存在: {file_path}，跳过分析")
        return
    
    raw_signal, _ = librosa.load(file_path, sr=Config.SAMPLE_RATE)
    samples_per_segment = Config.SAMPLES_PER_AUDIO
    total_duration = len(raw_signal) / Config.SAMPLE_RATE
    num_segments = int(np.ceil(total_duration / Config.AUDIO_DURATION))
    results = []
    class_map = {v: k for k, v in Config.LABELS.items()}
    
    model.eval()
    for i in range(num_segments):
        start = i * samples_per_segment
        end = start + samples_per_segment
        segment = raw_signal[start:end]
        
        if len(segment) < samples_per_segment:
            segment = np.pad(segment, (0, samples_per_segment - len(segment)), mode="constant")
        filtered_segment = butterworth_filter(audio_signal=segment, sample_rate=Config.SAMPLE_RATE)
        
        feature = extract_features(filtered_segment)
        feature_tensor = torch.tensor(feature, dtype=torch.float32, device=device)
        with torch.no_grad():
            outputs = model(feature_tensor.unsqueeze(0))
            pred = torch.argmax(outputs, dim=1).cpu().numpy()[0]
        
        results.append((i*Config.AUDIO_DURATION, min((i+1)*Config.AUDIO_DURATION, total_duration), class_map[pred]))
    
    with open(Config.LONG_AUDIO_REPORT_PATH, "w", encoding="utf-8") as f:
        f.write(f"长音频分析结果（总时长: {total_duration:.1f}秒）\n")
        for start, end, cls in results:
            f.write(f"{start:.1f}-{end:.1f}秒: {cls}\n")
    logger.info(f"长音频分析完成，结果保存至: {Config.LONG_AUDIO_REPORT_PATH}")

# ----------------------
# 8. 主程序（保留原逻辑，无依赖修改）
# ----------------------
def main():
    try:
        full_dataset = AudioDataset(
            data_dir=Config.DATA_DIR,
            labels_map=Config.LABELS,
            use_augmentation=True
        )
        if len(full_dataset) == 0:
            logger.error("未找到有效音频样本，请检查数据目录或预处理逻辑！")
            return
        
        skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
        all_labels = [label for _, label in full_dataset.samples]
        fold_results = []
        best_global_acc = 0.0
        
        for fold, (train_idx, test_idx) in enumerate(skf.split(range(len(full_dataset)), all_labels)):
            logger.info(f"\n===== 第{fold+1}/10折交叉验证 =====")
            
            train_subset = Subset(full_dataset, train_idx)
            test_subset = Subset(full_dataset, test_idx)
            
            train_loader = DataLoader(
                train_subset, 
                batch_size=Config.BATCH_SIZE, 
                shuffle=True, 
                num_workers=1,
                pin_memory=True
            )
            test_loader = DataLoader(
                test_subset, 
                batch_size=Config.BATCH_SIZE, 
                shuffle=False, 
                num_workers=1,
                pin_memory=True
            )
            
            model = AudioClassifier(num_classes=len(Config.LABELS)).to(device)
            
            y_train = [full_dataset.samples[idx][1] for idx in train_idx]
            class_weights = compute_class_weight('balanced', classes=np.unique(y_train), y=y_train)
            class_weights = torch.tensor(class_weights, dtype=torch.float32, device=device)
            criterion = nn.CrossEntropyLoss(weight=class_weights)
            
            optimizer = optim.AdamW(model.parameters(), lr=Config.INIT_LR, weight_decay=Config.WEIGHT_DECAY)
            scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode='max', factor=0.5, patience=5
            )
            
            best_val_acc = 0.0
            no_improve = 0
            best_model_path = os.path.join(Config.MODEL_DIR, f"best_model_fold_{fold+1}.pth")
            
            for epoch in range(Config.EPOCHS):
                model.train()
                train_loss = 0.0
                train_correct = 0
                train_pred_moya = 0
                train_pred_dahan = 0
                train_pred_huanjingyin = 0
                
                for batch_idx, (features, labels) in enumerate(train_loader):
                    features = features.to(device)
                    labels = labels.to(device)
                    
                    optimizer.zero_grad()
                    outputs = model(features)
                    loss = criterion(outputs, labels)
                    loss.backward()
                    optimizer.step()
                    
                    train_loss += loss.item() * features.size(0)
                    preds = torch.argmax(outputs, dim=1)
                    train_correct += (preds == labels).sum().item()
                    train_pred_moya += torch.sum(preds == Config.LABELS["moya"]).item()
                    train_pred_dahan += torch.sum(preds == Config.LABELS["dahan"]).item()
                    train_pred_huanjingyin += torch.sum(preds == Config.LABELS["huanjingyin"]).item()
                
                train_loss_avg = train_loss / len(train_subset)
                train_acc = train_correct / len(train_subset)
                
                model.eval()
                val_loss = 0.0
                val_correct = 0
                val_pred_moya = 0
                val_pred_dahan = 0
                val_pred_huanjingyin = 0
                
                with torch.no_grad():
                    for features, labels in test_loader:
                        features = features.to(device)
                        labels = labels.to(device)
                        
                        outputs = model(features)
                        loss = criterion(outputs, labels)
                        val_loss += loss.item() * features.size(0)
                        
                        preds = torch.argmax(outputs, dim=1)
                        val_correct += (preds == labels).sum().item()
                        val_pred_moya += torch.sum(preds == Config.LABELS["moya"]).item()
                        val_pred_dahan += torch.sum(preds == Config.LABELS["dahan"]).item()
                        val_pred_huanjingyin += torch.sum(preds == Config.LABELS["huanjingyin"]).item()
                
                val_loss_avg = val_loss / len(test_subset)
                val_acc = val_correct / len(test_subset)
                
                scheduler.step(val_acc)
                
                if val_acc > best_val_acc:
                    best_val_acc = val_acc
                    torch.save(model.state_dict(), best_model_path)
                    no_improve = 0
                else:
                    no_improve += 1
                    if no_improve >= Config.PATIENCE:
                        logger.info("早停机制触发，提前结束训练")
                        break
                
                logger.info(
                    f"Epoch {epoch+1:3d} | "
                    f"训练损失: {train_loss_avg:.4f} | 训练准确率: {train_acc:.4f} | "
                    f"训练预测moya: {train_pred_moya} | dahan: {train_pred_dahan} | huanjingyin: {train_pred_huanjingyin} | "
                    f"验证损失: {val_loss_avg:.4f} | 验证准确率: {val_acc:.4f} | "
                    f"验证预测moya: {val_pred_moya} | dahan: {val_pred_dahan} | huanjingyin: {val_pred_huanjingyin}"
                )
            
            model.load_state_dict(torch.load(best_model_path))
            model.eval()
            y_true, y_pred = [], []
            with torch.no_grad():
                for features, labels in test_loader:
                    features = features.to(device)
                    labels = labels.to(device)
                    
                    outputs = model(features)
                    preds = torch.argmax(outputs, dim=1)
                    y_true.extend(labels.cpu().numpy())
                    y_pred.extend(preds.cpu().numpy())
            
            fold_metrics = analyze_confusion_details(y_true, y_pred, Config.LABEL_NAMES, fold)
            fold_results.append(fold_metrics)
            logger.info(fold_metrics["report"])
            
            if best_val_acc > best_global_acc:
                best_global_acc = best_val_acc
                torch.save(model.state_dict(), os.path.join(Config.MODEL_DIR, "best_global_model.pth"))
                logger.info(f"更新全局最优模型（准确率: {best_global_acc:.4f}）")
        
        excel_data = []
        for i, fold in enumerate(fold_results):
            excel_data.append({
                "折数": i + 1,
                "总体准确率": fold["accuracy"],
                "宏平均F1分数": fold["macro_f1"],
                "moya精确率": fold["metrics"][0]["精确率"],
                "moya召回率": fold["metrics"][0]["召回率"],
                "moya F1分数": fold["metrics"][0]["F1分数"],
                "dahan精确率": fold["metrics"][1]["精确率"],
                "dahan召回率": fold["metrics"][1]["召回率"],
                "dahan F1分数": fold["metrics"][1]["F1分数"],
                "huanjingyin精确率": fold["metrics"][2]["精确率"],
                "huanjingyin召回率": fold["metrics"][2]["召回率"],
                "huanjingyin F1分数": fold["metrics"][2]["F1分数"],
                "moya误分为dahan比例": fold["moya_to_dahan_rate"],
                "dahan误分为moya比例": fold["dahan_to_moya_rate"]
            })
        
        if fold_results:
            avg_acc = np.mean([f["accuracy"] for f in fold_results])
            avg_f1 = np.mean([f["macro_f1"] for f in fold_results])
        else:
            avg_acc = 0.0
            avg_f1 = 0.0
            
        excel_data.append({
            "折数": "平均值",
            "总体准确率": avg_acc,
            "宏平均F1分数": avg_f1,
            "moya精确率": np.mean([f["metrics"][0]["精确率"] for f in fold_results]) if fold_results else 0,
            "moya召回率": np.mean([f["metrics"][0]["召回率"] for f in fold_results]) if fold_results else 0,
            "moya F1分数": np.mean([f["metrics"][0]["F1分数"] for f in fold_results]) if fold_results else 0,
            "dahan精确率": np.mean([f["metrics"][1]["精确率"] for f in fold_results]) if fold_results else 0,
            "dahan召回率": np.mean([f["metrics"][1]["召回率"] for f in fold_results]) if fold_results else 0,
            "dahan F1分数": np.mean([f["metrics"][1]["F1分数"] for f in fold_results]) if fold_results else 0,
            "huanjingyin精确率": np.mean([f["metrics"][2]["精确率"] for f in fold_results]) if fold_results else 0,
            "huanjingyin召回率": np.mean([f["metrics"][2]["召回率"] for f in fold_results]) if fold_results else 0,
            "huanjingyin F1分数": np.mean([f["metrics"][2]["F1分数"] for f in fold_results]) if fold_results else 0,
            "moya误分为dahan比例": np.mean([f["moya_to_dahan_rate"] for f in fold_results]) if fold_results else 0,
            "dahan误分为moya比例": np.mean([f["dahan_to_moya_rate"] for f in fold_results]) if fold_results else 0
        })
        
        df = pd.DataFrame(excel_data)
        for col in df.columns.drop("折数"):
            if "比例" in col:
                df[col] = df[col].apply(lambda x: f"{x:.2%}")
            else:
                df[col] = df[col].apply(lambda x: round(x, 4))
        df.to_excel(Config.TRAIN_RESULT_EXCEL, index=False, engine="openpyxl")
        logger.info(f"训练结果已汇总至Excel: {Config.TRAIN_RESULT_EXCEL}")
        
        if os.path.exists(Config.LONG_AUDIO_EXAMPLE_PATH):
            best_model = AudioClassifier(num_classes=len(Config.LABELS)).to(device)
            best_model.load_state_dict(torch.load(os.path.join(Config.MODEL_DIR, "best_global_model.pth")))
            analyze_long_audio(Config.LONG_AUDIO_EXAMPLE_PATH, best_model)
        
    except Exception as e:
        logger.error(f"程序执行出错: {str(e)}", exc_info=True)

if __name__ == "__main__":
    main()