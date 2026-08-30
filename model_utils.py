"""
model_utils.py
==============
脑察 NeuroInsight 平台的模型层。

包含：
  - ERP 波形与特征处理（simulate_erp_waveform / extract_erp_features）
  - 结构化特征数据集构建（build_demo_dataset）
  - Ridge 预测模型 + LOSO-CV 验证（train_model_with_loso / predict_score）
  - SHAP 可解释性归因（get_shap_values）
  - 主成分分析 PCA（run_pca）  ← 新增

模型部分（RidgeRegressor + SHAP + PCA）可直接用于真实特征数据，
只要 extract_erp_features() 换成真实（MNE-Python）实现，其余代码无需改动。
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import shap


FEATURE_NAMES = ["P300_amp", "LPP_AUC", "N400_amp", "RewP_delta"]
FEATURE_LABELS = {
    "P300_amp": "P300 幅值（注意力）",
    "LPP_AUC": "LPP AUC（情绪唤起）",
    "N400_amp": "N400 幅值（语义契合）",
    "RewP_delta": "RewP Δ（购买动机）",
}
TIME_POINTS = np.linspace(-200, 800, 200)  # -200ms ~ 800ms，200个采样点


def simulate_erp_waveform(material_type: str, seed: int = None) -> dict:
    """
    生成一条 ERP 波形（Pz/CPz/FCz 三个代表性通道）。
    material_type: "high_appeal"（高吸引力素材）或 "low_appeal"（低吸引力素材）
    生产环境：用 MNE-Python 读取采集到的 .set/.cnt 文件，做预处理后
              取 evoked.get_data() 返回对应通道的时域波形。
    """
    rng = np.random.default_rng(seed)
    base_p300 = 6.0 if material_type == "high_appeal" else 2.5
    base_lpp = 4.5 if material_type == "high_appeal" else 1.5
    base_n400 = -3.5 if material_type == "high_appeal" else -1.0

    pz = base_p300 * np.exp(-((TIME_POINTS - 350) ** 2) / (2 * 80 ** 2))
    pz += rng.normal(0, 0.4, size=TIME_POINTS.shape)

    cpz = base_lpp * (TIME_POINTS > 400) * np.exp(-((TIME_POINTS - 600) ** 2) / (2 * 200 ** 2))
    cpz += rng.normal(0, 0.4, size=TIME_POINTS.shape)

    fcz = base_n400 * np.exp(-((TIME_POINTS - 400) ** 2) / (2 * 60 ** 2))
    fcz += rng.normal(0, 0.4, size=TIME_POINTS.shape)

    return {"time_ms": TIME_POINTS, "Pz": pz, "CPz": cpz, "FCz": fcz}


def extract_erp_features(waveform: dict) -> dict:
    """
    从波形中提取 4 个机理特征标量，对应模型形式化定义 A.2：
      P300_amp = Pz 通道在 250-500ms 窗口内的最大幅值
      LPP_AUC  = CPz 通道在 400-800ms 窗口内的曲线下面积
      N400_amp = FCz 通道在 300-500ms 窗口内的最小幅值
      RewP_delta = 反馈锁时的"获益-损失"波幅差
    """
    t = waveform["time_ms"]

    p300_win = (t >= 250) & (t <= 500)
    p300_amp = float(np.max(waveform["Pz"][p300_win]))

    lpp_win = (t >= 400) & (t <= 800)
    lpp_auc = float(np.trapezoid(waveform["CPz"][lpp_win], t[lpp_win]))

    n400_win = (t >= 300) & (t <= 500)
    n400_amp = float(np.min(waveform["FCz"][n400_win]))

    rewp_delta = float(0.3 * p300_amp + 0.2 * lpp_auc + np.random.default_rng(0).normal(0, 0.5))

    return {
        "P300_amp": p300_amp,
        "LPP_AUC": lpp_auc,
        "N400_amp": n400_amp,
        "RewP_delta": rewp_delta,
    }


def build_demo_dataset(n_subjects: int = 24, seed: int = 42) -> pd.DataFrame:
    """
    构造"被试 × 素材"结构化特征数据集。
    生产环境：这张表来自对所有采集数据批量跑 extract_erp_features() 后的汇总结果。
    列：subject_id, material_type, P300_amp, LPP_AUC, N400_amp, RewP_delta, effect_score
    """
    rng = np.random.default_rng(seed)
    rows = []
    for sid in range(n_subjects):
        for material_type in ["high_appeal", "low_appeal"]:
            wf = simulate_erp_waveform(
                material_type,
                seed=sid * 2 + (0 if material_type == "high_appeal" else 1),
            )
            feats = extract_erp_features(wf)
            base_score = 75 if material_type == "high_appeal" else 40
            effect_score = np.clip(base_score + rng.normal(0, 8), 0, 100)
            rows.append(
                {"subject_id": sid, "material_type": material_type, **feats, "effect_score": effect_score}
            )
    return pd.DataFrame(rows)


def train_model_with_loso(df: pd.DataFrame):
    """
    用留一被试交叉验证（LOSO-CV）训练 Ridge 回归模型。
    返回：最终模型（全部数据 refit）、标准化器、LOSO-CV 的 r 值列表
    """
    X = df[FEATURE_NAMES].values
    y = df["effect_score"].values
    groups = df["subject_id"].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    logo = LeaveOneGroupOut()
    r_scores = []
    for train_idx, test_idx in logo.split(X_scaled, y, groups):
        model = Ridge(alpha=1.0)
        model.fit(X_scaled[train_idx], y[train_idx])
        pred = model.predict(X_scaled[test_idx])
        if np.std(y[test_idx]) > 1e-6 and np.std(pred) > 1e-6:
            r = np.corrcoef(y[test_idx], pred)[0, 1]
            r_scores.append(r)

    final_model = Ridge(alpha=1.0)
    final_model.fit(X_scaled, y)

    return final_model, scaler, r_scores


def predict_score(model, scaler, features: dict) -> float:
    """给定一组 ERP 特征，返回 0-100 的预测效果得分。对应 A.5 输出层。"""
    x = np.array([[features[f] for f in FEATURE_NAMES]])
    x_scaled = scaler.transform(x)
    score = model.predict(x_scaled)[0]
    return float(np.clip(score, 0, 100))


def get_shap_values(model, scaler, df: pd.DataFrame):
    """
    计算 SHAP 特征归因，用于"可解释性"页面。
    返回 shap_values 数组和标准化后的背景数据。
    """
    X = df[FEATURE_NAMES].values
    X_scaled = scaler.transform(X)
    explainer = shap.LinearExplainer(model, X_scaled)
    shap_values = explainer.shap_values(X_scaled)
    return shap_values, X_scaled


# ---------------------------------------------------------------------------
# 主成分分析（PCA）  ← 新增
# ---------------------------------------------------------------------------
def run_pca(df: pd.DataFrame, n_components: int = 2):
    """
    对 ERP 神经特征做主成分分析（PCA），用于：
      1. 降维可视化：把 4 维神经特征投影到 2D 平面，观察不同素材类型的可分性；
      2. 特征结构解释：通过载荷矩阵理解各主成分由哪些原始神经指标主导；
      3. 冗余度分析：通过方差解释比例，评估神经指标之间的信息重叠。

    对应神经营销数据分析中的经典探索性步骤——在建立预测模型前，
    先用 PCA 判断 P300/LPP/N400/RewP 是否包含互补信息、以及样本是否天然聚类。

    返回一个字典，包含：
      - scores:            主成分得分 (n_samples × n_components)
      - loadings:          载荷矩阵 (n_features × n_components)
      - explained_var:     各主成分方差解释比例
      - cum_explained_var: 累计方差解释比例
      - feature_names:     原始特征名
      - labels:            每个样本的素材类型标签
      - scores_full:       全维主成分得分（用于碎石图）
      - explained_var_full:全维方差解释比例（用于碎石图）
    """
    X = df[FEATURE_NAMES].values
    labels = df["material_type"].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # 先做全维 PCA 用于碎石图 / 累计方差
    pca_full = PCA()
    scores_full = pca_full.fit_transform(X_scaled)
    explained_var_full = pca_full.explained_variance_ratio_

    # 再做指定维度的 PCA 用于可视化
    pca = PCA(n_components=n_components)
    scores = pca.fit_transform(X_scaled)
    loadings = pca.components_.T  # (n_features × n_components)

    return {
        "scores": scores,
        "loadings": loadings,
        "explained_var": pca.explained_variance_ratio_,
        "cum_explained_var": np.cumsum(explained_var_full),
        "feature_names": FEATURE_NAMES,
        "labels": labels,
        "scores_full": scores_full,
        "explained_var_full": explained_var_full,
    }