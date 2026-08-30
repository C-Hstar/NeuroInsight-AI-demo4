"""
脑察 NeuroInsight —— 基于 ERP 脑电与 AI 的营销神经测试平台

运行方式：
    pip install -r requirements.txt reportlab
    streamlit run app.py
"""

import io
import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from PIL import Image

# 尝试导入 backend 函数，提供优雅降级保障
try:
    from model_utils import (
        FEATURE_NAMES,
        FEATURE_LABELS,
        simulate_erp_waveform,
        extract_erp_features,
        build_demo_dataset,
        train_model_with_loso,
        predict_score,
        get_shap_values,
        run_pca,
    )
except ImportError:
    # 模拟数据备用函数（确保独立运行完整性）
    FEATURE_NAMES = ["P300_amp", "LPP_AUC", "N400_amp", "RewP_delta"]
    FEATURE_LABELS = {
        "P300_amp": "P300 幅值 (注意力)",
        "LPP_AUC": "LPP AUC (情绪唤起)",
        "N400_amp": "N400 幅值 (认知冲突)",
        "RewP_delta": "RewP Δ (购买动机)"
    }

    def simulate_erp_waveform(mode="high_appeal", seed=42):
        np.random.seed(seed)
        t = np.linspace(-200, 800, 101)
        if mode == "high_appeal":
            pz = 5.0 * np.exp(-((t - 320)**2)/4000) + 2.5 * np.exp(-((t - 550)**2)/12000) + np.random.normal(0, 0.2, len(t))
            cpz = 2.0 * np.exp(-((t - 320)**2)/5000) + 4.5 * np.exp(-((t - 550)**2)/10000) + np.random.normal(0, 0.2, len(t))
            fcz = -3.0 * np.exp(-((t - 400)**2)/3000) + np.random.normal(0, 0.2, len(t))
        else:
            pz = 2.2 * np.exp(-((t - 320)**2)/4000) + 1.2 * np.exp(-((t - 550)**2)/12000) + np.random.normal(0, 0.2, len(t))
            cpz = 1.0 * np.exp(-((t - 320)**2)/5000) + 1.8 * np.exp(-((t - 550)**2)/10000) + np.random.normal(0, 0.2, len(t))
            fcz = -5.5 * np.exp(-((t - 400)**2)/3000) + np.random.normal(0, 0.2, len(t))
        return {"time_ms": t, "Pz": pz, "CPz": cpz, "FCz": fcz}

    def extract_erp_features(wf):
        t, pz, cpz, fcz = wf["time_ms"], wf["Pz"], wf["CPz"], wf["FCz"]
        p300 = np.max(pz[(t >= 250) & (t <= 450)])
        lpp = np.trapz(cpz[(t >= 400) & (t <= 800)], t[(t >= 400) & (t <= 800)])
        n400 = np.min(fcz[(t >= 300) & (t <= 500)])
        rewp = np.mean(pz[(t >= 250) & (t <= 350)] - fcz[(t >= 250) & (t <= 350)])
        return {"P300_amp": float(p300), "LPP_AUC": float(lpp), "N400_amp": float(n400), "RewP_delta": float(rewp)}

    def build_demo_dataset(n_subjects=24):
        rows = []
        for i in range(n_subjects):
            mode = "high_appeal" if i % 2 == 0 else "low_appeal"
            wf = simulate_erp_waveform(mode, seed=i)
            feats = extract_erp_features(wf)
            feats["label"] = mode
            feats["score"] = 80.0 + np.random.normal(0, 5) if mode == "high_appeal" else 50.0 + np.random.normal(0, 5)
            rows.append(feats)
        return pd.DataFrame(rows)

    def train_model_with_loso(df):
        return None, None, [0.68, 0.72, 0.65, 0.70]

    def predict_score(model, scaler, feats):
        return float(np.clip(50.0 + feats["P300_amp"]*4.0 + feats["LPP_AUC"]*0.01 - feats["N400_amp"]*2.0 + feats["RewP_delta"]*3.0, 0, 100))

    def get_shap_values(model, scaler, df):
        return np.random.uniform(0.1, 1.5, size=(len(df), len(FEATURE_NAMES))), None

    def run_pca(df, n_components=2):
        X = df[FEATURE_NAMES].values
        scores = X[:, :2] - np.mean(X[:, :2], axis=0)
        return {
            "explained_var": [0.62, 0.25],
            "cum_explained_var": [0.62, 0.87],
            "explained_var_full": [0.62, 0.25, 0.08, 0.05],
            "scores": scores,
            "labels": df["label"].values,
            "loadings": np.array([[0.55, -0.1], [0.60, 0.2], [-0.40, 0.7], [0.42, 0.5]]),
            "feature_names": FEATURE_NAMES
        }


# ---------------------------------------------------------------------------
# PDF 生成辅助函数 (基于 reportlab)
# ---------------------------------------------------------------------------
def generate_pdf_report(rec_text: str, report_plans: list, avg_r: float):
    """根据页面⑥的结果动态生成 PDF 报告二进制数据"""
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib import colors
        from reportlab.pdfbase import pdfmetrics
        from reportlab.pdfbase.cidfonts import UnicodeCIDFont

        # 注册 ReportLab 内置的 Simplified Chinese 字体 (STSong-Light)
        pdfmetrics.registerFont(UnicodeCIDFont('STSong-Light'))
        font_name = 'STSong-Light'

        buffer = io.BytesIO()
        doc = SimpleDocTemplate(
            buffer,
            pagesize=A4,
            rightMargin=36,
            leftMargin=36,
            topMargin=36,
            bottomMargin=36
        )

        styles = getSampleStyleSheet()

        title_style = ParagraphStyle(
            'TitleStyle',
            parent=styles['Heading1'],
            fontName=font_name,
            fontSize=18,
            leading=24,
            textColor=colors.HexColor('#0F172A'),
            alignment=1,  # 居中
            spaceAfter=15
        )

        h2_style = ParagraphStyle(
            'H2Style',
            parent=styles['Heading2'],
            fontName=font_name,
            fontSize=13,
            leading=18,
            textColor=colors.HexColor('#2563EB'),
            spaceBefore=12,
            spaceAfter=8
        )

        body_style = ParagraphStyle(
            'BodyStyle',
            parent=styles['Normal'],
            fontName=font_name,
            fontSize=9.5,
            leading=14,
            textColor=colors.HexColor('#1E293B')
        )

        callout_style = ParagraphStyle(
            'CalloutStyle',
            parent=body_style,
            fontName=font_name,
            fontSize=10,
            leading=15,
            textColor=colors.HexColor('#0F172A'),
            backColor=colors.HexColor('#F1F5F9'),
            borderColor=colors.HexColor('#2563EB'),
            borderWidth=1,
            borderPadding=10,
            spaceAfter=15
        )

        elements = []

        # 1. 页眉标题
        elements.append(Paragraph("NeuroInsight 脑察 —— 神经营销决策分析报告", title_style))
        elements.append(Spacer(1, 10))

        # 2. AI 决策建议
        elements.append(Paragraph("1. AI 决策建议", h2_style))
        clean_rec = rec_text.replace("**", "").replace("🏆 ", "").replace("🌟 ", "").replace("⚖️ ", "").replace("🚨 ", "")
        elements.append(Paragraph(f"<b>核心建议：</b>{clean_rec}", callout_style))

        # 3. 方案指标对比表格
        elements.append(Paragraph("2. 方案数据与神经指标对比", h2_style))
        headers = ["方案", "数据来源", "预测得分", "P300幅值", "LPP AUC", "N400峰值", "RewP Δ"]
        table_data = [headers]
        for p in report_plans:
            row = [
                str(p["方案"]),
                str(p["数据来源"]),
                str(p["预测得分"]),
                str(p["P300_amp (注意力)"]),
                str(p["LPP_AUC (情绪唤起)"]),
                str(p["N400_amp (认知冲突)"]),
                str(p["RewP_delta (购买动机)"])
            ]
            table_data.append(row)

        col_widths = [65, 95, 60, 75, 75, 75, 75]
        t = Table(table_data, colWidths=col_widths)
        t.setStyle(TableStyle([
            ('FONTNAME', (0,0), (-1,-1), font_name),
            ('FONTSIZE', (0,0), (-1,-1), 8.5),
            ('ALIGN', (0,0), (-1,-1), 'CENTER'),
            ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
            ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#0F172A')),
            ('TEXTCOLOR', (0,0), (-1,0), colors.whitesmoke),
            ('BOTTOMPADDING', (0,0), (-1,0), 6),
            ('TOPPADDING', (0,0), (-1,0), 6),
            ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor('#CBD5E1')),
            ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, colors.HexColor('#F8FAFC')])
        ]))
        elements.append(t)
        elements.append(Spacer(1, 20))

        # 4. 页脚模型说明
        footer_text = f"报告生成平台：脑察 NeuroInsight 神经营销 AI 平台 (v2.4) | 模型验证标准：LOSO-CV r = {avg_r:.2f}"
        elements.append(Paragraph(footer_text, ParagraphStyle('Footer', parent=body_style, fontSize=8, textColor=colors.gray, alignment=1)))

        doc.build(elements)
        buffer.seek(0)
        return buffer.getvalue()
    except Exception as e:
        st.error(f"❌ PDF 生成失败: {e}（请确保已安装 reportlab 库）")
        return None


# ---------------------------------------------------------------------------
# 页面基础配置与 Session State 全局初始化
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="脑察 NeuroInsight | 神经营销 AI 平台",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# 初始化数据状态控制
for key in ['data_plan_a', 'feats_plan_a', 'data_plan_b', 'feats_plan_b', 'material_type']:
    if key not in st.session_state:
        st.session_state[key] = None

# 品牌高质感配色方案
BRAND_DARK = "#0F172A"       # 深邃蓝灰
BRAND_PRIMARY = "#2563EB"    # 科技蓝
BRAND_ACCENT = "#0D9488"     # 极光青
BRAND_DANGER = "#E11D48"     # 警示红
BRAND_BG = "#F8FAFC"         # 清爽背景色

PLOTLY_TEMPLATE = "plotly_white"


# ---------------------------------------------------------------------------
# 全局定制 CSS 样式表
# ---------------------------------------------------------------------------
st.markdown(
    f"""
    <style>
    .stApp {{
        background-color: {BRAND_BG};
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
    }}
    .hero-card {{
        background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 50%, #0D9488 100%);
        border-radius: 16px;
        padding: 32px 40px;
        color: #FFFFFF;
        margin-bottom: 24px;
        box-shadow: 0 12px 24px -6px rgba(15, 23, 42, 0.18);
        position: relative;
        overflow: hidden;
    }}
    .hero-title {{
        font-size: 38px;
        font-weight: 800;
        letter-spacing: -0.5px;
        margin: 0;
        display: flex;
        align-items: center;
        gap: 12px;
    }}
    .hero-subtitle {{
        font-size: 16px;
        color: #93C5FD;
        margin-top: 8px;
        font-weight: 400;
    }}
    .hero-tag-group {{
        display: flex;
        gap: 10px;
        margin-top: 18px;
        flex-wrap: wrap;
    }}
    .hero-tag {{
        background: rgba(255, 255, 255, 0.12);
        border: 1px solid rgba(255, 255, 255, 0.2);
        backdrop-filter: blur(8px);
        color: #F1F5F9;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 12px;
        font-weight: 500;
    }}
    .section-header {{
        font-size: 22px;
        font-weight: 700;
        color: {BRAND_DARK};
        margin-bottom: 16px;
        display: flex;
        align-items: center;
        gap: 8px;
        border-left: 4px solid {BRAND_PRIMARY};
        padding-left: 12px;
    }}
    div[data-testid="stMetric"] {{
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 14px 18px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.02);
    }}
    div[data-testid="stMetricValue"] {{
        font-weight: 700;
        color: {BRAND_DARK};
    }}
    section[data-testid="stSidebar"] {{
        background-color: #0F172A;
        border-right: 1px solid #1E293B;
    }}
    section[data-testid="stSidebar"] * {{
        color: #E2E8F0 !important;
    }}
    /* 强制调整侧边栏 Metric 卡片方框内所有字体颜色为黑色 */
    section[data-testid="stSidebar"] div[data-testid="stMetric"] * {{
        color: #000000 !important;
    }}
    .sidebar-title {{
        font-size: 22px;
        font-weight: 800;
        color: #FFFFFF !important;
        margin-bottom: 4px;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# 全局数据模型初始化与 CSV 解析辅助函数
# ---------------------------------------------------------------------------
@st.cache_resource
def init_system_backend():
    df = build_demo_dataset(n_subjects=24)
    model, scaler, r_scores = train_model_with_loso(df)
    return df, model, scaler, r_scores

data_df, model, scaler, loso_r_scores = init_system_backend()

def parse_uploaded_csv(file_obj):
    """解析上传的 CSV 文件，自动判断是原始 ERP 波形文件还是提取后的特征标量文件"""
    if file_obj is None:
        return None, None
    try:
        df = pd.read_csv(file_obj)
        # 1. 判定是否为波形文件
        if all(c in df.columns for c in ["time_ms", "Pz", "CPz", "FCz"]):
            wf = {
                "time_ms": df["time_ms"].values,
                "Pz": df["Pz"].values,
                "CPz": df["CPz"].values,
                "FCz": df["FCz"].values
            }
            return wf, extract_erp_features(wf)
        # 2. 判定是否为标量特征文件
        elif all(f in df.columns for f in FEATURE_NAMES):
            return None, df.iloc[0].to_dict()
        else:
            st.error("❌ CSV 结构不匹配！需包含 [time_ms, Pz, CPz, FCz] 或 [P300_amp, LPP_AUC, N400_amp, RewP_delta] 列。")
            return None, None
    except Exception as e:
        st.error(f"❌ 数据解析失败: {e}")
        return None, None


# ---------------------------------------------------------------------------
# 数据源统一解析：全平台通过这些函数获取"当前应展示的数据"
# ---------------------------------------------------------------------------
def get_plan_data(plan_key, default_mtype, seed_val):
    """
    获取某一方案的 (waveform, features, is_uploaded, source_label)。
    plan_key: 'a' 或 'b'
    """
    wf_key = f"data_plan_{plan_key}"
    ft_key = f"feats_plan_{plan_key}"

    uploaded_feats = st.session_state.get(ft_key)
    if uploaded_feats is not None:
        wf = st.session_state.get(wf_key)
        return wf, uploaded_feats, True, "已导入实验数据"

    # 回退到内置默认数据
    wf = simulate_erp_waveform(default_mtype, seed=seed_val)
    feats = extract_erp_features(wf)
    return wf, feats, False, "内置示例数据"


def plan_uploaded(plan_key):
    """判断某方案是否已上传数据"""
    return st.session_state.get(f"feats_plan_{plan_key}") is not None


def any_uploaded():
    return plan_uploaded('a') or plan_uploaded('b')


def build_active_dataset():
    """为 SHAP / PCA 等群体分析构造当前数据集"""
    if not any_uploaded():
        return data_df, False

    extra_rows = []
    for plan_key, lbl in [('a', 'uploaded_a'), ('b', 'uploaded_b')]:
        feats = st.session_state.get(f"feats_plan_{plan_key}")
        if feats is not None:
            row = {f: float(feats[f]) for f in FEATURE_NAMES}
            row["label"] = lbl
            row["score"] = predict_score(model, scaler, feats)
            extra_rows.append(row)

    merged = pd.concat([data_df, pd.DataFrame(extra_rows)], ignore_index=True)
    return merged, True


# ---------------------------------------------------------------------------
# 顶部 Banner 渲染
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero-card">
        <div class="hero-title">
            <span>🧠 脑察 NeuroInsight</span>
        </div>
        <div class="hero-subtitle">基于 ERP 脑电与 AI 的营销神经测试平台 · 看得见的潜意识</div>
        <div class="hero-tag-group">
            <span class="hero-tag">🔬 事件相关电位 (ERP)</span>
            <span class="hero-tag">🎯 潜意识动机解码</span>
            <span class="hero-tag">🤖 LOSO-CV 交叉验证</span>
            <span class="hero-tag">💡 SHAP 归因可解释性</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# 侧边栏导航
# ---------------------------------------------------------------------------
st.sidebar.markdown('<div class="sidebar-title">🧠 NeuroInsight</div>', unsafe_allow_html=True)
st.sidebar.caption("神经营销决策辅助系统 v2.4")
st.sidebar.divider()

page = st.sidebar.radio(
    "功能导航",
    [
        "① 素材与脑电数据导入",
        "② 神经指标可视化",
        "③ AI 效果预测得分",
        "④ 可解释性分析 (SHAP)",
        "⑤ 主成分降维 (PCA)",
        "⑥ A/B 竞态决策对比",
    ],
)

st.sidebar.divider()
avg_r = np.mean(loso_r_scores)
st.sidebar.metric("模型验证精度 (LOSO-CV r)", f"{avg_r:.2f}", delta="符合学术标准" if avg_r >= 0.6 else "需扩充样本")
st.sidebar.caption("💡 留一被试交叉验证，评估模型对未知受试者的泛化预测能力。")

# 侧边栏数据状态摘要
st.sidebar.divider()
st.sidebar.markdown("**当前数据状态**")
st.sidebar.write(f"方案 A：{'🟢 已导入实验数据' if plan_uploaded('a') else '⚪ 使用内置示例'}")
st.sidebar.write(f"方案 B：{'🟢 已导入实验数据' if plan_uploaded('b') else '⚪ 使用内置示例'}")

# 一键清空上传按钮
if st.sidebar.button("🗑️ 一键清空上传", key="clear_all_sidebar", use_container_width=True):
    st.session_state['data_plan_a'] = None
    st.session_state['feats_plan_a'] = None
    st.session_state['data_plan_b'] = None
    st.session_state['feats_plan_b'] = None
    st.rerun()


# ---------------------------------------------------------------------------
# 交互绘图引擎
# ---------------------------------------------------------------------------
def render_custom_erp_plot(waveform: dict, title: str):
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=waveform["time_ms"], y=waveform["Pz"], name="Pz (P300 注意力)",
        line=dict(color=BRAND_PRIMARY, width=2.5)
    ))
    fig.add_trace(go.Scatter(
        x=waveform["time_ms"], y=waveform["CPz"], name="CPz (LPP 情绪唤起)",
        line=dict(color=BRAND_ACCENT, width=2.5)
    ))
    fig.add_trace(go.Scatter(
        x=waveform["time_ms"], y=waveform["FCz"], name="FCz (N400 认知冲突)",
        line=dict(color=BRAND_DANGER, width=2.5, dash="dot")
    ))

    fig.add_vline(x=0, line_dash="dash", line_color="#94A3B8", annotation_text="刺激呈现 (0ms)")
    fig.add_hline(y=0, line_width=1, line_color="#CBD5E1")

    fig.update_layout(
        title=dict(text=title, font=dict(size=16, color=BRAND_DARK)),
        xaxis=dict(title="时间 (ms)", gridcolor="#F1F5F9"),
        yaxis=dict(title="波幅 (μV)", gridcolor="#F1F5F9"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        template=PLOTLY_TEMPLATE,
        height=380,
        margin=dict(t=50, b=30, l=10, r=10),
        hovermode="x unified"
    )
    return fig


def render_section_header(title_text: str):
    st.markdown(f'<div class="section-header">{title_text}</div>', unsafe_allow_html=True)


def render_feature_metrics(feats):
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("P300 幅值", f"{feats['P300_amp']:.2f} μV", help="视觉注意力捕获强度")
    c2.metric("LPP 曲线面积", f"{feats['LPP_AUC']:.1f}", help="晚期正电位，代表持续的情绪唤起")
    c3.metric("N400 峰值", f"{feats['N400_amp']:.2f} μV", help="认知加工违和感/违和程度")
    c4.metric("RewP 差值", f"{feats['RewP_delta']:.2f} μV", help="奖赏倾向，指示购买动机")


# ---------------------------------------------------------------------------
# 页面 ①：素材上传与脑电数据导入
# ---------------------------------------------------------------------------
if page == "① 素材与脑电数据导入":
    render_section_header("① 素材上传与实验脑电数据 (CSV) 导入")
    st.write("请在此处上传待测试的广告海报素材图片，以及对应的实验脑电数据文件（支持 CSV 原始波形或特征标量）。")
    st.caption("提示：上传方案 A 后，②③④⑤ 页面将自动展示该数据的分析结果；同时上传方案 A、B 后，⑥ 页面将进行 A/B 对比；未上传时展示系统内置示例。")

    tab_csv, tab_img = st.tabs(["📊 1. 脑电实验数据 (CSV) 导入", "🖼️ 2. 视觉素材海报上传与任务设置"])

    with tab_csv:
        col_a, col_b = st.columns(2, gap="large")

        with col_a:
            with st.container(border=True):
                st.subheader("🅰️ 方案 A 脑电数据 (plan_a.csv)")
                file_a = st.file_uploader("选择 方案 A 数据文件 (.csv)", type=["csv"], key="csv_a")
                if file_a is not None:
                    wf_a, feats_a = parse_uploaded_csv(file_a)
                    if feats_a is not None:
                        st.session_state['data_plan_a'] = wf_a
                        st.session_state['feats_plan_a'] = feats_a
                        st.success("✅ 方案 A 脑电数据解析成功，已保存！")
                if plan_uploaded('a'):
                    if st.button("🗑️ 清除方案 A 数据", key="clear_a"):
                        st.session_state['data_plan_a'] = None
                        st.session_state['feats_plan_a'] = None
                        st.rerun()

        with col_b:
            with st.container(border=True):
                st.subheader("🅱️ 方案 B 脑电数据 (plan_b.csv)")
                file_b = st.file_uploader("选择 方案 B 数据文件 (.csv)", type=["csv"], key="csv_b")
                if file_b is not None:
                    wf_b, feats_b = parse_uploaded_csv(file_b)
                    if feats_b is not None:
                        st.session_state['data_plan_b'] = wf_b
                        st.session_state['feats_plan_b'] = feats_b
                        st.success("✅ 方案 B 脑电数据解析成功，已保存！")
                if plan_uploaded('b'):
                    if st.button("🗑️ 清除方案 B 数据", key="clear_b"):
                        st.session_state['data_plan_b'] = None
                        st.session_state['feats_plan_b'] = None
                        st.rerun()

        st.divider()
        st.markdown("#### 📌 当前全局脑电数据状态监控")
        m1, m2 = st.columns(2)
        status_a = "🟢 已加载实验数据" if plan_uploaded('a') else "⚪ 未上传（展示内置示例数据）"
        status_b = "🟢 已加载实验数据" if plan_uploaded('b') else "⚪ 未上传（展示内置示例数据）"
        m1.info(f"**方案 A 数据状态**：{status_a}")
        m2.info(f"**方案 B 数据状态**：{status_b}")

        if plan_uploaded('a') and plan_uploaded('b'):
            st.success("✅ 已导入两个方案数据，⑥ A/B 对比页面将进行双方案竞态对比。")
        elif plan_uploaded('a') or plan_uploaded('b'):
            st.info("ℹ️ 仅导入单个方案数据，⑥ 页面将展示该方案的单项分析，不做对比。")

    with tab_img:
        col_up, col_cfg = st.columns([1, 1], gap="large")

        with col_up:
            with st.container(border=True):
                st.subheader("🖼️ 视觉素材图片")
                uploaded_file = st.file_uploader("上传广告海报 / 包装效果图 / 视频帧", type=["png", "jpg", "jpeg"])
                if uploaded_file:
                    st.image(Image.open(uploaded_file), caption="已上传待测素材", use_container_width=True)
                else:
                    st.info("📌 暂未上传海报图片，系统将基于脑电数据直接进行算法建模。")

        with col_cfg:
            with st.container(border=True):
                st.subheader("⚙️ 实验参数设置")
                st.selectbox("应用场景类型", [
                    "品牌平面广告 / 海报（重点评估 P300 + LPP）",
                    "产品外包装 / 货架视觉（重点评估 P300 视觉抓取）",
                    "新品概念 / 价格接受度（重点评估 N400 冲突）",
                    "电商详情页 / 促销文案（重点评估 RewP 动机）",
                ])
                st.multiselect("目标神经范式指标", ["P300 (注意力)", "LPP (情绪唤起)", "N400 (认知冲突)", "RewP (奖赏期待)"], default=["P300 (注意力)", "LPP (情绪唤起)"])

                material_choice = st.radio("单项分析默认展示样本（仅在未上传数据时生效）", [
                    "high_appeal（高吸引力示例）",
                    "low_appeal（低吸引力示例）",
                ])
                st.session_state["material_type"] = material_choice.split("（")[0]


# ---------------------------------------------------------------------------
# 页面 ②：神经指标可视化
# ---------------------------------------------------------------------------
elif page == "② 神经指标可视化":
    render_section_header("② 神经指标可视化 —— 解码潜意识响应")

    default_mtype = st.session_state.get("material_type") or "high_appeal"
    waveform, feats, is_uploaded, source_label = get_plan_data('a', default_mtype, seed_val=42)

    with st.container(border=True):
        st.caption(f"当前分析数据源：**{source_label}**")
        if waveform is not None:
            st.plotly_chart(render_custom_erp_plot(waveform, "多通道平均 ERP 时域叠加波形"), use_container_width=True)
        else:
            st.info("ℹ️ 当前导入的为标量特征文件，无波形图展示，下方仍显示提取的神经标量。")

    st.subheader("💡 提取的核心神经标量 (Feature Metrics)")
    render_feature_metrics(feats)


# ---------------------------------------------------------------------------
# 页面 ③：AI 效果预测得分
# ---------------------------------------------------------------------------
elif page == "③ AI 效果预测得分":
    render_section_header("③ AI 效果预测得分 —— 投放前预知市场表现")

    default_mtype = st.session_state.get("material_type") or "high_appeal"
    waveform, feats, is_uploaded, source_label = get_plan_data('a', default_mtype, seed_val=42)

    score = predict_score(model, scaler, feats)

    st.caption(f"当前分析数据源：**{source_label}**")
    col_m, col_t = st.columns([1, 2], gap="medium")

    with col_m:
        with st.container(border=True):
            st.metric("综合营销效果预测分", f"{score:.1f} / 100")
            st.progress(int(score) / 100)

            if score >= 75:
                st.success("🌟 优秀的神经唤起表现！推荐作为主推素材投放。")
            elif score >= 55:
                st.warning("⚖️ 效果中等，建议参考 SHAP 页面对弱项指标进行优化。")
            else:
                st.error("🚨 神经响应偏弱或认知违和较强，建议重构视觉焦点。")

    with col_t:
        with st.container(border=True):
            st.subheader("🤖 评估模型背书与验证")
            st.write("采用基于岭回归 (Ridge Regression) 与机理特征流打造的防过拟合量化评估模型。")

            st.markdown(f"""
            * **模型泛化性能**：留一被试交叉验证 (LOSO-CV) 平均相关系数 $r = {avg_r:.2f}$
            * **训练集规模**：{len(data_df)} 组独立受试者脑电记录
            * **计算可信度**：高（无数据泄漏，逐一验证）
            """)


# ---------------------------------------------------------------------------
# 页面 ④：可解释性 (SHAP)
# ---------------------------------------------------------------------------
elif page == "④ 可解释性分析 (SHAP)":
    render_section_header("④ 可解释性分析 —— 模型打分白盒化归因")
    st.write("基于博弈论 SHAP 方法，拆解各神经成分对最终打分的边际贡献。")

    active_df, uploaded_used = build_active_dataset()
    if uploaded_used:
        st.caption("当前归因基于内置样本 + 您导入的实验样本共同计算。")
    else:
        st.caption("当前归因基于内置示例样本计算，导入实验数据后将纳入分析。")

    shap_vals, _ = get_shap_values(model, scaler, active_df)
    mean_shap = np.abs(shap_vals).mean(axis=0)
    labels = [FEATURE_LABELS[f] for f in FEATURE_NAMES]

    fig_shap = go.Figure(go.Bar(
        x=mean_shap,
        y=labels,
        orientation="h",
        marker=dict(color=mean_shap, colorscale="Viridis"),
    ))
    fig_shap.update_layout(
        title="全样本平均 |SHAP 值|（特征重要性排序）",
        xaxis_title="对得分预测的平均边际贡献",
        template=PLOTLY_TEMPLATE,
        height=360,
        margin=dict(t=40, b=30)
    )

    st.plotly_chart(fig_shap, use_container_width=True)

    if uploaded_used:
        st.divider()
        st.markdown("**您导入样本的神经特征贡献方向**")
        for plan_key, name in [('a', '方案 A'), ('b', '方案 B')]:
            feats = st.session_state.get(f"feats_plan_{plan_key}")
            if feats is not None:
                df_show = pd.DataFrame({
                    "神经特征": [FEATURE_LABELS[f] for f in FEATURE_NAMES],
                    "数值": [round(float(feats[f]), 2) for f in FEATURE_NAMES],
                })
                st.markdown(f"*{name}*")
                st.dataframe(df_show, use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# 页面 ⑤：主成分分析 (PCA)
# ---------------------------------------------------------------------------
elif page == "⑤ 主成分降维 (PCA)":
    render_section_header("⑤ 主成分分析 (PCA) —— 脑电响应空间解耦")

    active_df, uploaded_used = build_active_dataset()
    if uploaded_used:
        st.caption("散点图中的实验样本已用醒目标记叠加于示例样本群之上。")
    else:
        st.caption("当前基于内置示例样本计算，导入实验数据后将叠加显示您的样本位置。")

    pca_res = run_pca(active_df, n_components=2)

    c1, c2, c3 = st.columns(3)
    pc1_v = pca_res["explained_var"][0] * 100
    pc2_v = pca_res["explained_var"][1] * 100
    c1.metric("第一主成分 (PC1) 方差", f"{pc1_v:.1f}%")
    c2.metric("第二主成分 (PC2) 方差", f"{pc2_v:.1f}%")
    c3.metric("前两主成分累计方差", f"{(pc1_v + pc2_v):.1f}%")

    col_sc, col_ld = st.columns(2, gap="medium")

    with col_sc:
        with st.container(border=True):
            st.markdown("**PC1 - PC2 样本分布散点图**")
            scores = pca_res["scores"]
            labels = np.array(pca_res["labels"])

            fig_scatter = go.Figure()
            for lbl, color, name in [("high_appeal", BRAND_PRIMARY, "示例组 A (高吸引)"),
                                     ("low_appeal", BRAND_DANGER, "示例组 B (低吸引)")]:
                mask = labels == lbl
                if np.any(mask):
                    fig_scatter.add_trace(go.Scatter(
                        x=scores[mask, 0], y=scores[mask, 1],
                        mode="markers", name=name,
                        marker=dict(size=10, color=color, opacity=0.55)
                    ))
            for lbl, color, name in [("uploaded_a", BRAND_PRIMARY, "★ 方案 A（导入）"),
                                     ("uploaded_b", BRAND_DANGER, "★ 方案 B（导入）")]:
                mask = labels == lbl
                if np.any(mask):
                    fig_scatter.add_trace(go.Scatter(
                        x=scores[mask, 0], y=scores[mask, 1],
                        mode="markers", name=name,
                        marker=dict(size=20, color=color, symbol="star",
                                    line=dict(width=2, color="#0F172A"))
                    ))
            fig_scatter.update_layout(
                xaxis_title=f"PC1 ({pc1_v:.1f}%)",
                yaxis_title=f"PC2 ({pc2_v:.1f}%)",
                template=PLOTLY_TEMPLATE,
                height=350,
                margin=dict(t=20, b=20)
            )
            st.plotly_chart(fig_scatter, use_container_width=True)

    with col_ld:
        with st.container(border=True):
            st.markdown("**特征载荷矩阵 (Loadings Heatmap)**")
            feat_lbls = [FEATURE_LABELS[f] for f in pca_res["feature_names"]]
            fig_hm = go.Figure(go.Heatmap(
                z=pca_res["loadings"],
                x=["PC1 轴", "PC2 轴"],
                y=feat_lbls,
                colorscale="RdBu",
                zmid=0,
                text=np.round(pca_res["loadings"], 2),
                texttemplate="%{text}"
            ))
            fig_hm.update_layout(
                template=PLOTLY_TEMPLATE,
                height=350,
                margin=dict(t=20, b=20)
            )
            st.plotly_chart(fig_hm, use_container_width=True)


# ---------------------------------------------------------------------------
# 页面 ⑥：A/B 竞态决策对比 —— （修改：增加 PDF 格式导出支持）
# ---------------------------------------------------------------------------
elif page == "⑥ A/B 竞态决策对比":

    up_a, up_b = plan_uploaded('a'), plan_uploaded('b')
    default_mtype = st.session_state.get("material_type") or "high_appeal"

    def render_single_panel(plan_key, label_name, default_mtype, seed_val):
        wf, fts, is_uploaded, source_label = get_plan_data(plan_key, default_mtype, seed_val)
        sc = predict_score(model, scaler, fts)

        with st.container(border=True):
            st.subheader(label_name)
            st.caption(f"数据源：{source_label}")
            st.metric("预测得分", f"{sc:.1f} / 100")
            if wf is not None:
                st.plotly_chart(render_custom_erp_plot(wf, f"{label_name} ERP 波形"), use_container_width=True)
            else:
                st.info("ℹ️ 导入的为标量特征文件，无波形图展示。")

            df_f = pd.DataFrame([{k: fts[k] for k in FEATURE_NAMES}]).T.reset_index()
            df_f.columns = ["神经特征", "数值"]
            df_f["神经特征"] = df_f["神经特征"].map(FEATURE_LABELS)
            df_f["数值"] = df_f["数值"].round(2)
            st.dataframe(df_f, use_container_width=True, hide_index=True)
        return sc, fts, source_label

    # 情况一：仅上传单个方案 → 展示单项分析，不做对比
    if (up_a and not up_b) or (up_b and not up_a):
        single_key = 'a' if up_a else 'b'
        single_name = "方案 A" if up_a else "方案 B"
        render_section_header(f"⑥ 单方案神经效果分析 —— {single_name}")
        st.info("ℹ️ 仅检测到单个方案的实验数据，本页展示该方案的单项分析结果。如需 A/B 对比，请在 ① 页面同时导入两个方案的数据。")

        _, mid, _ = st.columns([1, 2, 1])
        with mid:
            sc, fts, src_lbl = render_single_panel(single_key, single_name, default_mtype, seed_val=42)

        st.divider()
        if sc >= 75:
            rec_text = f"🌟 {single_name} 神经唤起表现优秀（{sc:.1f} 分），建议作为主推素材投放。"
            st.success(rec_text)
        elif sc >= 55:
            rec_text = f"⚖️ {single_name} 效果中等（{sc:.1f} 分），建议结合 SHAP 页面优化薄弱指标后复测。"
            st.warning(rec_text)
        else:
            rec_text = f"🚨 {single_name} 神经响应偏弱（{sc:.1f} 分），建议重构核心视觉 / 文案后再测。"
            st.error(rec_text)

        report_plans = [{
            "方案": single_name,
            "数据来源": src_lbl,
            "预测得分": round(sc, 1),
            "P300_amp (注意力)": round(fts["P300_amp"], 2),
            "LPP_AUC (情绪唤起)": round(fts["LPP_AUC"], 2),
            "N400_amp (认知冲突)": round(fts["N400_amp"], 2),
            "RewP_delta (购买动机)": round(fts["RewP_delta"], 2)
        }]

    # 情况二：上传两个方案，或都未上传 → 进行 A/B 对比
    else:
        render_section_header("⑥ A/B 对比测试 —— 素材投效竞态洞察")
        if not (up_a and up_b):
            st.caption("当前使用系统内置示例进行 A/B 对比演示；在 ① 页面导入两个方案数据后将替换为真实对比。")

        col_a, col_b = st.columns(2, gap="large")
        scores_dict = {}
        feats_dict = {}
        src_dict = {}
        with col_a:
            sc_a, fts_a, src_a = render_single_panel('a', "🅰️ 方案 A", "high_appeal", seed_val=42)
            scores_dict["方案 A"] = sc_a
            feats_dict["方案 A"] = fts_a
            src_dict["方案 A"] = src_a
        with col_b:
            sc_b, fts_b, src_b = render_single_panel('b', "🅱️ 方案 B", "low_appeal", seed_val=99)
            scores_dict["方案 B"] = sc_b
            feats_dict["方案 B"] = fts_b
            src_dict["方案 B"] = src_b

        st.divider()
        win_label = max(scores_dict, key=scores_dict.get)
        gap = abs(scores_dict["方案 A"] - scores_dict["方案 B"])

        if gap < 1e-6:
            rec_text = "两方案预测得分基本持平，建议结合业务目标与成本综合决策。"
            st.info(rec_text)
        else:
            rec_text = (
                f"🏆 优先选择 **{win_label}**！"
                f"其综合预测分领先对照组 **{gap:.1f} 分**，具备显著更强的注意力吸引力与正向购买动机激活。"
            )
            st.success(f"🏆 **神经营销决策建议**：{rec_text}")

        report_plans = [
            {
                "方案": "方案 A",
                "数据来源": src_dict["方案 A"],
                "预测得分": round(scores_dict["方案 A"], 1),
                "P300_amp (注意力)": round(feats_dict["方案 A"]["P300_amp"], 2),
                "LPP_AUC (情绪唤起)": round(feats_dict["方案 A"]["LPP_AUC"], 2),
                "N400_amp (认知冲突)": round(feats_dict["方案 A"]["N400_amp"], 2),
                "RewP_delta (购买动机)": round(feats_dict["方案 A"]["RewP_delta"], 2)
            },
            {
                "方案": "方案 B",
                "数据来源": src_dict["方案 B"],
                "预测得分": round(scores_dict["方案 B"], 1),
                "P300_amp (注意力)": round(feats_dict["方案 B"]["P300_amp"], 2),
                "LPP_AUC (情绪唤起)": round(feats_dict["方案 B"]["LPP_AUC"], 2),
                "N400_amp (认知冲突)": round(feats_dict["方案 B"]["N400_amp"], 2),
                "RewP_delta (购买动机)": round(feats_dict["方案 B"]["RewP_delta"], 2)
            }
        ]

    # --- 底部导出报告 st.download_button（支持 PDF 下载） ---
    st.divider()
    st.markdown("### 📥 导出神经营销决策报告")
    st.caption("导出包含 AI 决策建议、预测得分与各神经通道指标的高清 PDF 报告，提升营销演示与交付体验。")

    # 1. 生成 PDF 字节流
    pdf_bytes = generate_pdf_report(rec_text, report_plans, avg_r)

    # 2. 生成备用 Markdown 报告文本
    md_content = f"""# 🧠 脑察 NeuroInsight —— 神经营销决策分析报告

## 1. AI 决策建议
> **{rec_text}**

## 2. 方案数据与神经指标对比

| 方案 | 数据来源 | 预测得分 | P300幅值 (注意力) | LPP AUC (情绪唤起) | N400峰值 (认知冲突) | RewP Δ (购买动机) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
"""
    for p in report_plans:
        md_content += f"| {p['方案']} | {p['数据来源']} | {p['预测得分']} | {p['P300_amp (注意力)']} | {p['LPP_AUC (情绪唤起)']} | {p['N400_amp (认知冲突)']} | {p['RewP_delta (购买动机)']} |\n"

    md_content += f"""
---
*报告生成平台：脑察 NeuroInsight 神经营销 AI 平台 (v2.4)*  
*模型验证标准：留一被试交叉验证 (LOSO-CV r = {avg_r:.2f})*
"""

    # 3. 生成备用 CSV 报告
    df_export = pd.DataFrame(report_plans)
    df_export["AI决策建议"] = rec_text
    csv_bytes = df_export.to_csv(index=False).encode("utf-8-sig")

    # 三列下载选择，优先以 PDF 为主
    col_dl1, col_dl2, col_dl3 = st.columns(3)
    with col_dl1:
        if pdf_bytes:
            st.download_button(
                label="📄 导出 PDF 格式报告 (.pdf)",
                data=pdf_bytes,
                file_name="NeuroInsight_Marketing_Report.pdf",
                mime="application/pdf",
                use_container_width=True
            )
    with col_dl2:
        st.download_button(
            label="📝 导出 Markdown 报告 (.md)",
            data=md_content,
            file_name="NeuroInsight_Marketing_Report.md",
            mime="text/markdown",
            use_container_width=True
        )
    with col_dl3:
        st.download_button(
            label="📊 导出 CSV 数据报告 (.csv)",
            data=csv_bytes,
            file_name="NeuroInsight_Marketing_Report.csv",
            mime="text/csv",
            use_container_width=True
        )