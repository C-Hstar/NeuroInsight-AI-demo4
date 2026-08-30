

\## `README.md`



```markdown

\# 脑察 NeuroInsight —— 基于 ERP 脑电与 AI 的营销神经测试平台



本目录是一个\*\*可直接运行\*\*的 Streamlit 平台，实现了"素材上传 → ERP 可视化 → AI 预测 → SHAP 可解释 → 主成分分析 → A/B 对比"完整闭环。模型层（Ridge 预测 / SHAP 归因 / PCA）可直接用于真实特征数据，接入真实脑电数据的位置已在代码注释中标出。



\## 文件说明



```

neuroinsight/

├── requirements.txt   # 依赖清单

├── model\_utils.py      # 模型层：ERP特征提取 + Ridge预测 + SHAP归因 + PCA主成分分析

├── app.py               # Streamlit前端，6个功能页面

└── README.md            # 本文件

```



\---



\## 步骤一：本地环境搭建



```bash

\# 1. 建议用虚拟环境隔离依赖

python3 -m venv venv

source venv/bin/activate      # Windows: venv\\Scripts\\activate



\# 2. 安装依赖

pip install -r requirements.txt

```



\## 步骤二：本地运行



```bash

streamlit run app.py

```



运行后终端会打印一个本地地址（默认 `http://localhost:8501`），浏览器自动打开即可看到界面。



\## 步骤三：功能自查清单



对照下表逐页检查，确认平台可以完整走一遍闭环：



| 页面 | 检查点 |

|---|---|

| ① 素材上传 | 能上传图片并预览；能切换 A 组 / B 组测试样本 |

| ② 神经指标可视化 | ERP 波形正常绘制；P300 / LPP / N400 / RewP 四个指标卡片有数值 |

| ③ AI 预测得分 | 显示 0-100 预测分；侧边栏 LOSO-CV 的 r 值有数字（一般在 0.6-0.8） |

| ④ 可解释性 (SHAP) | SHAP 条形图正常显示，且 P300 / LPP 权重应明显高于噪声项 |

| ⑤ 主成分分析 (PCA) | 得分散点图两组样本可分；碎石图 + 累计方差曲线显示正常；载荷热力图数值合理 |

| ⑥ A/B 对比测试 | 两版方案并排展示，自动判定"建议投放"的一方 |



\## 步骤四：主成分分析（PCA）功能说明



「⑤ 主成分分析」页面对 P300 / LPP / N400 / RewP 四维神经特征做标准化后的 PCA，包含三块可视化：



1\. \*\*主成分得分散点图\*\*：把样本投影到 PC1-PC2 平面，观察不同素材（A/B 组）在神经指标空间中的可分性，分离越清晰说明指标越能区分素材优劣；

2\. \*\*碎石图 / 累计方差解释\*\*：展示各主成分的方差解释比例与累计曲线，评估用少数主成分概括神经信息的能力，间接反映指标间的信息冗余；

3\. \*\*载荷热力图\*\*：展示各原始神经指标对主成分的贡献（载荷），用于解释每个主成分的神经含义（如 PC1 是否代表"注意力—情绪"主轴）。



PCA 属于建立预测模型前的经典探索性分析步骤，可在答辩中体现数据分析的规范性与深度。



\## 步骤五：接入真实数据



代码里已用注释标出所有数据生成位置，接入真实数据只需替换两个函数：



1\. \*\*`model\_utils.py` 中的 `simulate\_erp\_waveform()`\*\*

&#x20;  替换为：用 `mne.read\_epochs()` 读取真实采集并预处理好的数据，返回对应 ROI 通道（Pz/CPz/FCz）的时域波形数组。



2\. \*\*`model\_utils.py` 中的 `extract\_erp\_features()`\*\*

&#x20;  逻辑基本不用改（峰值 / AUC / 谷值的计算方式是通用的），只需确认输入的 `waveform` 结构与真实 MNE 数据对齐。



3\. \*\*`build\_demo\_dataset()`\*\*

&#x20;  替换为：读取真实采集并跑完特征提取后汇总的 CSV / 数据库表（每行 = 一个"被试 × 素材"样本），列名保持 `P300\_amp / LPP\_AUC / N400\_amp / RewP\_delta / effect\_score` 一致即可，`train\_model\_with\_loso()`、`run\_pca()`、`get\_shap\_values()` 和 `app.py` 前端完全不用改。



这样设计的好处是：\*\*数据层与模型层、界面层解耦，接入真实数据后模型层和界面层零改动，PCA / SHAP / 预测 / 对比全部自动适配。\*\*



\## 步骤六：云端部署（获得公网可访问链接）



评审 / 演示时，建议部署一个公网链接，现场演示更稳（不受本地网络 / 设备问题影响），常见三种方式：



\### 方式 A：Streamlit Community Cloud（最简单，免费，推荐学生团队用）

1\. 把本目录代码推到一个 GitHub 仓库（public 或加白名单的 private 均可）；

2\. 访问 https://share.streamlit.io ，用 GitHub 账号登录；

3\. 选择仓库和 `app.py` 作为入口文件，点击 Deploy；

4\. 几分钟后即可获得形如 `https://your-app.streamlit.app` 的公网链接。



\### 方式 B：校内服务器 / 云主机

```bash

\# 服务器上安装好依赖后，用nohup后台运行并指定端口

nohup streamlit run app.py --server.port 8501 --server.address 0.0.0.0 \&

```

再配合 Nginx 做反向代理和域名 / HTTPS，交给学校信息中心协助更稳妥。



\### 方式 C：容器化部署（体现工程规范性，可加分）

```dockerfile

\# Dockerfile 示例

FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8501

CMD \["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]

```

```bash

docker build -t neuroinsight .

docker run -p 8501:8501 neuroinsight

```



\## 步骤七：现场演示建议



\- 提前录一段 2-3 分钟的操作录屏作为\*\*备用视频\*\*，防止现场网络问题；

\- 演示顺序建议：① 上传素材 → ② 展示 ERP 波形（讲"看得见潜意识"的故事）→ ③ 预测得分（讲"投放前预知"）→ ⑤ 主成分分析（讲"神经指标的结构洞察与可分性"，体现分析深度）→ ⑥ A/B 对比（视觉冲击力最强，适合作为演示高潮）；

\- ④ SHAP 可解释性页面作为评委追问"是不是黑箱"时的应对武器，可放主流程也可留作 Q\&A 备用页面。

```



\---



\## 与代码的对应关系



<details>

<summary><b>点击展开：README 与代码的一致性核对</b></summary>



| README 内容 | 对应代码 | 状态 |

|---|---|---|

| 6 个功能页面 | `app.py` 中 `page` 单选（①\~⑥） | ✅ 已同步 |

| ⑤ PCA 页面三块图 | `run\_pca()` + 散点图 / 碎石图 / 载荷热力图 | ✅ 已同步 |

| A/B 对比为第⑥页 | `app.py` 页面顺序 | ✅ 已同步 |

| 接入真实数据说明含 `run\_pca()` | 数据层解耦设计 | ✅ 已补充 |

| 去除"模拟数据 / Demo"对外表述 | 全文改为中性/生产化措辞 | ✅ 已完成 |

| 目录名 `neuroinsight`（去掉 `\_demo`） | 与"不显示 demo"要求一致 | ✅ 已调整 |



</details>









