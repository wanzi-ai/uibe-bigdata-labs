
# uibe-bigdata-labs__pycache__/
*.py[cod]
*.log
*_log.txt
.ipynb_checkpoints/
学生包/
student_package/
*.zip
*.npy

# 大数据与人工智能 · 五次实验代码仓库

对外经济贸易大学《大数据与人工智能》课程期末综合报告配套代码仓库。
统一存放五次课堂实验的算法实现、特征工程、验证脚本与提交文件生成代码。

本仓库与实验报告 `大数据与人工智能五次实验报告模板.docx` 配套使用：报告第一章至第五章分别对应
`01_` ~ `05_` 五个目录，每章的"算法设计""实验结果""版本改进"均可在本目录找到可复现代码。

## 目录结构

```
.
├── 01_百炼成钢/          连续工业过程双目标预测（产出量 + 作业时长）
│   ├── build_final.py     多版本建模 + 时间顺序验证主流程
│   ├── make_submission.py 生成测试集提交文件
│   └── report_metrics.py  按 WMAPE/MAE 复算各版本指标
├── 02_针知灼见/          针刺深度测量（关键点定位 + 尺度换算）
│   ├── explore.py / locate.py / montage.py / montage2.py / zoom_calib.py
│   ├── detect_check.py / test_detect_check.py / diagnose.py / traj_check.py
│   ├── extract_features.py / extract_v2.py / extract_v3.py
│   ├── train_models.py / train_v2.py / subset_eval.py
│   ├── final_select.py / final_combo.py / final_v3.py
│   └── make_submission.py / sanity.py
├── 03_股市浮沉/          9 日 OHLC → 第 10 日高低价
│   ├── _common.py         公共工具与指标（MAE/MAPE/PICP）
│   └── final_model.py     最终模型训练与预测
├── 04_长尾疑云/          32×32 图像 10 类长尾分类（Macro-F1）
│   ├── baseline_cv.py     经典基线交叉验证
│   ├── classical_aug_cv.py 传统增强 + CV
│   ├── deep_pipeline.py   深度特征提取流水线
│   ├── improve.py         集成 + TTA + 伪标签改进
│   ├── lr_tta.py          LR + TTA 版本
│   ├── make_submission_classical.py 提交生成
│   └── _inspect_data.py   数据探查
└── 05_油温时序/          168×6 调度计划 → 未来 96 小时油温
    ├── _explore.py / _diag.py
    ├── _feat.py / _feat2.py           特征构造
    ├── _baseline.py                   基线
    ├── _physics.py / _physfit.py / _physlin.py / _fir.py  物理机理模型
    ├── _global.py / _global2.py       全局模型
    ├── _final.py / _final_global.py   最终版本与提交
    └── _val2.py / _val3.py            验证
```

## 运行环境

- Python 3.10 / 3.11（部分脚本使用 Python 3.13）
- 主要依赖：`numpy`, `pandas`, `scikit-learn`, `scipy`, `lightgbm`, `Pillow`, `openpyxl`
- 深度学习相关脚本使用 `onnxruntime`（第四章）
- 各实验数据包由课程发放，按需放在对应脚本内的相对路径下（脚本中的 `学生包` / `student_package` 等目录）

## 说明

- 代码中以 `_` 开头的文件多为实验过程中的算法模块或版本脚本（如 `_feat2.py` 为特征构造模块），并非临时文件。
- 报告中的定量结果均由本仓库代码实际运行得到；随机种子、划分方式与评价指标详见报告对应章节。
- 本仓库为课程作业用途，公开以供查验。

numpy
pandas
scipy
scikit-learn
lightgbm
Pillow
openpyxl
onnxruntime
