# 对话问答回避检测与跨场景迁移分析

## 1. 实验范围
本项目按实验报告完成必做内容：
- QEvasion 数据读取、字段/缺失/重复/标签检查；
- EDA：类别分布、问题/回答长度、采访来源样本量；
- TF-IDF + Logistic Regression（unigram 与 unigram+bigram 比较）；
- Sentence Transformer 文本对表示 + Logistic Regression；
- Macro-F1、Accuracy、类别 Precision/Recall/F1、混淆矩阵；
- 预测概率、典型误判样本；
- QNLI 迁移：直接迁移（明确的启发式标签映射）与适配后训练；
- 保存配置、指标、CSV、图表和日志。

## 2. 环境
建议 Windows 10/11 + Python 3.10 或 3.11 + PyCharm。
建议至少 8GB 内存。Sentence Transformer 首次运行需要下载模型，需可访问 Hugging Face。
本项目不要求 CUDA；CPU 可以运行，但编码可能较慢。

## 3. PyCharm 运行步骤
1. 解压项目 ZIP。
2. 打开 PyCharm，选择 File -> Open，打开 `NLP_Evasion_Experiment` 文件夹。
3. 打开 Settings -> Project -> Python Interpreter，创建 Python 3.10/3.11 虚拟环境。
4. 打开 PyCharm 底部 Terminal，确认当前目录是项目根目录。
5. 执行：
   `python -m pip install --upgrade pip`
   `pip install -r requirements.txt`
6. 打开 `main.py`，右键 -> Run 'main'。也可在 Terminal 执行：
   `python main.py`
7. 首次运行会自动下载 QEvasion、QNLI 和 Sentence Transformer 模型。不要中途关闭程序。
8. 完成后检查 `outputs` 文件夹。

Windows 也可双击 `run.bat`，前提是已安装 Python 并完成依赖安装。

## 4. 关键输出文件
### outputs/eda
- `data_quality.json`：原始字段类型、缺失比例、重复样本、空问题/回答。
- `label_mapping.json`：原始标签、映射后的标签和无法映射标签。
- `table1_data_statistics.csv`：表1数据统计。
- `fig1_label_distribution.png`：clarity_label 与 evasion_label 分布。
- `fig2_length_distribution.png`：问题/回答长度分布。
- `fig3_group_counts.png`：采访来源样本量。

### outputs/qevasion
- `table3_overall_performance.csv`：多数类、TF-IDF、Sentence Transformer 总体结果。
- `table4_class_metrics.csv`：最佳预训练表示模型类别级结果。
- `*_metrics.json/csv`：各模型指标。
- `*_confusion_matrix.png`：混淆矩阵。
- `tfidf_predictions.csv`、`sbert_predictions.csv`：gold、prediction、各类概率。
- `*_error_samples.csv`：典型误判候选样本，必须人工阅读并填写误差原因。
- `split_config.json`：训练/验证划分与分组信息。

### outputs/qnli
- `table7_transfer_comparison.csv`：直接迁移与适配后训练比较。
- `direct_transfer_predictions.csv`、`adapted_predictions.csv`：迁移预测。
- `transfer_config.json`：数据规模、评估划分、标签映射及局限说明。

### 其他
- `outputs_old/logs/experiment.log`：完整运行日志。
- `outputs_old/run_summary.json`：总运行时间、环境、随机种子。
- `models/`：训练后的模型文件。

## 5. 标签与迁移说明（报告必须如实写）
QEvasion 的目标是三分类：
- Clear Reply
- Ambivalent Reply
- Clear Non-Reply

程序将原始 clarity_label 映射为上述标准字符串。映射规则和未识别标签保存在 `outputs_old/eda/label_mapping.json`。如果该文件中存在 unmapped_labels，先检查原始数据标签，不能直接忽略。

QNLI 是二分类蕴含判断：
- entailment
- not_entailment

两者不是同一个任务。直接迁移采用预先定义的粗粒度启发式映射：
- Clear Reply -> entailment
- Ambivalent Reply / Clear Non-Reply -> not_entailment

这个映射只是为了测试统一文本对编码/分类接口跨任务使用的可行性，语义并不完全等价。报告中必须说明该局限。适配后训练是在 QNLI 上重新训练 TF-IDF+LR。

## 6. 表格填写
- 表1：`outputs_old/eda/table1_data_statistics.csv`。
- 表2：结合 `qevasion_tfidf_comparison.csv`、`qevasion_sbert_config.json`、`transfer_config.json`；向量长度从 sbert config 的 embedding_dimension 读取。
- 表3：`outputs_old/qevasion/table3_overall_performance.csv`。
- 表4：`outputs_old/qevasion/table4_class_metrics.csv`。
- 表5：从 `sbert_error_samples.csv` 选 5 条有代表性的错误，人工阅读原问题/回答后填写摘要、真实标签、预测标签、错误原因。不要把自动生成的通用提示当作人工分析。
- 表7：`outputs_old/qnli/table7_transfer_comparison.csv`。

## 7. 图表与截图
报告图1建议使用 `fig1_label_distribution.png`；
图2建议使用 `fig2_length_distribution.png`；
图3使用 PyCharm 运行完成后的控制台截图，或混淆矩阵图。每图标题和解释应不少于50字。
截图应真实来自你的电脑运行结果。

## 8. 重要注意
- 官方测试集仅用于最终评估，不用于调参。
- QNLI 测试集在不同数据集版本中可能没有公开标签；程序会检查，若无标签则使用有标签 validation 作为评估集，并在 transfer_config.json 标明。
- `MAX_QNLI_TRAIN=20000` 是为了控制普通电脑运行时间的固定抽样设置；若修改，报告中必须同步说明。
- Sentence Transformer 模型首次下载可能耗时较长。
- 代码中的错误类型候选说明不是自动完成的语义归因；表5必须由学生人工复核。
