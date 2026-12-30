# -*- coding: utf-8 -*-
"""
NLP实验：对话问答回避检测与跨场景迁移分析
必做内容：EDA、TF-IDF+LR、Sentence Transformer表示+LR、评价、错误分析、QNLI迁移。
"""
import os, sys, json, random, time, logging, platform
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from datasets import load_dataset
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             classification_report, confusion_matrix, f1_score)
from sklearn.dummy import DummyClassifier
import joblib

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
EDA = OUT / "eda"
QE = OUT / "qevasion"
QN = OUT / "qnli"
MODELS = ROOT / "models"
for p in [OUT, EDA, QE, QN, MODELS, OUT / "logs"]:
    p.mkdir(parents=True, exist_ok=True)

SEED = 42
MAX_QNLI_TRAIN = 20000  # 为普通电脑控制运行时间；可调大
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LABELS = ["Clear Reply", "Ambivalent Reply", "Clear Non-Reply"]

random.seed(SEED)
np.random.seed(SEED)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler(OUT / "logs" / "experiment.log", encoding="utf-8"),
        logging.StreamHandler(sys.stdout)
    ]
)
log = logging.getLogger("experiment")

def save_json(obj, path):
    def convert(x):
        if isinstance(x, (np.integer,)): return int(x)
        if isinstance(x, (np.floating,)): return float(x)
        if isinstance(x, (np.ndarray,)): return x.tolist()
        if isinstance(x, Path): return str(x)
        return str(x)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=convert)

def normalize_text(x):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return ""
    return " ".join(str(x).replace("\n", " ").replace("\r", " ").split())

def group_split(df, group_col, test_size=0.2):
    """优先按采访来源分组，避免同源采访同时进入训练和验证。"""
    groups = df[group_col].fillna("").astype(str)
    groups = groups.where(groups.str.strip() != "", "missing_group_" + df.index.astype(str))
    if groups.nunique() >= 2:
        splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=SEED)
        tr, va = next(splitter.split(df, df["label"], groups))
        return df.iloc[tr].copy(), df.iloc[va].copy(), group_col
    tr, va = train_test_split(df, test_size=test_size, random_state=SEED,
                              stratify=df["label"])
    return tr.copy(), va.copy(), "stratified_random_fallback"

def map_clarity_label(value):
    """兼容数据集中的字符串标签及常见大小写/空格变化。"""
    if value is None:
        return None
    s = str(value).strip().lower().replace("_", " ").replace("-", " ")
    aliases = {
        "clear reply": "Clear Reply",

        # 兼容数据集中的原始 Ambivalent 标签
        "ambivalent": "Ambivalent Reply",
        "ambivalent reply": "Ambivalent Reply",

        "clear non reply": "Clear Non-Reply",
        "clear nonreply": "Clear Non-Reply",
        "non reply": "Clear Non-Reply",
    }
    return aliases.get(s)

def prepare_qevasion():
    log.info("下载/读取 QEvasion 数据集……")
    ds = load_dataset("ailsntua/QEvasion")
    save_json({"dataset": "ailsntua/QEvasion", "loaded_at": time.strftime("%Y-%m-%d %H:%M:%S"),
               "splits": {k: len(v) for k, v in ds.items()},
               "features": {k: str(v.features) for k, v in ds.items()}},
              OUT / "qevasion_dataset_info.json")
    train = ds["train"].to_pandas()
    test = ds["test"].to_pandas()
    required = ["question", "interview_answer", "clarity_label"]
    for col in required:
        if col not in train.columns or col not in test.columns:
            raise ValueError(f"数据集缺少必需字段 {col}。当前字段：{list(train.columns)}")
    keep = [c for c in ["question", "interview_answer", "clarity_label",
                         "evasion_label", "president", "title", "date", "url"] if c in train.columns]
    train, test = train[keep].copy(), test[keep].copy()

    # 保留原始数据质量统计；不在检查前删除数据
    quality = {}
    for split_name, df in [("train", train), ("test", test)]:
        quality[split_name] = {
            "rows": len(df),
            "columns": list(df.columns),
            "dtypes": {c: str(t) for c, t in df.dtypes.items()},
            "missing_ratio": {c: float(df[c].isna().mean()) for c in df.columns},
            "duplicate_rows": int(df.duplicated().sum()),
            "empty_question": int(df["question"].fillna("").astype(str).str.strip().eq("").sum()),
            "empty_answer": int(df["interview_answer"].fillna("").astype(str).str.strip().eq("").sum()),
            "missing_required_rows": int(
                df[["question", "interview_answer", "clarity_label"]]
                .isna().any(axis=1).sum()
            ),
            "empty_required_text_rows": int((
                    df["question"].fillna("").astype(str).str.strip().eq("") |
                    df["interview_answer"].fillna("").astype(str).str.strip().eq("")
            ).sum()),
            "invalid_required_rows": int((
                     df[["question", "interview_answer", "clarity_label"]]
                     .isna().any(axis=1) |
                     df["question"].fillna("").astype(str).str.strip().eq("") |
                     df["interview_answer"].fillna("").astype(str).str.strip().eq("")
            ).sum())
        }
    save_json(quality, EDA / "data_quality.json")

    for df in [train, test]:
        df["text_a"] = df["question"].map(normalize_text)
        df["text_b"] = df["interview_answer"].map(normalize_text)
        df["label"] = df["clarity_label"].map(map_clarity_label)
        df["text"] = " [SEP] ".join([""]) if False else df["text_a"] + " [SEP] " + df["text_b"]
        df["question_length"] = df["text_a"].str.split().str.len()
        df["answer_length"] = df["text_b"].str.split().str.len()

    # 未知标签和空文本不静默处理，单独记录后排除无法监督训练的行
    unknown = sorted(set(train["clarity_label"].dropna().astype(str)) -
                     set(train["clarity_label"].dropna().astype(str)[train["clarity_label"].map(map_clarity_label).notna()]))
    save_json({"raw_train_labels": train["clarity_label"].value_counts(dropna=False).to_dict(),
               "raw_test_labels": test["clarity_label"].value_counts(dropna=False).to_dict(),
               "unmapped_labels": unknown,
               "mapped_train_labels": train["label"].value_counts(dropna=False).to_dict(),
               "mapped_test_labels": test["label"].value_counts(dropna=False).to_dict()},
              EDA / "label_mapping.json")
    train = train[train["label"].isin(LABELS) & train["text_a"].str.len().gt(0) &
                  train["text_b"].str.len().gt(0)].copy()
    test = test[test["label"].isin(LABELS) & test["text_a"].str.len().gt(0) &
                test["text_b"].str.len().gt(0)].copy()
    if train["label"].nunique() < 2:
        raise ValueError("有效训练数据的 clarity_label 少于两个类别，请检查 label_mapping.json。")
    return train.reset_index(drop=True), test.reset_index(drop=True), quality

def plot_eda(train, test, quality):
    # 类别分布
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.countplot(data=train, x="label", order=LABELS, ax=axes[0])
    axes[0].set_title("QEvasion train clarity_label")
    axes[0].tick_params(axis="x", rotation=25)
    sns.countplot(data=train, x="evasion_label", ax=axes[1],
                  order=train["evasion_label"].value_counts().index if "evasion_label" in train else None)
    axes[1].set_title("QEvasion train evasion_label")
    axes[1].tick_params(axis="x", rotation=65)
    plt.tight_layout()
    plt.savefig(EDA / "fig1_label_distribution.png", dpi=180)
    plt.close()

    # 问题与回答长度分布
    long = pd.concat([
        train[["label", "question_length", "answer_length"]].assign(split="train"),
        test[["label", "question_length", "answer_length"]].assign(split="test")
    ], ignore_index=True)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.histplot(data=long, x="question_length", hue="label", bins=35,
                 element="step", stat="density", common_norm=False, ax=axes[0])
    axes[0].set_title("Question length by clarity label")
    sns.histplot(data=long, x="answer_length", hue="label", bins=35,
                 element="step", stat="density", common_norm=False, ax=axes[1])
    axes[1].set_title("Answer length by clarity label")
    plt.tight_layout()
    plt.savefig(EDA / "fig2_length_distribution.png", dpi=180)
    plt.close()

    # 来源样本量
    col = "president" if "president" in train and train["president"].notna().any() else "title"
    if col in train:
        counts = train[col].fillna("Unknown").value_counts().head(20)
        plt.figure(figsize=(11, 6))
        sns.barplot(x=counts.values, y=counts.index)
        plt.title(f"Top 20 interview groups by {col}")
        plt.xlabel("Number of samples")
        plt.tight_layout()
        plt.savefig(EDA / "fig3_group_counts.png", dpi=180)
        plt.close()

    # 表1：先记录 QEvasion 的 train 和 test
    rows = []

    for name, df in [("train", train), ("test", test)]:
        rows.append({
            "split": name,
            "samples": len(df),
            "missing_samples_before_filter": quality[name]["invalid_required_rows"],
            "mean_question_length_words": df["question_length"].mean(),
            "mean_answer_length_words": df["answer_length"].mean()
        })

    pd.DataFrame(rows).to_csv(
        EDA / "table1_data_statistics.csv",
        index=False,
        encoding="utf-8-sig"
    )

def metrics_for(y_true, y_pred, labels):
    p, r, f, s = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0)
    report = classification_report(y_true, y_pred, labels=labels,
                                   target_names=labels, output_dict=True, zero_division=0)
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_precision": precision_recall_fscore_support(y_true, y_pred, labels=labels,
                                      average="macro", zero_division=0)[0],
        "macro_recall": precision_recall_fscore_support(y_true, y_pred, labels=labels,
                                      average="macro", zero_division=0)[1],
        "macro_f1": f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0),
        "per_class": report
    }

def save_evaluation(name, y_true, y_pred, labels, output_dir):
    m = metrics_for(y_true, y_pred, labels)
    save_json(m, output_dir / f"{name}_metrics.json")
    pd.DataFrame([{"model": name, "accuracy": m["accuracy"],
                   "macro_precision": m["macro_precision"], "macro_recall": m["macro_recall"],
                   "macro_f1": m["macro_f1"]}]).to_csv(
                       output_dir / f"{name}_metrics.csv", index=False, encoding="utf-8-sig")
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    plt.figure(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=labels, yticklabels=labels)
    plt.xlabel("Predicted label"); plt.ylabel("True label")
    plt.title(f"Confusion matrix: {name}")
    plt.tight_layout()
    plt.savefig(output_dir / f"{name}_confusion_matrix.png", dpi=180)
    plt.close()
    return m

def tfidf_experiment(train, val, test, outdir, labels, prefix="tfidf"):
    candidates = [
        ("unigram", (1, 1)),
        ("unigram_bigram", (1, 2))
    ]
    results = []
    fitted = {}
    for suffix, ngram in candidates:
        model = Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=ngram, max_features=100000,
                                      min_df=2, sublinear_tf=True)),
            ("clf", LogisticRegression(max_iter=1500, class_weight="balanced",
                                       random_state=SEED, C=2.0))
        ])
        start = time.time()
        model.fit(train["text"], train["label"])
        pred_val = model.predict(val["text"])
        score = f1_score(val["label"], pred_val, labels=labels, average="macro", zero_division=0)
        elapsed = time.time() - start
        results.append({"variant": suffix, "ngram_range": str(ngram),
                        "validation_macro_f1": score, "fit_seconds": elapsed,
                        "class_weight": "balanced", "max_features": 100000, "C": 2.0})
        fitted[suffix] = model
        log.info("%s %s validation Macro-F1=%.4f (%.1fs)", prefix, suffix, score, elapsed)
    pd.DataFrame(results).to_csv(outdir / f"{prefix}_comparison.csv", index=False, encoding="utf-8-sig")
    best_name = max(results, key=lambda x: x["validation_macro_f1"])["variant"]
    best = fitted[best_name]
    save_json({
        "representation": "TF-IDF",
        "vocabulary_dimension": len(best.named_steps["tfidf"].vocabulary_),
        "best_ngram_variant": best_name,
        "ngram_range": list(best.named_steps["tfidf"].ngram_range),
        "max_features": 100000,
        "min_df": 2,
        "classifier": "LogisticRegression",
        "C": 2.0,
        "max_iter": 1500,
        "class_weight": "balanced",
        "random_seed": SEED
    }, outdir / f"{prefix}_config.json")
    pred_test = best.predict(test["text"])
    probs = best.predict_proba(test["text"])
    save_evaluation(prefix + "_" + best_name, test["label"], pred_test, labels, outdir)
    joblib.dump(best, MODELS / f"{prefix}_best.joblib")
    return best, pred_test, probs, best_name, results

def get_embeddings(texts, batch_size=32):
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(EMBEDDING_MODEL)
    vectors = model.encode(list(texts), batch_size=batch_size, show_progress_bar=True,
                           convert_to_numpy=True, normalize_embeddings=True)
    return vectors

def embedding_experiment(train, val, test, outdir, labels, prefix="sbert"):
    log.info("加载 Sentence Transformer：%s", EMBEDDING_MODEL)
    from sentence_transformers import SentenceTransformer
    st_model = SentenceTransformer(EMBEDDING_MODEL)
    actual_max_length = int(st_model.max_seq_length)
    start = time.time()
    x_train = get_embeddings(train["text"].tolist())
    x_val = get_embeddings(val["text"].tolist())
    x_test = get_embeddings(test["text"].tolist())
    clf = LogisticRegression(max_iter=2000, class_weight="balanced",
                             C=1.0, random_state=SEED)
    clf.fit(x_train, train["label"])
    val_pred = clf.predict(x_val)
    val_f1 = f1_score(val["label"], val_pred, labels=labels, average="macro", zero_division=0)
    pred = clf.predict(x_test)
    probs = clf.predict_proba(x_test)
    elapsed = time.time() - start
    m = save_evaluation(prefix, test["label"], pred, labels, outdir)
    save_json({"embedding_model": EMBEDDING_MODEL, "embedding_dimension": int(x_train.shape[1]),
               "max_text_length": actual_max_length,
               "classifier": "LogisticRegression", "C": 1.0, "class_weight": "balanced",
               "validation_macro_f1": val_f1, "test_seconds_including_encoding": elapsed},
              outdir / f"{prefix}_config.json")
    joblib.dump(clf, MODELS / f"{prefix}_classifier.joblib")
    np.savez_compressed(MODELS / f"{prefix}_test_embeddings.npz", x_test=x_test)
    return clf, pred, probs, val_f1, x_train.shape[1], elapsed

def save_predictions(df, pred, probs, classes, path):
    result = df.copy()
    result["gold"] = result["label"]
    result["prediction"] = pred
    for i, c in enumerate(classes):
        safe = c.lower().replace(" ", "_").replace("-", "_")
        result[f"prob_{safe}"] = probs[:, i]
    result.to_csv(path, index=False, encoding="utf-8-sig")

def error_analysis(df, pred, path, n=30):
    bad = df.copy()
    bad["prediction"] = pred
    bad = bad[bad["label"] != bad["prediction"]].copy()
    bad["question_summary"] = bad["text_a"].str.slice(0, 220)
    bad["answer_summary"] = bad["text_b"].str.slice(0, 350)
    bad["error_type_reason"] = bad.apply(
        lambda r: "需人工结合问答语义判断；可检查部分回答、主题转移、隐式回答、长而空泛或标签边界",
        axis=1)
    cols = [c for c in ["question_summary", "answer_summary", "label", "prediction",
                         "evasion_label", "president", "title", "error_type_reason"] if c in bad]
    bad[cols].head(n).to_csv(path, index=False, encoding="utf-8-sig")

def majority_baseline(train, test, outdir, labels):
    dummy = DummyClassifier(strategy="most_frequent")
    dummy.fit(np.zeros((len(train), 1)), train["label"])
    pred = dummy.predict(np.zeros((len(test), 1)))
    save_evaluation("majority_baseline", test["label"], pred, labels, outdir)
    return pred

def run_qevasion():
    train, test, quality = prepare_qevasion()
    plot_eda(train, test, quality)
    group_col = "url" if "url" in train and train["url"].notna().any() else (
        "title" if "title" in train else "president")
    tr, val, split_method = group_split(train, group_col)
    save_json({"seed": SEED, "train_rows_after_cleaning": len(tr),
               "validation_rows": len(val), "official_test_rows": len(test),
               "group_split_column": split_method,
               "group_overlap_train_validation": int(len(set(tr[group_col].dropna()) &
                                                          set(val[group_col].dropna()))) if group_col in tr else None},
              QE / "split_config.json")
    majority_baseline(tr, test, QE, LABELS)
    tf_model, tf_pred, tf_prob, tf_variant, tf_results = tfidf_experiment(
        tr, val, test, QE, LABELS, "qevasion_tfidf")
    save_predictions(test, tf_pred, tf_prob, tf_model.classes_, QE / "tfidf_predictions.csv")
    error_analysis(test, tf_pred, QE / "tfidf_error_samples.csv")

    sb_model, sb_pred, sb_prob, sb_val_f1, dim, elapsed = embedding_experiment(
        tr, val, test, QE, LABELS, "qevasion_sbert")
    save_predictions(test, sb_pred, sb_prob, sb_model.classes_, QE / "sbert_predictions.csv")
    error_analysis(test, sb_pred, QE / "sbert_error_samples.csv")

    summary = []
    for nm in ["majority_baseline", "qevasion_tfidf_" + tf_variant, "qevasion_sbert"]:
        with open(QE / f"{nm}_metrics.json", encoding="utf-8") as f:
            m = json.load(f)
        summary.append({"model": nm, "accuracy": m["accuracy"],
                        "macro_precision": m["macro_precision"],
                        "macro_recall": m["macro_recall"], "macro_f1": m["macro_f1"]})
    pd.DataFrame(summary).to_csv(QE / "table3_overall_performance.csv", index=False, encoding="utf-8-sig")

    # 根据验证集 Macro-F1 选择最佳模型，避免使用测试集选模型
    tf_best_result = max(
        tf_results,
        key=lambda x: x["validation_macro_f1"]
    )

    if tf_best_result["validation_macro_f1"] >= sb_val_f1:
        best_name = "qevasion_tfidf_" + tf_variant
        best_validation_f1 = tf_best_result["validation_macro_f1"]
    else:
        best_name = "qevasion_sbert"
        best_validation_f1 = sb_val_f1

    log.info("表4使用的验证集最佳模型：%s，validation Macro-F1=%.4f",
             best_name, best_validation_f1)

    with open(QE / f"{best_name}_metrics.json", encoding="utf-8") as f:
        best_metrics = json.load(f)

    class_rows = []

    for label in LABELS:
        d = best_metrics["per_class"][label]

        class_rows.append({
            "class": label,
            "support": d["support"],
            "precision": d["precision"],
            "recall": d["recall"],
            "f1": d["f1-score"]
        })

    d = best_metrics["per_class"]["macro avg"]

    class_rows.append({
        "class": "Macro Average",
        "support": d["support"],
        "precision": d["precision"],
        "recall": d["recall"],
        "f1": d["f1-score"]
    })

    pd.DataFrame(class_rows).to_csv(
        QE / "table4_class_metrics.csv",
        index=False,
        encoding="utf-8-sig"
    )

    return train, test, sb_model, tf_model

def prepare_qnli():
    log.info("下载/读取 QNLI……")

    ds = load_dataset("nyu-mll/glue", "qnli")

    train = ds["train"].to_pandas()
    val = ds["validation"].to_pandas()
    test = ds["test"].to_pandas()

    # QNLI 官方 test 在部分版本可能没有标签；
    # 若没有则用 validation 作为有标签评估集
    if "label" not in test or (test["label"] < 0).all():
        test = val.copy()
        eval_split_name = "validation（官方 test 无公开标签）"
    else:
        eval_split_name = "test"

    # 控制训练数据量
    if len(train) > MAX_QNLI_TRAIN:
        train = train.sample(MAX_QNLI_TRAIN, random_state=SEED)

    # 保存清洗前的数据，用于统计缺失样本
    raw_train = train.copy()
    raw_test = test.copy()

    # 文本处理
    for df in [train, test]:
        df["text_a"] = df["question"].map(normalize_text)
        df["text_b"] = df["sentence"].map(normalize_text)
        df["text"] = df["text_a"] + " [SEP] " + df["text_b"]
        df["label"] = df["label"].map({
            0: "entailment",
            1: "not_entailment"
        })

    # 过滤无效数据
    train = train[
        train.label.notna() &
        train.text_a.str.len().gt(0) &
        train.text_b.str.len().gt(0)
    ].copy()

    test = test[
        test.label.notna() &
        test.text_a.str.len().gt(0) &
        test.text_b.str.len().gt(0)
    ].copy()

    # 统计原始数据中缺失或空文本的样本行数
    def count_invalid_rows(df):
        invalid = (
            df["question"].isna() |
            df["sentence"].isna() |
            df["question"].fillna("").astype(str).str.strip().eq("") |
            df["sentence"].fillna("").astype(str).str.strip().eq("")
        )
        return int(invalid.sum())

    # 生成 QNLI 的表1数据
    qnli_statistics = []

    for split_name, raw_df, clean_df in [
        ("迁移数据-train", raw_train, train),
        ("迁移数据-validation（评估集）" if "validation" in eval_split_name else "迁移数据-test", raw_test, test)
    ]:
        qnli_statistics.append({
            "split": split_name,
            "samples": len(clean_df),
            "missing_samples_before_filter": count_invalid_rows(raw_df),
            "mean_question_length_words": clean_df["text_a"].str.split().str.len().mean(),
            "mean_answer_length_words": clean_df["text_b"].str.split().str.len().mean()
        })

    return (
        train.reset_index(drop=True),
        test.reset_index(drop=True),
        eval_split_name,
        qnli_statistics
    )

def run_transfer(qe_sbert_model):
    train, test, eval_split, qnli_statistics = prepare_qnli()
    labels = ["entailment", "not_entailment"]
    tr, val = train_test_split(train, test_size=0.15, random_state=SEED, stratify=train["label"])
    # QNLI 适配后训练：TF-IDF+LR，与原任务使用同一接口
    tf_model, tf_pred, tf_prob, variant, _ = tfidf_experiment(
        tr, val, test, QN, labels, "qnli_adapted_tfidf")
    save_predictions(test, tf_pred, tf_prob, tf_model.classes_, QN / "adapted_predictions.csv")

    # 直接迁移：用QEvasion的Sentence Transformer分类器对QNLI编码；
    # 映射规则预先声明：Clear Reply -> entailment；其余两类 -> not_entailment。
    qnli_vec = get_embeddings(test["text"].tolist())
    qe_pred = qe_sbert_model.predict(qnli_vec)
    direct_pred = np.where(qe_pred == "Clear Reply", "entailment", "not_entailment")
    # direct-transfer类别概率不是QNLI校准概率，因此仅输出转换标签，不伪造概率

    # QNLI 多数类基线：始终预测训练集中数量最多的类别
    majority_label = tr["label"].value_counts().idxmax()

    majority_pred = np.array(
        [majority_label] * len(test)
    )

    majority_metrics = save_evaluation(
        "qnli_majority_baseline",
        test["label"],
        majority_pred,
        labels,
        QN
    )

    log.info(
        "QNLI 多数类基线：Accuracy=%.4f, Macro-F1=%.4f",
        majority_metrics["accuracy"],
        majority_metrics["macro_f1"]
    )

    direct_metrics = save_evaluation("direct_transfer", test["label"], direct_pred, labels, QN)
    pd.DataFrame({"gold": test["label"], "qevasion_prediction": qe_pred,
                  "direct_transfer_prediction": direct_pred,
                  "mapping_rule": "Clear Reply=>entailment; Ambivalent/Clear Non-Reply=>not_entailment",
                  "question": test["text_a"], "sentence": test["text_b"]}).to_csv(
                      QN / "direct_transfer_predictions.csv", index=False, encoding="utf-8-sig")
    adapted_metrics = save_evaluation("adapted_training", test["label"], tf_pred, labels, QN)

    pd.DataFrame([
        {
            "setting": "majority_baseline",
            "accuracy": majority_metrics["accuracy"],
            "macro_f1": majority_metrics["macro_f1"],
            "note": "始终预测 QNLI 训练集中数量最多的类别"
        },
        {
            "setting": "direct_transfer",
            "accuracy": direct_metrics["accuracy"],
            "macro_f1": direct_metrics["macro_f1"],
            "note": "跨标签体系启发式映射，解释时需谨慎"
        },
        {
            "setting": "adapted_training",
            "accuracy": adapted_metrics["accuracy"],
            "macro_f1": adapted_metrics["macro_f1"],
            "note": f"QNLI TF-IDF+LR，变体={variant}"
        }
    ]).to_csv(
        QN / "table7_transfer_comparison.csv",
        index=False,
        encoding="utf-8-sig"
    )

    save_json({"dataset": "nyu-mll/glue", "subset": "qnli",
               "train_samples_used": len(tr), "validation_samples": len(val),
               "evaluation_samples": len(test), "evaluation_split": eval_split,
               "direct_mapping": {"Clear Reply": "entailment",
                                  "Ambivalent Reply": "not_entailment",
                                  "Clear Non-Reply": "not_entailment"},
               "warning": "两项任务定义不同，直接迁移分数仅作为接口迁移压力测试，不代表语义等价。"},
              QN / "transfer_config.json")

    # 将 QNLI 统计结果追加到 QEvasion 的表1
    table1_path = EDA / "table1_data_statistics.csv"

    qe_statistics = pd.read_csv(table1_path)

    qnli_statistics_df = pd.DataFrame(qnli_statistics)

    final_statistics = pd.concat(
        [qe_statistics, qnli_statistics_df],
        ignore_index=True
    )

    final_statistics.to_csv(
        table1_path,
        index=False,
        encoding="utf-8-sig"
    )

    log.info("表1数据统计已更新：%s", table1_path)

def main():
    log.info("Python=%s | OS=%s | seed=%d", sys.version, platform.platform(), SEED)
    start = time.time()
    train, test, qe_sbert, qe_tfidf = run_qevasion()
    run_transfer(qe_sbert)
    save_json({"total_runtime_seconds": time.time() - start,
               "seed": SEED, "embedding_model": EMBEDDING_MODEL,
               "python": sys.version, "platform": platform.platform()},
              OUT / "run_summary.json")
    log.info("全部实验完成。结果目录：%s", OUT)

if __name__ == "__main__":
    main()
