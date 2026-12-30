# -*- coding: utf-8 -*-
"""
QNLI 数据效率扩展实验
比较使用 10%、30%、100% 目标场景训练数据时，TF-IDF + Logistic Regression 的表现。

运行方式（在项目根目录）：
    python data_efficiency.py

说明：
1. 使用与原实验相同的 QNLI 数据集、随机种子和文本拼接方式。
2. 从 QNLI 官方 train 中固定抽取 20,000 条（与 main.py 的 MAX_QNLI_TRAIN 一致）。
3. 按 85%/15% 划分训练部分与内部验证部分；本扩展沿用原实验已选定的 unigram 配置，
   因而最终训练使用 85% 部分，内部验证部分不参与最终指标计算。
4. 统一在有标签的 QNLI validation（5,463 条）上评估；官方 test 在当前数据版本中无标签。
5. 10%、30%、100% 使用嵌套子集：10% 是 30% 的子集，30% 是 100% 的子集。
"""
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datasets import load_dataset
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, f1_score, precision_recall_fscore_support,
    classification_report, confusion_matrix
)

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs" / "data_efficiency"
OUT.mkdir(parents=True, exist_ok=True)

SEED = 42
MAX_QNLI_TRAIN = 20000
FRACTIONS = [0.10, 0.30, 1.00]
LABELS = ["entailment", "not_entailment"]


def normalize_text(value):
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    return " ".join(str(value).replace("\n", " ").replace("\r", " ").split())


def prepare_data():
    print("[1/5] 正在读取 QNLI 数据集……")
    ds = load_dataset("nyu-mll/glue", "qnli")
    train = ds["train"].to_pandas()
    evaluation = ds["validation"].to_pandas()

    # 与原实验一致：固定随机种子抽取最多 20,000 条训练样本
    if len(train) > MAX_QNLI_TRAIN:
        train = train.sample(MAX_QNLI_TRAIN, random_state=SEED).reset_index(drop=True)

    # 与 main.py 一致：question + [SEP] + sentence
    for frame in (train, evaluation):
        frame["text_a"] = frame["question"].map(normalize_text)
        frame["text_b"] = frame["sentence"].map(normalize_text)
        frame["text"] = frame["text_a"] + " [SEP] " + frame["text_b"]
        frame["label"] = frame["label"].map({
            0: "entailment",
            1: "not_entailment"
        })

    train = train[
        train["label"].isin(LABELS) &
        train["text_a"].str.len().gt(0) &
        train["text_b"].str.len().gt(0)
    ].copy().reset_index(drop=True)

    evaluation = evaluation[
        evaluation["label"].isin(LABELS) &
        evaluation["text_a"].str.len().gt(0) &
        evaluation["text_b"].str.len().gt(0)
    ].copy().reset_index(drop=True)

    # 与原实验一致：从 20,000 条中划出 15% 作为内部验证集，
    # 后续最终训练数据为剩余 85%（约 17,000 条）。
    fit_pool, internal_val = train_test_split(
        train,
        test_size=0.15,
        random_state=SEED,
        stratify=train["label"]
    )
    fit_pool = fit_pool.reset_index(drop=True)
    evaluation = evaluation.reset_index(drop=True)
    print(f"训练候选池：{len(fit_pool)} 条；内部验证：{len(internal_val)} 条；"
          f"固定评估集：{len(evaluation)} 条")
    return fit_pool, internal_val, evaluation


def build_model():
    # 使用原实验 QNLI 比较结果中表现更好的 unigram 设置。
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 1),
            max_features=100000,
            min_df=2,
            sublinear_tf=True
        )),
        ("clf", LogisticRegression(
            max_iter=1500,
            class_weight="balanced",
            random_state=SEED,
            C=2.0
        ))
    ])


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    start_all = time.time()
    fit_pool, internal_val, evaluation = prepare_data()

    # 生成固定的嵌套抽样顺序，确保各比例之间可公平比较
    rng = np.random.RandomState(SEED)
    order = rng.permutation(len(fit_pool))
    rows = []
    all_predictions = []

    print("[2/5] 开始 10% / 30% / 100% 数据效率实验……")
    for fraction in FRACTIONS:
        n = max(1, int(round(len(fit_pool) * fraction)))
        selected = fit_pool.iloc[order[:n]].copy()
        model = build_model()

        t0 = time.time()
        model.fit(selected["text"], selected["label"])
        fit_seconds = time.time() - t0

        pred = model.predict(evaluation["text"])
        acc = accuracy_score(evaluation["label"], pred)
        macro_f1 = f1_score(
            evaluation["label"], pred,
            labels=LABELS, average="macro", zero_division=0
        )
        p, r, f, support = precision_recall_fscore_support(
            evaluation["label"], pred, labels=LABELS, zero_division=0
        )

        tag = f"{int(fraction * 100)}pct"
        report = classification_report(
            evaluation["label"], pred,
            labels=LABELS, target_names=LABELS,
            output_dict=True, zero_division=0
        )
        with open(OUT / f"{tag}_metrics.json", "w", encoding="utf-8") as fobj:
            json.dump({
                "training_fraction": fraction,
                "training_samples": n,
                "evaluation_samples": len(evaluation),
                "accuracy": acc,
                "macro_f1": macro_f1,
                "fit_seconds": fit_seconds,
                "per_class": report,
                "random_seed": SEED,
                "model": "TF-IDF unigram + LogisticRegression",
                "tfidf": {
                    "ngram_range": [1, 1],
                    "max_features": 100000,
                    "min_df": 2,
                    "sublinear_tf": True
                },
                "classifier": {
                    "C": 2.0,
                    "max_iter": 1500,
                    "class_weight": "balanced"
                }
            }, fobj, ensure_ascii=False, indent=2)

        cm = confusion_matrix(evaluation["label"], pred, labels=LABELS)
        pd.DataFrame(cm, index=LABELS, columns=LABELS).to_csv(
            OUT / f"{tag}_confusion_matrix.csv", encoding="utf-8-sig"
        )
        pd.DataFrame({
            "gold": evaluation["label"],
            "prediction": pred,
            "question": evaluation["text_a"],
            "sentence": evaluation["text_b"]
        }).to_csv(OUT / f"{tag}_predictions.csv", index=False, encoding="utf-8-sig")

        rows.append({
            "training_fraction": fraction,
            "training_percent": int(fraction * 100),
            "training_samples": n,
            "evaluation_samples": len(evaluation),
            "accuracy": acc,
            "macro_f1": macro_f1,
            "entailment_precision": p[0],
            "entailment_recall": r[0],
            "entailment_f1": f[0],
            "not_entailment_precision": p[1],
            "not_entailment_recall": r[1],
            "not_entailment_f1": f[1],
            "fit_seconds": fit_seconds
        })
        all_predictions.append(pd.DataFrame({
            "training_percent": int(fraction * 100),
            "gold": evaluation["label"],
            "prediction": pred
        }))
        print(f"  {int(fraction*100):>3}% | n={n:>5} | "
              f"Accuracy={acc:.4f} | Macro-F1={macro_f1:.4f} | "
              f"训练耗时={fit_seconds:.1f}s")

    result = pd.DataFrame(rows)
    result.to_csv(OUT / "data_efficiency_comparison.csv",
                  index=False, encoding="utf-8-sig")
    pd.concat(all_predictions, ignore_index=True).to_csv(
        OUT / "all_predictions.csv", index=False, encoding="utf-8-sig"
    )

    # 绘制性能随训练数据量变化的曲线
    plt.figure(figsize=(8, 5))
    plt.plot(result["training_percent"], result["accuracy"],
             marker="o", label="Accuracy")
    plt.plot(result["training_percent"], result["macro_f1"],
             marker="s", label="Macro-F1")
    plt.xticks([10, 30, 100], ["10%", "30%", "100%"])
    plt.xlabel("Training data used")
    plt.ylabel("Score")
    plt.ylim(0, 1)
    plt.title("QNLI data efficiency: TF-IDF + Logistic Regression")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT / "fig_data_efficiency.png", dpi=200)
    plt.close()

    config = {
        "dataset": "nyu-mll/glue",
        "subset": "qnli",
        "seed": SEED,
        "max_qnli_train_before_split": MAX_QNLI_TRAIN,
        "fit_pool_samples": len(fit_pool),
        "internal_validation_samples": len(internal_val),
        "evaluation_samples": len(evaluation),
        "evaluation_split": "official validation (labeled); same evaluation set for all fractions",
        "fractions": FRACTIONS,
        "nested_subsets": True,
        "model": "TF-IDF unigram + LogisticRegression",
        "selection_basis": "原实验 qnli_adapted_tfidf_comparison.csv 中 unigram validation Macro-F1 高于 unigram+bigram",
        "limitations": [
            "QNLI 与 QEvasion 的任务标签语义不同；本扩展只分析 QNLI 适配训练的数据效率。",
            "本实验固定随机种子并使用单次抽样，未报告多随机种子均值和标准差。",
            "官方 QNLI test 在当前数据版本中没有公开标签，因此使用有标签 validation 作为固定评估集。"
        ],
        "runtime_seconds": time.time() - start_all
    }
    with open(OUT / "data_efficiency_config.json", "w", encoding="utf-8") as fobj:
        json.dump(config, fobj, ensure_ascii=False, indent=2)

    print("[5/5] 完成！结果保存在：", OUT)
    print(result[["training_percent", "training_samples", "accuracy", "macro_f1"]].to_string(index=False))


if __name__ == "__main__":
    main()
