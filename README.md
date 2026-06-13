# 朴素贝叶斯垃圾邮件过滤系统

这是一个面向信息内容安全课程大作业的中文垃圾邮件过滤系统。系统使用 `jieba` 分词、`TF-IDF` 特征提取和多项式朴素贝叶斯模型，对输入邮件进行正常邮件 / 垃圾邮件判断，并提供垃圾邮件概率、风险等级和高风险词提示。

## 功能

- 中文邮件文本清洗、分词和停用词过滤
- `TF-IDF + MultinomialNB` 垃圾邮件分类
- 拉普拉斯平滑：`MultinomialNB(alpha=1.0, fit_prior=False)`
- 关键词匹配、朴素贝叶斯、逻辑回归三种方法对比
- 输出 Accuracy、Precision、Recall、F1-score、混淆矩阵、训练耗时和预测耗时
- 对短文本或有效特征不足的输入给出“证据不足”提示
- 对可信学校域名做风险降权，降低正常通知邮件误判
- Gradio Web 页面演示

## 安装依赖

```bash
pip install -r requirements.txt
```

## 训练模型

```bash
python train.py
```

训练完成后会生成：

```text
models/nb_model.joblib
models/lr_model.joblib
models/vectorizer.joblib
```

## 启动演示界面

```bash
python app.py
```

打开终端输出中的本地地址，即可进入垃圾邮件检测页面。

## 数据说明

`data/processed.csv` 是训练入口读取的数据，格式如下：

```csv
label,text
1,恭喜你中奖特等奖 请点击链接领取现金大奖
0,明天下午三点在会议室开会 收到请回复
```

其中：

- `label=1` 表示垃圾邮件
- `label=0` 表示正常邮件

如果使用 TREC06C 或其他公开中文数据集，只需要将数据整理成同样格式。
训练脚本默认会合并读取：

```text
data/processed.csv
data/processed_slam.csv
data/campus_ham.csv
```

不存在的文件会自动跳过。

## 下载数据集

- 数据集的压缩包在datasetzip目录下。
- 将`trec06c.zip`解压到`data/trec06c`目录下，解压后路径为`data/trec06c/trec06c`。
- 将`垃圾邮件检测数据集.zip`解压到`data/slam_dataset`目录下。

## 处理 TREC06C 数据集

如果 TREC06C 位于：

```text
data/trec06c/trec06c
```

运行：

```bash
python prepare_trec06c.py
```

脚本会读取 `full/index` 中的 `spam/ham` 标签和邮件路径，解析每封邮件的主题与正文，并生成新的 `data/processed.csv`。

快速测试少量数据时可以使用：

```bash
python prepare_trec06c.py --limit 100 --output data/processed_trec06c_sample.csv
```

## 处理 SLAM 数据集

如果 `data/slam_dataset` 中包含 `ham_5000.utf8` 和 `spam_5000.utf8`，运行：

```bash
python prepare_slam_dataset.py
```

脚本会生成 `data/processed_slam.csv`，训练时会作为补充数据读取。

## 降低正常邮件误判

当前系统采用几项保守策略降低误杀：

- 默认垃圾邮件拦截阈值为 `0.9`
- `0.4` 到 `0.9` 输出为“可疑邮件，建议人工确认”
- 短文本或有效特征过少时输出“证据不足”
- 学校可信域名命中时降低风险分数，但不直接判为正常邮件
- `data/campus_ham.csv` 中补充了校园通知、课程通知、比赛通知等正常样本

## 答辩重点

- 朴素贝叶斯公式用于计算邮件属于垃圾邮件的后验概率。
- “朴素”假设指词语之间条件独立，因此可以把多个词的条件概率相乘。
- 拉普拉斯平滑解决测试文本中出现训练集中未见词导致概率为 0 的问题。
- 在垃圾邮件过滤中，Precision 很重要，因为把正常邮件误判为垃圾邮件的损失通常更高。
- 系统将默认垃圾邮件阈值设为 `0.7`，体现降低误拦正常邮件风险的安全策略。
