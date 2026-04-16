# LSTM 應用於 IMDb 評論情緒分類

## 1. 題目與目標
本專題實作一個 LSTM（Long Short-Term Memory）模型，用於電影評論文字的情緒分類。任務輸入為一段評論文字，輸出為情緒標籤（正面或負面）。

目標如下：
- 建立可訓練與可重現的文字分類流程。
- 驗證 LSTM 在序列文字資料上的效果。
- 使用 Accuracy、Precision、Recall、F1-score 與混淆矩陣評估模型。

## 2. 為什麼 LSTM 適合這個任務
LSTM 適合文字情緒分類，原因如下：
- 評論文字是有順序的序列資料，LSTM 能逐步讀取並整合上下文。
- 情緒判斷常受長距離依賴影響（例如否定詞出現在前文），LSTM 比一般 RNN 更能保留長期資訊。
- 對於中型資料集與課堂作業，LSTM 具有良好的效能與可解釋性，且實作複雜度低於大型 Transformer。

## 3. 實作環境
- 作業系統：Linux
- 語言：Python 3
- 深度學習框架：TensorFlow / Keras
- 其他套件：NumPy、scikit-learn、Matplotlib

安裝指令：

```bash
pip install -r requirements.txt
```

## 4. 資料集與前處理
- 資料集：IMDb（Keras 內建，二元情緒分類）
- 詞彙表大小：20,000（僅保留高頻詞）
- 序列長度：200（不足補零，超過截斷）
- 驗證集：由訓練集前 10,000 筆切分

前處理步驟：
- 將文字轉為 token id 序列。
- 以固定長度做 padding。

資料集實際長相（本次設定 num_words=20000）：
- train_size: 25000
- test_size: 25000
- label distribution (train): positive=12500, negative=12500
- label distribution (test): positive=12500, negative=12500

資料樣本格式（token id 序列，以下僅顯示前 20 個 token）：

| Sample | 前 20 個 token id | 標籤 |
|---|---|---|
| train[0] | [1, 14, 22, 16, 43, 530, 973, 1622, 1385, 65, 458, 4468, 66, 3941, 4, 173, 36, 256, 5, 25] | 1 (positive) |
| train[1] | [1, 194, 1153, 194, 8255, 78, 228, 5, 6, 1463, 4369, 5012, 134, 26, 4, 715, 8, 118, 1634, 14] | 0 (negative) |
| train[2] | [1, 14, 47, 8, 30, 31, 7, 4, 249, 108, 7, 4, 5974, 54, 61, 369, 13, 71, 149, 14] | 0 (negative) |

補充：在 Keras IMDb 資料中，每筆文字已先編碼成整數序列，而非原始英文句子。模型實際輸入為長度 200 的整數序列（不足補零，過長截斷）。

token 反解示意（前 30 個詞，與上表相同樣本）：

| Sample | 反解文字片段 | 標籤 |
|---|---|---|
| train[0] | <START> this film was just brilliant casting location scenery story direction everyone's really suited the part they played and you could just imagine being there robert <UNK> is an amazing | 1 (positive) |
| train[1] | <START> big hair big boobs bad music and a giant safety pin these are the words to best describe this terrible movie i love cheesy horror movies and i've seen | 0 (negative) |
| train[2] | <START> this has to be one of the worst films of the 1990s when my friends i were watching this film being the target audience it was aimed at we | 0 (negative) |

特殊 token 說明：
- <PAD>: 補零位置
- <START>: 句子起始符號
- <UNK>: 未知詞（超出詞彙表或低頻詞）

## 5. 模型架構與訓練設定
模型架構：
- Embedding(20000, 128)
- LSTM(64, dropout=0.3, recurrent_dropout=0.3)
- Dense(1, sigmoid)

訓練參數：
- Loss: binary_crossentropy
- Optimizer: Adam(learning_rate=1e-3)
- Batch size: 64
- Epochs: 10
- EarlyStopping(patience=2, restore_best_weights=True)

## 6. 執行方式
執行訓練與評估：

```bash
python imdb_lstm_sentiment.py
```

執行完成後，輸出檔案位於 outputs 目錄：
- `outputs/imdb_lstm.keras`：訓練好的模型
- `outputs/metrics.json`：評估指標與混淆矩陣
- `outputs/training_history.png`：訓練曲線
- `outputs/confusion_matrix.png`：混淆矩陣圖

## 7. 實驗結果
請將執行結果填入下表。

| 指標 | 數值 |
|---|---|
| Test Loss | 0.4122 |
| Test Accuracy | 0.8321 |
| Precision (macro avg) | 0.8325 |
| Recall (macro avg) | 0.8321 |
| F1-score (macro avg) | 0.8321 |

混淆矩陣（TN, FP, FN, TP）：
- (10197, 2303, 1894, 10606)

補充：本次訓練在第 5 個 epoch 後由 EarlyStopping 停止，代表模型在驗證集上已接近最佳點，避免了後續過擬合。

## 8. 討論
- LSTM 能透過序列記憶捕捉情緒語境，因此在評論分類中通常可達到穩定表現。
- 錯誤預測可能來自反諷語句、雙重否定、或語意高度依賴背景知識的文本。
- 若要進一步提升效能，可嘗試 BiLSTM、預訓練詞向量，或改用 Transformer 模型比較。

## 9. 結論
本研究展示了 LSTM 在實務文字情緒分類問題上的可行性。從資料前處理、模型訓練到評估流程皆可重現，且結果可透過定量指標與錯誤分析完整說明。

---

## 附錄 A：程式檔案
- `imdb_lstm_sentiment.py`：主程式
- `requirements.txt`：相依套件
- `report.md`：本報告
