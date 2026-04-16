# 使用 LSTM 進行 IMDb 影評情緒分類

本專案將 LSTM 應用於一個實務 NLP 任務：在 IMDb 資料集上做影評情緒二元分類（正面／負面）。

## 為什麼這個任務適合 LSTM
- 評論文字是序列資料，詞序會影響語意。
- 情緒判斷依賴上下文，不是單看某個詞。
- LSTM 比一般 RNN 更能處理長距離依賴。

## 專案檔案
- `imdb_lstm_sentiment.py`：模型訓練與評估程式
- `inference.py`：自訂文字推論程式
- `requirements.txt`：套件需求
- `outputs/imdb_lstm.keras`：訓練完成的模型（訓練後產生）
- `outputs/metrics.json`：評估指標（訓練後產生）
- `outputs/training_history.png`：訓練／驗證曲線（訓練後產生）
- `outputs/confusion_matrix.png`：混淆矩陣圖（訓練後產生）

## 資料集與前處理
- 資料集：Keras IMDb（二元情緒分類）
- 詞彙表大小（`max_features`）：20000
- 序列長度（`max_len`）：200
- 驗證集切分：由訓練集前 10000 筆切出

前處理後資料形狀：
- `x_train_final`：`(15000, 200)`，`int32`
- `y_train_final`：`(15000,)`，`int64`
- `x_val`：`(10000, 200)`，`int32`
- `y_val`：`(10000,)`，`int64`
- `x_test`：`(25000, 200)`，`int32`
- `y_test`：`(25000,)`，`int64`

資料樣本格式（token id 序列，以下僅顯示前 20 個 token）：

| Sample | 前 20 個 token id | 標籤 |
|---|---|---|
| train[0] | [1, 14, 22, 16, 43, 530, 973, 1622, 1385, 65, 458, 4468, 66, 3941, 4, 173, 36, 256, 5, 25] | 1 (positive) |
| train[1] | [1, 194, 1153, 194, 8255, 78, 228, 5, 6, 1463, 4369, 5012, 134, 26, 4, 715, 8, 118, 1634, 14] | 0 (negative) |
| train[2] | [1, 14, 47, 8, 30, 31, 7, 4, 249, 108, 7, 4, 5974, 54, 61, 369, 13, 71, 149, 14] | 0 (negative) |

token 反解示意（前 30 個詞，與上表相同樣本）：

| Sample | 反解文字片段 | 標籤 |
|---|---|---|
| train[0] | <START> this film was just brilliant casting location scenery story direction everyone's really suited the part they played and you could just imagine being there robert <UNK> is an amazing | 1 (positive) |
| train[1] | <START> big hair big boobs bad music and a giant safety pin these are the words to best describe this terrible movie i love cheesy horror movies and i've seen | 0 (negative) |
| train[2] | <START> this has to be one of the worst films of the 1990s when my friends i were watching this film being the target audience it was aimed at we | 0 (negative) |

特殊 token 說明：
- `<PAD>`：補零位置
- `<START>`：句子起始符號
- `<UNK>`：未知詞（超出詞彙表或低頻詞）

## 模型架構
- `Embedding(20000, 128)`
- `LSTM(64, dropout=0.3, recurrent_dropout=0.3)`
- `Dense(1, activation='sigmoid')`

損失函數／最佳化器／指標：
- `binary_crossentropy`
- `Adam(learning_rate=1e-3)`
- `accuracy`

訓練設定：
- `batch_size=64`
- `epochs=10`
- `EarlyStopping(monitor='val_loss', patience=2, restore_best_weights=True)`

## 環境安裝
使用已建立的 conda 環境：

```bash
conda activate ASS5_2
pip install -r requirements.txt
```

## 模型訓練
```bash
python imdb_lstm_sentiment.py
```

執行後會在 `outputs/` 目錄產生模型、評估指標與圖表。

## Inference（輸入自訂評論）

### 1) 單句推論
```bash
python inference.py --text "This movie is amazing and emotionally powerful."
```

輸出範例：
```text
label: positive
positive_probability: 0.9769
negative_probability: 0.0231
confidence: 0.9769
```

### 2) 互動模式
```bash
python inference.py
```

執行後可逐句輸入評論，輸入 `quit` 或 `exit` 結束。

## 預測機制說明
輸出層使用 sigmoid，因此模型輸出為：

- `positive_probability = P(y=1 | x)`
- `negative_probability = 1 - positive_probability`

分類規則：
- 若 `positive_probability >= 0.5`，預測為 `positive`
- 否則預測為 `negative`

## 目前測試結果
依據 `outputs/metrics.json`：
- Test Loss：`0.4122`
- Test Accuracy：`0.8321`
- Macro Precision：`0.8325`
- Macro Recall：`0.8321`
- Macro F1：`0.8321`

混淆矩陣（`TN, FP, FN, TP`）：
- `(10197, 2303, 1894, 10606)`

### 訓練歷程（training_history）
![Training History](outputs/training_history.png)

解讀重點：
- 訓練 loss 持續下降，表示模型有學到有效特徵。
- 驗證 loss 在前幾個 epoch 後趨於平緩，搭配 EarlyStopping 可避免過擬合。
- 訓練與驗證 accuracy 都接近 0.83，顯示泛化表現穩定。

### 混淆矩陣（confusion_matrix）
![Confusion Matrix](outputs/confusion_matrix.png)

解讀重點：
- TN=10197、TP=10606，代表多數正負樣本都能正確分類。
- FP=2303，表示部分負面評論被誤判為正面。
- FN=1894，表示部分正面評論被誤判為負面。
- 相較之下 FN 低於 FP，模型對正面評論的召回率略高於負面評論。
