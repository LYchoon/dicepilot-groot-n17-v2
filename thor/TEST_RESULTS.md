# 離線驗收結果

本輪為本機 Windows／Python 3.12 的無馬達軟體準備，**沒有登入 Thor、執行真實 N1.7 CUDA 推論或連接 SO-101／相機**，也沒有變更兩台訓練 server。

- 31 項單元／故障測試全部通過，包括卡住推論、遲到回應、stop 優先、接管／取消清空 chunk、初始幀競態、歷史索引、串列短暫忙碌與持續逾時、相機卡住、錄影佇列滿、截斷資料、來源邊界、失敗／中斷示範拒收與授權檢查。
- 最後一輪完整 mock 流程：policy → transition → human → scripted → idle；錄製 5.984 秒、174 對 PNG（348 張），影像全部實際解碼回讀成功。
- 掉幀：7 個 30 Hz 時槽。這是本機合成相機測試，不能宣稱真機穩定 30 FPS。
- 匯出 35 個人工監督窗口；人工動作約 1.719 秒，總錄影不等於專家操作時長。
- mock 統計正確將接管試次分類為人工恢復：自主成功 0、人工恢復完成 1，退離完成另記。這些是流程測試結果，**不是機器人任務成功率**。
- 本報告記錄此次讀回與統計。示範短片容量外推僅測試計算功能；真實場景影像較複雜，請依 `README.md` 現場錄 60 秒後估兩小時容量。

獨立審核細節見 `REVIEW.md`。原模型載入與歷史程式的唯讀副本及來源 SHA 在 `reused/provenance.json`；核對來源檔與副本均相符，沒有修改原本的部署或訓練檔案。

## 明天仍需驗證

Thor 的 JetPack／CUDA／PyTorch／GR00T 相容性與實際推論時間；校準、關節單位、扭矩狀態與序列埠逾時；相機身份／曝光時間差／持續幀率；leader 對齊、stop 延遲和現場低速退離；最後一段實體接管流程的資料回讀。

先使用 `real.example.json` 填現場值。唯讀與 commissioning 不載入模型；policy 模式需要同一 Thor、相同 checkpoint／processor／設定與校準的測試紀錄。沒有提供預先通過的真機授權檔。


Repository note: local test recordings are not committed. Reproduce them with the mock commands; test_runs paths in reports refer to development-time evidence.
