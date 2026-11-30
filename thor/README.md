# DicePilot Thor 實機測試／人工接管工具（11/30 準備版）

這是獨立工具，不會啟停或修改 Brev／pro6000 訓練。**目前只有無馬達軟體測試；尚未登入 Thor，未驗證真 SO-101、相機、串列驅動、模型速度或退離路徑。** 不能把 mock 成功當實體成功。安裝、模型 probe、硬體設定見 `ADAPTERS.md`。

## 無馬達示範（可直接執行）

在本目錄，用已裝 numpy、Pillow、opencv-python-headless 的 Python 執行。真機沿用 Thor 現有 PyTorch/CUDA，勿以一般 pip 覆寫 GPU stack。

```bash
python -m unittest discover -s . -p 'test*.py' -v
python cli.py run --config mock.json --output recordings/mock-demo-001 --seconds 6 --script demo_script.json
python cli.py check recordings/mock-demo-001
python cli.py stats recordings/mock-demo-001
python cli.py export recordings/mock-demo-001 --output exports/mock-demo-001.jsonl
```

output 必須是新目錄，避免覆寫。示範走模型→takeover→leader 對齊→人工完成→程式退離→idle。mock leader 固定零位，不是真 leader。實測紀錄見 artifacts；synthetic 小圖容量不能外推真相機。

## 手動指令

終端 A：

```bash
python cli.py run --config mock.json --output recordings/manual-001
```

終端 B（Linux JSON 用單引號）：

```bash
python cli.py command --session recordings/manual-001 start --args '{"task":"L1","prompt":"move the red die to the target"}'
python cli.py command --session recordings/manual-001 takeover --args '{"reason":"grasp missed"}'
python cli.py command --session recordings/manual-001 align
python cli.py command --session recordings/manual-001 done
python cli.py command --session recordings/manual-001 retreat --args '{"path_clear":true,"object_released":true}'
python cli.py command --session recordings/manual-001 stop
python cli.py command --session recordings/manual-001 recover --args '{"operator_confirmed":true}'
python cli.py command --session recordings/manual-001 quit
```

服務僅綁 localhost，以 session token 認證，不接受瀏覽器 Origin。可用按鈕呼叫同一命令，但不提供鍵盤／手把動作控制。

- `start` 僅 idle 接受，支援 L1/L2/CW/CCW/S1/S2/S4；排除 S0。新 episode 清歷史與動作佇列。
- `takeover` 撤銷模型權限、清 chunk，保持當前場景；不 reset 或 home。進 transition 後 follower 不收新目標，人移動 **leader** 對齊 follower，再 `align`。六關節容差全部達標才啟用人工修正；對齊不算專家資料。
- 人工接管後不自動交還模型。`done` 是**人類判定完成**，不是視覺成功偵測。預設進 hold。
- 只有現場確認物品放開、路徑清楚、waypoints 已低速驗證，才 `retreat --args '{"path_clear":true,"object_released":true}'`。也可將兩個旗標傳給 done 直接退離。從實測關節低速走 waypoint，不借用 sim home。
- `cancel --args '{"outcome":"cancelled"}'` 保持；outcome 可選 failed/cancelled/timeout/invalid。路徑不明或夾物時必須由人處理，不能自動回 home。
- `stop` 優先於同週期所有命令，停止後續目標並 fault；不是硬體急停，也不關扭矩。已開始的串列寫入無法撤回，現場必須確認有限 timeout 與硬體急停。
- `recover` 明確確認現場已處理後結束 fault episode、回軟體 idle，沒有移動。若推論仍卡住，start 會拒絕；quit 後以新 session 重啟，不與卡死模型同時發新 request。
- 相機／關節過期、非有限資料、磁碟失敗會 fail closed。沒新 chunk 時保持最後已驗證目標，不重播舊 chunk。

## 真機順序與換權重

1. 填入 Thor、LeRobot 版本、leader/follower 校準路徑及 hash、相機身份／裝置；沒有資料就保持未設定，不猜測。
2. `motion_mode=read_only` 先讀相機／關節，核對 RGB、解析度、時間、順序、單位與 gripper 正規化。
3. `motion_mode=commissioning` 經明確校準／低速確認後，以 `commission --args '{"task":"L1","prompt":"commissioning only"}'`→align→人工／退離現場測試。禁止模型 start；commissioning 結果標 invalid，不納入 expert。
4. 真 checkpoint 完成 Thor inference probe、延遲測試及相機／關節契約驗證；leader、stop、退離現場通過後才用 `motion_mode=policy`。
5. 先跑一段模型→人工→done→退離，實際 check/stats/export 並觀看時間對齊，再大量收集。

真機換權重必須 **idle→quit→新完整設定及對應實測 gate→新 session**，不沿用 A 權重 gate 執行 B。真機 checkpoint 命令會拒絕；mock 才允許線上切換。

```bash
python cli.py command --session recordings/real-A quit
# real-B.json 指向 B 權重、正確 SHA 與 B 的 Thor probe/on-site report。
python cli.py run --config real-B.json --output recordings/real-B-001
```

模型入口重用原 N1.7：4 flow steps、16×6 decoded prediction、最多執行8步。歷史版取連續30 Hz影格的初幀／t−16／t−8／t，padding mask 與訓練一致；缺必需歷史影格會停止，不拿前兩次推論影像代替。未來影像只屬離線監督，不是推論輸入。

## 資料與中斷恢復

每 session 按 frames/<episode_id>（待機為 frames/idle）分資料夾保存原始無損雙相機 PNG、frames.jsonl、samples.jsonl、events.jsonl、session.json；episodes/<uuid> 增量事件含初／末 frame 邊界。連續影像含 idle，不只推論時存圖。

- 相機、關節讀取、推論與磁碟寫入獨立執行；唯一馬達寫入在控制器，驅動須有有限 I/O 上界；短暫讀寫競爭會跳過該目標並記錄，不重播，超過現場設定 motor_busy_max_ms 則 fault。
- 每事件／每秒 flush/fsync。有界寫入 queue 滿或低於磁碟保留量會停止，不靜默丟資料。斷電末秒仍可能遺失。
- 記每幀時間、各 camera grab 完成時間、掉幀、來源；這是 host 時間，不是假稱曝光硬同步。sample 記 follower／leader 讀取起訖、原 desired、限制後 dispatched、寫入起訖。policy_request 記真輸入歷史索引與量測；response 記完整預測。
- check 真解碼影像、檢查引用／未結束 episode／部分 JSON。只讀不破壞原紀錄。中斷後另開新目錄，不續寫同一 episode。
- export 只納入人明確成功的 human dispatched。對齊、policy、scripted 不作專家動作；action chunk 不跨來源／episode／掉幀，尾段遮罩。future +8/+16 要連續 human coverage，不能接到 scripted。
- 失敗前綴保留且可作合法歷史；未成功修復或缺 episode_end 的中斷 episode 不自動匯出（需另作人工審核）。done 後另標 failed/cancelled/invalid 會撤銷 eligibility。任務成功但退離故障分開記。
- 匯出為獨立 `dicepilot-real-windows-v1` manifest，不自動混模擬資料，也不宣稱已是完整 LeRobot Hub dataset。

```bash
python cli.py run --config real-readonly.json --output recordings/capacity-001 --seconds 60
python cli.py capacity recordings/capacity-001
python cli.py check recordings/capacity-001
python cli.py stats recordings/capacity-001
```

容量依真短片 bytes/秒估2小時，再留至少20%餘裕；mock96×64容量不能當真480×640需求。stats 分checkpoint／七類任務，自主SR分母為非invalid試次（接管不算自主）；人工恢復SR分母為接管次數。失敗／取消／超時／無效、接管理由、人工時長與回待機另列。錄影總時長、policy/human/transition/scripted/idle時長與無法觀測的間隔分開，2小時錄影不等於2小時專家示範。


Repository note: local test recordings are not committed. Reproduce them with the mock commands; test_runs paths in reports refer to development-time evidence.
