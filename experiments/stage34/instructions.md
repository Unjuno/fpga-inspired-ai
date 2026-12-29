# Stage34 / 2026-12-26
元実装は Unjuno/fpga-inspired-ai の fb581f4、experiments/stage33r。Stage18の学習済み重みを幅96に適用。他の幅は乱数初期化。Stage33Rの係数をcoef.jsonに保持。実行環境にインストールされたパッケージ説明文からStage29の方法で抽出。元の入力テンソルとテストデータを同梱。以前の環境と同一コーパスとは仮定しない。
## 検算
展開先で sha256sum -c SHA256SUMS の後、python checks.py、python audit.py、python evaluate.py、python robustness.py、python storage.py を順に実行。既存の集計JSONは再生成される。元の記録は run_*.json。診断は diagnostics.json、各候補の再検証は errors.json、全判定は decisions.json、感度は stress.json。各予測誤差は実測から予測を引いた符号。MiBは1,048,576バイト。VmHWMの各更新と最後の最大値を使用。旧7候補の初期解析のみ従来通り最後の値を使用。
## 学習の再実行
Linux、CPU番号0〜8、PythonとPyTorchは各runのenvironment参照。numpy、threadpoolctl、glibc、fork、procfsが必要。python reproduce.py ../new34 で空の新規パスに全候補を再計測。十分なRAMと作業容量が必要。新規実行では修正済みの統一ランナーを使い重複履歴を除外するため、実行順、プロセス、モード名と計測値は異なる。元の7方式はtrial.pyとlaunch.py。追加分の通常方式は同じtrial.pyのマイクロバッチ指定を拡張、その他はgrid.py。初回追加実行の誤分岐568件は除外し、対応する全条件を再実行。途中で終了したプロセスは未記録分を再試行。Bの重複6条件は各1件を採用、誤経路の旧ログは上限推定から除外。重み・モーメントの試行別バイナリは含めない。
## 利用例と制約
```python
import json
from router import choose
db=json.load(open("profiles.json"))
print(choose(db,(144,16,192),db["B"]["env"],400*1024**2))
```
上記は保存した環境の再生例。実利用時は現在の環境を渡す。同じモデル、初期化方式、AdamW fused、FP32、12更新、fork、同じ計測手順を前提とする。環境キーはCPU名、torch、Python、スレッド数、クロック制御の順。これらと形状しか自動照合しないため、他の前提が変わる場合は再計測が必要。返り値はeが通常、sが選択的再計算、cがチェックポイント、整数がマイクロバッチ。Noneは見送り。OS上限を強制する機能はない。時刻計測には他ジョブの競合が含まれる。NLLは共通のテスト窓4バッチで測った平均負の対数尤度。品質の合否は元の全バッチ方式との差で判定。未知データの精度向上を示すものではない。

## 監査訂正
original 内は新シード測定前の凍結版で、locked.sha256 は当初版に対応。旧ログの誤経路を含む重複参照を事後に削除。Bのc6,c7,c14,c15,s7の予測が変更、maximum8の126判定の選択変更は0。audit.pyのduplicate keysは無効な旧ログの比較であり同方式のばらつきの根拠には使えない。修正版は同じ231試行で再集計。old16成功82、maximum8成功93、old8成功96、maximum16成功81。いずれも選択後超過0。新方式の優位性は未確定。
