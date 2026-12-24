# edulite05-sysid

RobStride EduLite 05 の単体システム同定（計測ツール、生データ、解析、結果）。

- 結果: [sysid/RESULTS.md](sysid/RESULTS.md)（暫定。1 台・無負荷のみ）
- 計測: `sysid/run.py`。既定では計画の表示だけで、`--execute` を付けると実機が動く。`--sim` は模擬モータ
- 試験: `cd sysid && python3 test_run.py`

`can0` を 1 Mbps で起動してから使う。実機を動かす前に、モータの固定と周囲の安全を確認すること。
