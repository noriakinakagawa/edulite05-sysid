# edulite05-sysid

RobStride EduLite 05 の単体システム同定（計測ツール、生データ、解析、結果）。

- 結果: [sysid/RESULTS.md](sysid/RESULTS.md)（暫定。1 台・無負荷のみ）
- 計測: `sysid/run.py`。既定では計画の表示だけで、`--execute` を付けると実機が動く。`--sim` は模擬モータ
- 試験: `cd sysid && python3 test_run.py`

`can0` を 1 Mbps で起動してから使う。実機を動かす前に、モータの固定と周囲の安全を確認すること。

## 注意

- RobStride 社とは無関係の、非公式な測定です。
- 数値はモータ 1 台・無負荷で測った暫定値で、製品の仕様や性能を保証するものではありません。
- `--execute` を付けるとモータが高速で回転します。実機での使用は自己責任でお願いします。

## ライセンス

コード、測定データ、図、文書のすべてを [MIT License](LICENSE) で提供します。
