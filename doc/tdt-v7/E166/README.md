# E166 — 出力誤差駆動型・全層探索・逐次補償（2026-11-12）

## 位置づけと検証状況

E165（E164マージン方式と感度方式の比較）に続く **別方式の初期実装**。E165のネットワークや計算予算と同一条件ではなく、数値比較はまだできません。E166のMNIST本学習は **未実行**。このコミットで行った検証は、MNISTの取得不要な自己テスト・単体テストです。研究仮説の有効性やMNIST精度を確認したものではありません。

## 実装仕様

- ネットワーク：784→12→24→10（全結合、隠れ層2層、学習対象重み9,936個）
- 重み：{-1,0,+1}、1ステップは隣接する三値状態への遷移のみ
- ReLU活性値：符号付きINT8（0～127）に量子化、量子化前の整数積和も状態に保存
- バイアスなし、BP・STEなし、単一サンプル学習
- 候補選定：クラス別logit変化（デフォルトは正解クラス増加量）に基づく**全3層探索**。CEは採否判定にのみ使用
- 補償：悪化に寄与した誤答クラスに対し、マージンを改善する合法遷移を追加探索
- 差分Forwardは量子化・飽和を含めて厳密に計算し、失敗したトランザクションはロールバック
- 独立監査は各epochのtrain/test Accuracy・CEにより実施するが、更新受理には利用しない
- 注意：正解logit最大化の偏りによる出力重みの+1飽和、単一サンプル最適化による汎化悪化、全層候補評価の計算負荷

## 収録ファイル

- [本実装](../../../tdt_mnist/e166/tdt_mnist_error_compensation.py)
- [単体テスト](../../../tdt_mnist/e166/test_tdt_mnist_error_compensation.py)
- [更新則・実行方法・指標](../../../tdt_mnist/e166/README.md)

## 再現コマンド

```bash
cd tdt_mnist/e166
python -m pip install numpy
python tdt_mnist_error_compensation.py --self-test
python -m unittest -v test_tdt_mnist_error_compensation
python tdt_mnist_error_compensation.py --train-limit 2000 --test-limit 1000 --epochs 2 --max-updates 4 --max-retries 3 --max-compensations 3
```

ログは `tdt_runs/history.csv`。MNISTのIDX gzipは `mnist_data/` に自動取得（初回のみ）。
データ本体・実行結果はGitに含めない。自己テストと5件のunittestが成功したことを確認済み。
