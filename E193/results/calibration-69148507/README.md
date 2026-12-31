# E193 校正 69148507 | mssfj

**INCONCLUSIVE**。校正後の予算判定で本番開始前に終了。0/24軌道。D/Qは分割IDのみで、評価・GO判定なし。科学条件変更なし。

- [実装](https://github.com/mssfj/tdt/tree/fa3a3c62fc6bb8f2b0be267796d452c86073312a/E193)。RTX 5060 Ti、driver 595.99.02、torch 2.10.0+cu130、CUDA 13.0。実環境はenvironment.json、契約前の想定はrental.json。停止・削除・最終請求は本記録の範囲外。
- 校正seed 193099、120N＝84,480試行。C＝4562.333052秒、I/O込み4599.389139秒、暖機・照合等を含む校正全体4736.700012秒。通常forward 422,400回、suffix 84,480バッチ。
- CPU/CUDAの全16層×6遷移fixture記録はバイト一致。0/15/60NのR0照合は各16試行、RB-lazyは各256/256、合計768/768一致。厳密66.668937秒、lazy 46.927757秒（29.61%短縮）。採用条件成立。本番使用なし。
- worker.logの例外は `RuntimeError: INCONCLUSIVE / HOLD: projected campaign exceeds budget`。guard.releaseで24×1.10×4599.389139＋診断1800＝123223.873秒。退避・削除3000秒を加えた残り予測だけで35.062時間となり、30時間枠を超える。これは予測値で、消費時間ではない。
- ローカルで全17ファイルをハッシュ化し、実行時のPythonソース12件を照合。校正ログの全順位・採否を記録済みd,gから再計算し、80,698更新を初期状態に適用。5,280サイクルのdigestと全6チェックポイントを確認。ゲートは保存された集計、fixture、制御フローの照合。個別のRBペア出力と実機バイナリは同梱されておらず、独立した数値再実行はしていない。ログとファイル一覧に本番・D/Q評価の記録なし。

## 原本復元と検証

```bash
set -e
sha256sum -c PARTS.sha256
cat E193.tar.gz.part?? > E193-calibration-final-69148507.tar.gz
sha256sum -c E193-calibration-final-69148507.tar.gz.sha256
mkdir raw
tar xzf E193-calibration-final-69148507.tar.gz -C raw
(cd raw && sha256sum -c ../RAW.sha256)
python3 audit.py raw
```
