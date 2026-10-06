# tdt
Development of Ternary Dynamics Theory

## 実験データ

E133〜E159の大容量実験データは、[GitHub Releases](https://github.com/mssfj/tdt/releases/tag/experiment-archive-20261006) に退避しています。
cloneには含まれません。Vast.aiなどの計算マシンへ必要な実験だけ取得できます。
[ダウンロード・ZIP復元・容量・認証の手順](doc/experiment_archive_parts/README.md)を参照してください。

```sh
python doc/experiment_archive_parts/download.py --only E159
python doc/experiment_archive_parts/restore.py --only E159
```
