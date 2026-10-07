# tdt
Development of Ternary Dynamics Theory

## 軽量cloneと残りのデータの復元

実験結果とZIP/PDFは[GitHub Releases](https://github.com/mssfj/tdt/releases/tag/repository-data-20261007)へ退避し、Git履歴からも除外しています。
最新の実験コードは `git clone --branch dev --single-branch https://github.com/mssfj/tdt.git` で取得してください。
[結果・ZIP/PDF・整理前のGit履歴の復元手順](doc/repository_archive/README.md)を参照してください。

```sh
python doc/repository_archive/restore.py --list
python doc/repository_archive/restore.py --only results-e71-v60-20260920
```

## 実験データ

E133〜E159の大容量実験データは、[GitHub Releases](https://github.com/mssfj/tdt/releases/tag/experiment-archive-20261006) に退避しています。
cloneには含まれません。Vast.aiなどの計算マシンへ必要な実験だけ取得できます。
[ダウンロード・ZIP復元・容量・認証の手順](doc/experiment_archive_parts/README.md)を参照してください。

```sh
python doc/experiment_archive_parts/download.py --only E159
python doc/experiment_archive_parts/restore.py --only E159
```
