# 実験ZIPの復元

E133〜E159の大容量ZIPは48 MiB以下の連番ファイルで保管しています。
分割パーツは `archive/doc/experiment_archive_parts/` に退避し、Gitの追跡対象と履歴から除外しています。
このディレクトリの `manifest.json` は各パーツと結合後ZIPのサイズ・SHA256、`restore.py` は復元手順を保持します。
E132など従来の通常ZIPは引き続き `doc/` にあります。

E153〜E159のレポート・JSON・ログ・ソースは `tdt_mnist/results/` にも保存しています。
配列・チェックポイント（NPZ/NPY/PT）の一次バイナリと初回失敗記録は、退避したZIPパーツから復元してください。
分割パーツは再生成できるキャッシュではありません。Gitから除外した保管データを別ストレージにもバックアップしてください。

## ローカルのarchiveから復元

リポジトリのルートで実行します（Python 3.11以降）。

```sh
python doc/experiment_archive_parts/restore.py
```

`archive/doc/experiment_archive_parts/` のパーツを読み、元のZIPを `doc/` に復元します。
各パーツと結合後のSHA256・サイズを検証し、内容が異なる既存ZIPは上書きしません。
復元済みでハッシュが一致するZIPはスキップします。

## 新しいclone・別ストレージから復元

Git cloneにはパーツが含まれません。保存済みの683パーツを上記archiveディレクトリへ配置するか、別の保管先を指定してください。

```sh
python doc/experiment_archive_parts/restore.py --archive-dir /path/to/preserved/experiment_archive_parts
```

保管先はこのリポジトリでは配布していません。パーツ欠落時は必要なパスを表示して停止します。
元のZIPと `archive/` は `.gitignore` の対象で、復元してもGitへ再登録しません。
