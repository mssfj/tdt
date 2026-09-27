# 実験ZIPの復元

E133〜E136およびE137〜E152のうち100 MiBを超えるZIPは48 MiB以下の連番ファイルに分割してGitへ保存しています。一次結果は `tdt_mnist/results/` にも保存済みです。E132など100 MiB以下のZIPは通常ファイルとして保存しています。

リポジトリのルートで次を実行すると、元のZIPを `doc/` に復元します（Python 3.11以降）。

```sh
python doc/experiment_archive_parts/restore.py
```

各分割ファイルと結合後のSHA256を検証します。結合後は既存の `.zip.sha256` と一致し、実験完了時のZIPとバイト単位で同じです。元のZIPはローカルに保持し、重複登録を防ぐため `.gitignore` の対象にしています。異なる内容の既存ZIPは上書きしません。
