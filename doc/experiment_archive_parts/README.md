# 実験データのダウンロードとZIP復元

E133〜E159の退避データは、非公開リポジトリ `mssfj/tdt` の
[Release `experiment-archive-20261006`](https://github.com/mssfj/tdt/releases/tag/experiment-archive-20261006)
に保存しています。23個のZIPに対応する683パーツ、合計33,898,934,586バイト（約31.57 GiB）です。

Releaseでは、元の48 MiB以下のパーツを実験ごとに20パーツずつ、49個の非圧縮TAR（各1 GiB未満）にまとめています。
TARのファイル名はASCIIですが、内部の日本語パーツ名と内容は保持しています。
データはGit履歴に含まれず、通常のcloneではダウンロードされません。
Chromebookにデータを保存する必要はありません。以下のコマンドをVast.aiなどの計算マシンで実行してください。

## 新しいマシンで使う

Python 3.11以降が必要です。スクリプトはPython標準ライブラリだけで動作します。
GitHubの `mssfj/tdt` を読めるアカウントで認証してください。
GitHub CLIがある場合は、[公式の認証手順](https://cli.github.com/manual/gh_auth_login)に従い、次を実行します。
ブラウザーを開けないマシンでは、表示されたURLとコードをChromebookのブラウザーで入力できます。

```sh
gh auth login --hostname github.com --git-protocol https --web
gh auth setup-git
git clone --branch dev --single-branch https://github.com/mssfj/tdt.git
cd tdt
```

履歴整理後にcloneした環境なら `dev` を更新し、リポジトリのルートで以降を実行します。
履歴整理前の古いcloneは、未コミットの作業を別途保管して新規cloneしてください。
`download.py` は順に `GH_TOKEN` / `GITHUB_TOKEN`、GitHub CLI、既存のHTTPS Git認証を利用します。
これらがなく対話端末で実行した場合は、トークンを非表示で入力できます。
非公開リポジトリのため、SSHでcloneできてもRelease用の認証が別途必要になることがあります。
Fine-grained tokenを使う場合は、`mssfj/tdt` の **Contents: Read-only** 権限が必要です。
トークンをドキュメントやGitに保存しないでください。

### 必要な実験だけ取得する例：E159

```sh
python doc/experiment_archive_parts/download.py --list
python doc/experiment_archive_parts/download.py --only E159
python doc/experiment_archive_parts/restore.py --only E159
unzip -l doc/TDT-v6.0_E159_実験データ.zip
mkdir -p archive/extracted/E159
unzip doc/TDT-v6.0_E159_実験データ.zip -d archive/extracted/E159
```

ダウンロードしたパーツは `archive/doc/experiment_archive_parts/`、結合したZIPは `doc/` に保存されます。
`unzip -l` で内容を確認し、必要に応じて展開してください。
`--only E157 E159` のように複数実験を指定できます。ダウンロードと復元の両方に同じ指定を渡します。
E153〜E156は共通ZIPなので、`--only E154` の指定でも共通ZIPと初回失敗記録の両方を取得します。
一覧にないIDを指定すると、書き込み前に停止します。

### 全部取得する

```sh
python doc/experiment_archive_parts/download.py
python doc/experiment_archive_parts/restore.py
```

### 別ディスクへ保存する

```sh
python doc/experiment_archive_parts/download.py --only E159 --archive-dir /data/tdt-parts
python doc/experiment_archive_parts/restore.py --only E159 --archive-dir /data/tdt-parts
```

`--archive-dir` はパーツの保存・参照先です。復元ZIPの出力先は常にこのcloneの `doc/` です。
既に検証済みのパーツやZIPがある環境では、それらを再利用できます。

## 容量と中断時の扱い

| 対象 | パーツ | 復元ZIP | パーツとZIPを保持する容量（展開前） |
| --- | ---: | ---: | ---: |
| E159 | 約5.14 GiB | 約5.14 GiB | 約10.29 GiB |
| E153〜E156（失敗記録を含む） | 約12.86 GiB | 約12.86 GiB | 約25.73 GiB |
| 全23 ZIP | 約31.57 GiB | 約31.57 GiB | 約63.14 GiB |

ダウンロード中は最大約0.94 GiBの一時TARも使います。cloneの容量とZIP展開後の容量は別途必要です。
展開量は `unzip -l` で確認できます。必要な実験だけ指定すると容量を抑えられます。

ダウンロードはReleaseのサイズ・SHA256、TAR全体のSHA256、元の各パーツのサイズ・SHA256を検証します。
中断した場合は同じダウンロードコマンドを再実行してください。正しい既存パーツを再利用し、未完了の束を再取得します。
サイズ・SHA256が異なる既存パーツは上書きせず停止するので、そのファイルを別の場所へ退避してから再実行してください。
`.downloading` は未完了の一時ファイルで、再実行時に置き換わります。

復元は各パーツと結合後ZIPを検証します。正しい既存ZIPはスキップし、異なる既存ZIPは上書きしません。
復元が中断して `doc/*.zip.restoring` が残った場合は、その一時ファイルを退避または削除してから復元を再実行してください。
ZIP展開時の同名ファイルは `unzip` の確認に従って扱います。

## 保存内容と管理用情報

- `manifest.json`: 元のZIP・683パーツのサイズとSHA256。
- `release-assets.json`: 49個のRelease添付TARのサイズ・SHA256と元パーツの対応。
- `download.py`: 認証、実験選択、ダウンロード、検証、パーツの取り出し。
- `restore.py` / `archive_common.py`: 実験選択と元ZIPへの結合・検証。

これらの小さいファイルはGitで追跡し、Releaseにも添付しています。
GitHubの自動生成する「Source code (zip/tar.gz)」には退避データは含まれません。
データを手動で取得する場合は `release-assets.json` に従って必要な `archive-*-bundle-*.tar` をダウンロードし、
元のパーツを `archive/doc/experiment_archive_parts/` に配置してから復元してください。
スクリプトによる取得なら、TARの選択・検証・展開を自動で行います。

E132など従来の通常ZIPと、Gitが追跡していた `tdt_mnist/results/` のレポート・JSON・ログ・ソースは、
追加の[Releaseと復元手順](../repository_archive/README.md)で元のパスに復元できます。
配列・チェックポイント（NPZ/NPY/PT）の一次バイナリと初回失敗記録は退避ZIPから復元してください。
パーツは再生成できるキャッシュではありません。Release・添付ファイルを削除すると、このバックアップを失います。
復元ZIP、`archive/`、展開データは `.gitignore` の対象なので、利用後もGitへ再登録されません。
