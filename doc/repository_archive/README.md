# 軽量cloneと退避データの復元

残っていた `tdt_mnist/results/` の全追跡ファイルと、リポジトリ内の追跡ZIP/PDFは、
[Release `repository-data-20261007`](https://github.com/mssfj/tdt/releases/tag/repository-data-20261007)
へ退避しました。元のパス・バイト数・SHA256と保存ファイルの対応は `manifest.json` に記録しています。
Gitの全ブランチ・タグからこれらとPython実行キャッシュを除き、過去履歴も整理しています。
MNISTデータ、ソース、Markdown資料はGitに残しています。

E133〜E159で以前から退避されていた大容量の一次バイナリは、引き続き
[従来のReleaseと復元手順](../experiment_archive_parts/README.md)を使用します。
今回の結果アーカイブは整理直前にGitが追跡していたファイルを保存しています。
従来のZIPだけに入っているNPZ/NPY/PTなどを重複して含めたものではありません。

## 新しいVast.ai環境

Python 3.11以降と、非公開リポジトリ `mssfj/tdt` を読み取れるGitHub認証が必要です。
スクリプトの依存はPython標準ライブラリだけです。

```sh
gh auth login --hostname github.com --git-protocol https --web
gh auth setup-git
git clone --branch dev --single-branch https://github.com/mssfj/tdt.git
cd tdt
python doc/repository_archive/restore.py --list
```

`main` と `dev` の既存の役割は維持しています。最新の実験コードは `dev` を指定してください。
認証は `GH_TOKEN` / `GITHUB_TOKEN`、GitHub CLI、既存のHTTPS Git認証の順で利用します。
Fine-grained tokenでは、このリポジトリの **Contents: Read-only** 権限が必要です。
SSHのclone認証だけではReleaseを取得できない場合があります。

## 必要な結果だけ復元する

`--list` が表示するIDを `--only` に渡します。IDは実験番号の推測ではなく一覧から選びます。

```sh
python doc/repository_archive/restore.py --only results-e71-v60-20260920
```

この例は `tdt_mnist/results/e71-v60-20260920/` を元のパスに復元します。
`--only ID1 ID2` で複数指定できます。ZIP/PDFも一覧に元のパスが表示され、
対応する `document-...` IDを指定すれば元のファイル名で復元できます。
ZIPはZIPのまま復元します。内容は `unzip -l` で確認してから、必要な場所へ展開してください。

```sh
# 今回退避した全結果と全ZIP/PDFを復元（履歴バックアップは含まない）
python doc/repository_archive/restore.py --all

# キャッシュと復元先を別ディスクにする
python doc/repository_archive/restore.py --only results-e71-v60-20260920 \
  --cache-dir /data/tdt-cache --destination /data/tdt-restored

# ネットワークを使わず、保存済みアーカイブと各ファイルを検証する
python doc/repository_archive/restore.py --all --verify-only
```

標準のキャッシュは `archive/repository-cache/`、復元先はこのcloneのルートです。
`--destination /data/tdt-restored` なら、その下に `tdt_mnist/results/...` や `doc/...` ができます。
実行スクリプトが元の相対パスを参照する場合は、cloneのルートに復元してください。
Markdown内の退避PDF・結果画像へのリンクも、元のパスへ復元すると再び使えます。

一覧のMiBはダウンロードする圧縮ファイルの容量です。キャッシュと展開後の容量の両方が必要です。
展開後の正確なバイト数は、manifest内の各 `files[].bytes` を合計してください。

今回の退避は実験結果168ディレクトリとZIP/PDF106ファイル、合計24,297ファイルです。
データアーカイブは合計約5.22 GiB、整理前のGit履歴bundleは約4.00 GiBです。
履歴のダウンロードは `--all` に含まれません。

## 整合性と中断後の再開

Release側のサイズ・SHA256、ダウンロードファイルのSHA256、TAR内の全ファイルのサイズ・SHA256を検証します。
TAR内のパスや通常ファイルであることも確認し、検証が完了してから復元します。
同じ内容の既存ファイルは再利用し、異なる既存ファイルは上書きせず停止します。
そのファイルを別の場所に保管してから同じコマンドを再実行してください。
復元した結果・ZIP/PDFは `.gitignore` の対象です。

通信が中断したら同じコマンドを再実行します。検証済みのキャッシュは再ダウンロードしません。
未完了の `.downloading` は再取得時に置き換わります。途中からのバイト単位の再開は行いません。
展開中の `.restoring` が残った場合は、その一時ファイルを退避または削除して再実行してください。
Releaseのバックアップ添付を削除しないでください。

## 整理前のGit履歴を復元する

履歴整理前の全ローカル参照（`main`、`dev`、当時のReleaseタグを含む）は、
同じReleaseの `before-cleanup.bundle.partNNN` に512 MiB以下のパーツとして保存しています。
これは新しいcloneとは別のディレクトリに復元するためのバックアップです。

```sh
python doc/repository_archive/restore.py --history
python - <<'PY'
import hashlib
import json
from pathlib import Path

manifest = json.loads(Path('doc/repository_archive/manifest.json').read_text())
history = manifest['history']
target = Path('archive/before-cleanup.bundle')
with target.open('xb') as output:
    for part in history['parts']:
        source = Path('archive/repository-cache') / part['name']
        with source.open('rb') as stream:
            while data := stream.read(1024 * 1024):
                output.write(data)
assert target.stat().st_size == history['bundle_bytes']
with target.open('rb') as stream:
    assert hashlib.file_digest(stream, 'sha256').hexdigest() == history['bundle_sha256']
print('Git bundle size and SHA256 verified')
PY
git bundle verify archive/before-cleanup.bundle
git clone --mirror archive/before-cleanup.bundle /data/tdt-before-cleanup.git
# 当時mainはremote-tracking refだけだったため、通常のブランチ名も作る
git --git-dir=/data/tdt-before-cleanup.git branch main refs/remotes/origin/main
git clone --branch dev /data/tdt-before-cleanup.git /data/tdt-before-cleanup
```

結合にはパーツと同程度の追加容量、履歴のcloneとcheckoutにも別途容量が必要です。
上記の結合先が既にある場合は上書きしません。検証して利用するか、別名へ保管してください。
`git clone --mirror` によってbundle内の全参照を復元し、そこから必要なブランチをcheckoutできます。

履歴整理前の古いcloneを更新するときは、未コミット作業と未送信コミットを保管し、新規cloneしてください。
古い履歴をmerge・pushすると大容量データを再導入するため、作業差分だけを新しいcloneへ移してください。
旧コミットIDと整理後のIDの対応は、同じRelease添付の `commit-map.txt` で確認できます。
