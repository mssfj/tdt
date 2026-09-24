# E129：後半比較に対する統計resetの影響
2026-09-24。E71 seed0 CE-bestを共通親とし、E126のrms/exact_same/exact_independent×reset/carryの6条件を各30秒。推論条件、B8192/radius.01、beta .9/.99、nested32、選択S/独立guard G、短時間予算はE126と同一。carryのみ親evidenceのfirst/second/tを全層復元（t653）、bias補正も継続。これは統計を条件とする再開比較であり親の乱数やlayer位置の完全継続ではない。
データ乱数1265000+seed、候補乱数1266000+seedを両条件で合わせる。全条件同じ4×8192非復元サンプル。主比較seed0、実行順rms reset/carry、same carry/reset、independent reset/carry（順序効果を完全除去したものではない）。全16層既存数値監査後、継承tensorの完全一致と次回EMAのNumPy独立参照一致を確認し再復元する。resetは全統計0。初期checkpointに統計を保存。
主指標は5秒ごとのvalidation CE最小checkpoint（親含む）。終端も報告。追加のstep64時点を保存・validation評価し、同じ64更新の副比較を固定する（主checkpoint選択にも含む）。時間予算で64未到達なら欠測、延長しない。全stepの実変更座標/方向と採否を保存して再構成監査し、全層tが初期t+更新回数に一致することを確認。準備/監査時計外、validation/保存は時計内。testなし。
carryのCE-bestが同方式resetより高精度かつ低CE、親より+0.04pp以上かつ低CEなら、有望方式のreset/carryだけデータ順seed1/2を各30秒追加。各追加順でcarryがresetより高精度/低CEかつ親精度以上を要求。未達なら長時間延長なし。carryの正当性やreset無影響を、非改善から証明しない。方法×resetの相互作用、初期/終端/固定stepの差を記述する。
親SHA256と依存ソースを実行前に凍結。既存E105の結果を参照するが異なるデータ順/方式の結果を合算しない。E123（E122親）の行正規化比較や全ての過去後半実験への一般化はしない。結果・独立監査・報告・ZIP/SHA256を保存。新しい最終方式の採択やtest利用はない。
