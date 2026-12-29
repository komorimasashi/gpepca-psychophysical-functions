# GP-ePCAによる心理物理関数の個人差分析

論文「心理物理関数の形として個人差を捉える」の図1〜11と表1〜5を再現するための匿名化データと解析コードを収録しています。

長方形の美的評定にはガウス過程回帰を、シャンプーボトルの一対比較にはガウス過程選好学習を用いて、参加者ごとの心理物理関数を推定します。得られた事後分布の集合にGP-ePCAを適用し、関数の形に現れる個人差を主成分として要約します。

## 論文

小森政嗣・石橋英朗・田中翔  
「心理物理関数の形として個人差を捉える――ガウス過程事後分布集合の主成分分析」

Masashi Komori, Hideaki Ishibashi, and Sho Tanaka  
*Characterizing Individual Differences through Psychophysical Function Shape: Principal Component Analysis of Gaussian Process Posterior Distributions*

『心理学評論』採択（2026年12月15日）。[論文の図11点](paper/figures/)

掲載年・巻号頁・DOIは、書誌情報の確定後に追記します。

## 図表の再現

[再現手順](REPRODUCING.md)　[データの仕様](DATA.md)　[図表とプログラムの対応](docs/reproduction_map.json)　[表の照合結果](results/table_comparison.csv)

以下はmacOSで観測データから図表を再現する例です。Python 3.12とChromeまたはChromiumを使います。実行すると `results/` 内のファイルが更新されます。収録した結果を残す場合は、リポジトリのコピーで実行してください。

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-recorded.txt
.venv/bin/python -m pip install --no-deps --target .mpl311 matplotlib==3.11.1
FIG8_MPL_DIR=.mpl311 .venv/bin/python scripts/reproduce.py
```

図8の描画にはMatplotlib 3.11.1を使います。ブラウザを使えない環境では、最後のコマンドに `--no-browser` を付けると、図6・7の数値検査を行い、PNG出力だけを省略します。

- 生成した図は `results/figures/`、論文の図は [paper/figures/](paper/figures/) にあります。
- [表の照合結果](results/table_comparison.csv) には丸め前の計算値、丸めた値、論文の掲載値を記録します。図表の基準値は検査にのみ用います。
- 保存した数値だけを確認する場合は、Python標準ライブラリで `python3 scripts/check_inputs.py` と `python3 scripts/check_saved_tables.py` を実行できます。
- 長方形は参加者番号1〜20、一対比較は共通の匿名ID S01〜S12を使います。氏名との対応表は含みません。

## ライセンスと引用

解析コードと利用ドキュメントには [MIT License](LICENSE) を適用します。観測データ・保存モデル・論文本文・掲載図版は、コード用MITライセンスの適用範囲に含みません。これらの再利用条件は別途確認してください。

本解析を用いた研究では、上記論文を引用してください。
