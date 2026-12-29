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

| 対象 | ライセンス |
|---|---|
| 解析・作図・検査のコード、可視化ツール、利用文書 | [MIT License](LICENSE) |
| [実験データと輪郭復元係数](data/)、[解析結果](results/)、[論文の図1〜11](paper/figures/) | [CC BY 4.0（表示 4.0 国際）](https://creativecommons.org/licenses/by/4.0/deed.ja) |

`data/shape/` のRコードとREADMEにもMITを適用します。[図表とプログラムの対応表](docs/reproduction_map.json)の照合用の数値には、解析結果と同じくCC BY 4.0を適用します。

データや図版は、営利目的を含め、改変・再配布できます。共有時は著作者と出典を示し、ライセンスへのリンクを添えてください。改変した場合は、その旨を明記してください。[CC BY 4.0の全文](LICENSES/CC-BY-4.0.txt)を同梱しています。

図1の出典表示例

> 小森政嗣・石橋英朗・田中翔「心理物理関数の形として個人差を捉える」[図1](https://github.com/komorimasashi/gpepca-psychophysical-functions/blob/main/paper/figures/golden_within_gp_posteriors.pdf)（[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)）

研究で利用する際は、上記論文の引用をお願いします。実験データについては[各実験の出典](DATA.md)もご参照ください。
