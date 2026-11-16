# evaluateDepthFromDefocusAccuracybyFocalStackNum 内部処理

親仕様: [評価コード仕様書](evaluateDepthFromDefocusAccuracybyFocalStackNum.md)

配置先は `src/evaluation/evaluateDepthFromDefocusAccuracybyFocalStackNum.py`。
親仕様の処理を個別に検証するため、以下の単純な処理単位へ分ける。
これらは評価スクリプト自身の読み込み・変換・条件選択であり、Depth from Defocusの補助アルゴリズムは変更しない。

## 呼び出し・入出力

|呼び出し|入力|出力・概要|親の処理フロー|
|---|---|---|---|
|`getEvaluationPaths()`|なし|プロジェクト直下を基準とする入力・出力の `Path` 2個。ディレクトリは作成しない|1|
|`validateImageFileNames(fileNames)`|ディレクトリ内の全通常ファイル名の `list[str]`|`params.json` を除外し、連番を検証した番号順の `list[str]`|2|
|`loadImages(inputDirectory, imageFileNames)`|`Path`、検証済みファイル名リスト|Pillowの `convert("RGB")` 後、`np.stack()` した `(N,H,W,3)` の配列。リサイズ・正規化はしない|3・4|
|`loadParameters(paramsPath)`|JSONの `Path`|`json.load()` で取得した辞書。ルートが辞書でなければ `TypeError`|5|
|`makeFullFocalStack(images, params)`|数値配列 `(N,H,W,3)`、光学パラメータ辞書|`transpose()` とfloat変換後に作成する全画像の `FocalStack`|6〜8|
|`selectFocalStack(fullFocalStack, K)`|`FocalStack`、2以上N以下の `int`|画像と合焦距離の先頭K要素をコピーした新しい `FocalStack`。元の配列を変更しない|11|
|`getOutputPaths(outputDirectory, K)`|出力先 `Path`、2以上の `int`|深度CSV・AIF PNGの `Path` 2個。ファイルを作成しない|13|
|`preparePNGImage(AIFImage)`|float配列 `(3,H,W)`、全値0〜255|転置と直接uint8変換によるRGB配列 `(H,W,3)`。保存しない|15の変換|
|`iterEstimates(fullFocalStack, outputDirectory)`|全画像の `FocalStack`、出力先 `Path`|K=2〜Nの順に `(K, depthMap, AIFImage, depthMapPath, AIFImagePath)` をyieldする。各Kで実際の `depthFromDefocus()` を1回実行。保存しない|9〜13|
|`evaluateDepthFromDefocusAccuracybyFocalStackNum()`|なし|固定データセットの全条件を実行してCSV・PNGを保存。戻り値なし|1〜16|

## 検証・例外

- ファイル名リストでは型違反・Noneを `TypeError`、命名規則外・欠番・追加ファイル・2枚未満を `ValueError` とする。
- 2026-11-16のユーザー承認により、親仕様の小文字 `.jpg` 限定を変更し、`IMG_[0-9]{4}.jpg` と `IMG_[0-9]{4}.JPG` の両方を許可する。元の拡張子を維持したまま画像番号で並べる。同じ番号が両拡張子で存在した場合も重複として拒否する。
- ディレクトリ内の追加サブディレクトリも通常入力ではないため、通常実行で `ValueError` とする。
- 画像はNが2以上、H・Wが1以上、Cが3。画像と合焦距離は有限値、画素値は0〜255。合焦距離は `(N,)`。光学値はfloat、有限かつ正。共通値の自動型変換は行わない。必要なJSONキーがなければ `ValueError`。
- JSON合焦距離は親仕様どおりfloat配列へ変換する。非数値要素は `TypeError`、shape・個数・数値条件違反は `ValueError`。
- 変換用のfloat型は精度を固定しない。型違反は `TypeError`、shape・数値条件違反は `ValueError`。新規の検証メッセージは日本語。
- 推定処理・ファイルI/Oの例外を握りつぶさず、後続条件へ進まない。

## テスト範囲

親仕様で指定されたテストファイルから上記の実コードをimportする。
既知入力による軸順、切り出し、命名、PNG用変換と、実推定を含む保存前までの条件反復を検証する。
H・Wは異なる小規模値を含め、行列の行・列は4以下とする。
ファイル生成、ディレクトリ作成、結果ログ保存、保存を含む主関数全体の実行はテスト中に行わない。
指定データセットがない場合の画像・JSON読み込み、およびCSV・PNG保存・上書き・全体実行は未検証とする。
既存ファイルの読み込みテストでは、全画素のRGB変換と番号順の対応、JSONの辞書内容も比較する。
実画像全体の行列は既存入力の読み込み確認に限って扱い、手計算用の既知計算・最適化テストは4行・4列以下に保つ。

## 目視チェック

- 親仕様の8項目を、主関数・ジェネレーター・上記処理単位の呼び出し順に照らして確認する。
- CSV保存、PNG変換・保存を完了した後でジェネレーターの次のKへ進む。
- 例外を捕捉して後続Kへ継続する処理を追加しない。

## 実データの確認と未検証項目

- 2026-11-16時点で指定入力ディレクトリとparams.jsonは存在する。画像は `IMG_0001.JPG` から `IMG_0005.JPG` の5枚、各RGB・1920×1280画素。親仕様の「指定ディレクトリは存在しない」という確認時点から状況が変わっている。
- 既存画像の読み込みとJSON辞書の読み込みは実ファイルで検証できる。実ファイルを書き換えて作るJSON不正・画像破損・画像サイズ不一致などのI/O異常系は未検証とする。
- 現在の `makeGaussianFullKernel()` は `(KHW,HW)` のNumPy配列を保持する。この実画像ではK=2の行列1個だけでも、一般的なfloat配列の1要素8バイトの場合、約96.6TB必要になる。リサイズは親仕様で禁止されているため追加しない。
- 実画像全体の推定・収束・精度評価、保存・上書き・出力先作成を含む全体実行は未検証。小規模実推定での入出力契約の合格と区別する。
- テスト中の書き込み禁止を優先し、テスト結果txtも作成しない。集計・各ケースの結果はターミナルへ表示する。
