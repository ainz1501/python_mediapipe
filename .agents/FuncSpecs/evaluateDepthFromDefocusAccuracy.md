# evaluateDepthFromDefocusAccuracy 入力読み込み仕様書

## 目的・配置ファイル

- `src/convertC++/evaluateDepthFromDefocusAccuracy.cpp`の`main()`で、保存済み画像群と光学パラメータを読み込む。
- 使用言語: C++17。今回は読み込みと内容表示まで。深度推定・精度評価は別途実装する。

## 入力・出力

```sh
./evaluateDepthFromDefocusAccuracy data/inputs/focalStacks/<画像ディレクトリ> jpg
```

- 引数は画像ディレクトリ、拡張子の2つ。相対パスは実行時の作業ディレクトリを基準とする。入力先は`data/`配下を指定する。
- 同じディレクトリの`params.json`から`focalLength`、`focusDistance`、`apertureDiameter`、`pixelSize`を取得する。
- 画像はRGBのdouble型Tensor `(K, 3, H, W)`、値域[0,255]。ファイル名は辞書順。正規化・リサイズはしない。
- 焦点距離、合焦距離、開口径はm、画素幅はm/pixel。JSON内の値・単位・合焦距離の配列順を保持する。
- 合焦距離の要素数は画像枚数Kと一致する。合焦距離配列は画像ファイル名の辞書順に対応するものを用意する。
- 標準出力へshape、辞書順のファイル名と対応する合焦距離、共通光学パラメータを表示する。数値表示は有効数字17桁。
- 正常終了は0。引数の個数違反、読み込み例外、要素数不一致は標準エラーへ日本語メッセージを表示して1を返す。
- 物理的な値域の追加検証は行わず、既存Inputの読み込み契約を使用する。

## 使用関数

`src/convertC++/include/depthFromDefocus.hpp`で宣言され、`src/convertC++/modules/depthFromDefocus.cpp`で実装される既存関数を変更せず使用する。

```cpp
auto [images, imageFileNames] = DfD::Input::loadImagesFromDirectory(directoryPath, extension);
auto [focalLength, focusDistance, apertureDiameter, pixelSize] =
    DfD::Input::loadOpticalParametersFromDirectory(directoryPath);
```

前者は画像Tensorとファイル名、後者は焦点距離・合焦距離配列・開口径・画素幅の順に返す。I/O・JSONなどの不正は既存関数の例外を捕捉して表示する。

## 処理フロー

1. 引数の個数を確認し、画像ディレクトリと拡張子を取得する。
2. `DfD::Input::loadImagesFromDirectory()`で画像群とファイル名を取得する。
3. `DfD::Input::loadOpticalParametersFromDirectory()`で各光学パラメータを取得する。
4. 画像枚数と合焦距離の要素数が一致することを確認する。
5. shape、共通光学パラメータ、各ファイル名と対応する合焦距離を表示する。
6. 成功時は0、例外発生時はエラーメッセージを表示して1を返す。

## テスト方法

`src/other/test/evaluateDepthFromDefocusAccuracyTest.py`から実行ファイルをsubprocessで実行し、終了コード・標準出力・標準エラーを期待値と比較する。実装の差し替えは行わない。

- 統合テスト1: 2×2のPPM画像2枚と既知のJSONを用い、shape・辞書順・全光学値とファイル名の対応を確認する。
- 異常系テスト1〜3: 引数不足、引数過剰、空の拡張子。
- 異常系テスト4〜8: 存在しないディレクトリ、対象画像なし、params.jsonなし、合焦距離の要素数不一致、不正なJSON。
- 個別テストはなし。対象は`main()`であり、実Inputと接続した統合・異常系テストを行う。
- 最初の不合格で停止する。テスト用入力は`data/`配下の一時ディレクトリに作成・削除する。

## 処理フロー目視チェックリスト

- [x] 引数取得後、画像読み込み、光学パラメータ読み込みの順に実行する。
- [x] 既存Inputの戻り値を宣言どおりの順で受け取る。
- [x] 枚数照合後に、画像と同じ順序で合焦距離を取り出して表示する。
- [x] 成功・失敗それぞれの終了処理があり、例外時に後続処理を実行しない。

## 事前確認・未検証事項

- 事前確認: 対象は空ファイルで、上記4項目はすべて未実装。
- 完了確認: 4項目すべて達成。構文チェック・ビルド成功。統合1件、異常系8件の全9件合格。
- 深度推定・精度評価は今回の範囲外。実写データと画像形式の網羅的な検証は行わない。
