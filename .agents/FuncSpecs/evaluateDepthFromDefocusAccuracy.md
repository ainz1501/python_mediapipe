# evaluateDepthFromDefocusAccuracy 入力読み込み仕様書

## 目的・配置ファイル

- `src/convertC++/evaluateDepthFromDefocusAccuracy.cpp`の`main()`で、保存済み画像群と光学パラメータを読み込む。
- 使用言語: C++17。今回は読み込みと内容表示まで。深度推定・精度評価は別途実装する。

## 入力・出力

```cpp
const std::string directoryPath = "data/inputs/focalStacks/focusRange_1.00-1.40m_step_0.10m";
const std::string extension = "jpg";
```

- `main()`内の`directoryPath`と`extension`で入力先と拡張子を指定し、コマンドライン引数は使用しない。入力先の変更時はこの2行を編集して再ビルドする。
- VS Codeの既存Code Runnerまたは`C++: run active file`で実行する。相対パスの基準は作業ディレクトリ（通常はプロジェクト直下）。入力先は`data/`配下を指定する。
- 同じディレクトリの`params.json`から`focalLength`、`focusDistance`、`apertureDiameter`、`pixelSize`を取得する。
- 画像はRGBのdouble型Tensor `(K, 3, H, W)`、値域[0,255]。ファイル名は辞書順。正規化・リサイズはしない。
- 焦点距離、合焦距離、開口径はm、画素幅はm/pixel。JSON内の値・単位・合焦距離の配列順を保持する。
- 合焦距離の要素数は画像枚数Kと一致する。合焦距離配列は画像ファイル名の辞書順に対応するものを用意する。
- 標準出力へshape、辞書順のファイル名と対応する合焦距離、共通光学パラメータを表示する。数値表示は有効数字17桁。
- 正常終了は0。読み込み例外、要素数不一致は標準エラーへ日本語メッセージを表示して1を返す。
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

1. ファイル内で指定した画像ディレクトリと拡張子を取得する。
2. `DfD::Input::loadImagesFromDirectory()`で画像群とファイル名を取得する。
3. `DfD::Input::loadOpticalParametersFromDirectory()`で各光学パラメータを取得する。
4. 画像枚数と合焦距離の要素数が一致することを確認する。
5. shape、共通光学パラメータ、各ファイル名と対応する合焦距離を表示する。
6. 成功時は0、例外発生時はエラーメッセージを表示して1を返す。

## テスト方法

`src/other/test/evaluateDepthFromDefocusAccuracyTest.py`から実行ファイルを引数なしでsubprocess実行し、終了コード・標準出力・標準エラーを期待値と比較する。実装の差し替えは行わない。テストの実行にはPillowを利用できる`.venv/bin/python`を使用する。

- 統合テスト1: 2×2のJPEG画像2枚と既知のJSONを用い、引数なしの起動、shape・辞書順・全光学値とファイル名の対応を確認する。
- 異常系テスト1〜5: 存在しないディレクトリ、対象画像なし、params.jsonなし、合焦距離の要素数不一致、不正なJSON。
- コマンドライン引数の個数チェックは廃止したため、引数不足・過剰テストは削除する。拡張子は固定設定になったため、空の拡張子は本main()の入力テスト対象外とする。
- 個別テストはなし。対象は`main()`であり、実Inputと接続した統合・異常系テストを行う。
- 最初の不合格で停止する。テスト用入力は`data/`配下の一時ディレクトリに作成・削除する。各ケースの作業ディレクトリ以下に、設定された相対パスと同じ構成で入力を準備する。既存の実写データは変更しない。

## 処理フロー目視チェックリスト

- [x] ファイル内の設定取得後、画像読み込み、光学パラメータ読み込みの順に実行する。
- [x] 既存Inputの戻り値を宣言どおりの順で受け取る。
- [x] 枚数照合後に、画像と同じ順序で合焦距離を取り出して表示する。
- [x] 成功・失敗それぞれの終了処理があり、例外時に後続処理を実行しない。

## 事前確認・未検証事項

- 今回の事前確認: 設定取得の1項目が新仕様と不一致。読み込み順・戻り値受け取り・対応付け・終了処理について、残り3項目は達成済み。
- 完了確認: 4/4項目達成。構文チェック・既存VS Codeタスクによるビルド成功。統合1件・異常系5件の全6件合格。
- 追加の実データ起動確認: 既存VS Code実行タスクと同じコマンド・作業ディレクトリ・環境で、引数なし起動が成功。既存JPEG画像5枚のshape `(5, 3, 1280, 1920)`、辞書順のファイル名、全光学パラメータと合焦距離の表示が期待値と一致。
- 深度推定・精度評価は今回の範囲外。画像形式の網羅的な検証、VS CodeのGUI上でのボタン操作は未検証。
