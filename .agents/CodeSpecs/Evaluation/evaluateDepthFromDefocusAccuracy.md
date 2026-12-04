# evaluateDepthFromDefocusAccuracy 深度推定実行仕様書

## 目的・配置ファイル

- `src/convertC++/evaluateDepthFromDefocusAccuracy.cpp`の`main()`で、保存済み画像群と光学パラメータを読み込み、`DfD::FocalStack`へまとめて`DfD::depthFromDefocus()`へ入力する。
- 使用言語: C++17。今回の仕様は深度推定の呼び出しと戻り値の取得まで。正解深度との比較・精度指標の計算は含めない。
- 本仕様の配置先はユーザーが移動した`.agents/CodeSpecs/Evaluation/`。実装対象は引き続き、指定された上記C++ファイルとする。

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
- 読み込んだ画像と全光学パラメータを`focalStack`へ渡す。画像と合焦距離の順序は変更しない。
- `DfD::depthFromDefocus()`の戻り値は`depthMap`、`AIFImage`の順で取得する。取得した結果は`main()`内に保持し、今回の処理フローには表示・保存を追加しない。従来の読み込み内容の表示処理は、処理フロー5以降の新しい処理へ置き換える。
- 正常終了は0。読み込み、要素数照合、インスタンス作成、深度推定で発生した`std::exception`は標準エラーへ日本語メッセージを表示して1を返す。
- 物理的な値域の追加検証は行わず、既存Inputの読み込み契約を使用する。
- 推定に渡す画像・光学値・設定値は既存C++モジュールの前提条件を満たすものとする。既存`FocalStack`と`depthFromDefocus()`は入力チェックを行わないため、読み込み成功だけで物理的妥当性が保証されるとは扱わない。

|取得結果|C++型|shape|説明|
|---|---|---|---|
|`depthMap`|`Eigen::MatrixXd`|`(H, W)`|推定深度。光学パラメータと同じ実長単位で、本入力ではm|
|`AIFImage`|`Eigen::Tensor<double, 3>`|`(3, H, W)`|推定した全焦点RGB画像。チャネル優先形式|

## 使用関数

`src/convertC++/include/depthFromDefocus.hpp`で宣言され、`src/convertC++/modules/depthFromDefocus.cpp`で実装される既存関数を変更せず使用する。

```cpp
auto [images, imageFileNames] = DfD::Input::loadImagesFromDirectory(directoryPath, extension);
auto [focalLength, focusDistance, apertureDiameter, pixelSize] =
    DfD::Input::loadOpticalParametersFromDirectory(directoryPath);
```

前者は画像Tensorとファイル名、後者は焦点距離・合焦距離配列・開口径・画素幅の順に返す。I/O・JSONなどの不正は既存関数の例外を捕捉して表示する。

### DfD::FocalStack()

```cpp
const DfD::FocalStack focalStack(
    images, focalLength, focusDistance, apertureDiameter, pixelSize);
```

同ヘッダーの既存クラスを使用する。コンストラクタの引数は画像、焦点距離、合焦距離配列、開口径、画素幅の順。画像は`Eigen::Tensor<double, 4>`の`(K, 3, H, W)`、合焦距離は`Eigen::VectorXd`のK要素、残りの光学値は`double`。クラス内部での画像連結などの処理は既存実装に任せる。

### DfD::depthFromDefocus()

```cpp
const auto [depthMap, AIFImage] = DfD::depthFromDefocus(focalStack);
```

実装上の名前空間は`DfD`。`const DfD::FocalStack&`を入力し、`std::pair<Eigen::MatrixXd, Eigen::Tensor<double, 3>>`を返す。第1要素は深度マップ、第2要素はAIF画像。入力は変更しない。内部の初期化・最適化処理は既存実装をそのまま使用する。

探索範囲・反復回数などの設定は、同ヘッダーの`DfD::DfDDefaults`にある現在の値をそのまま使用し、今回の処理では上書きしない。

## 処理フロー

1. ファイル内で指定した画像ディレクトリと拡張子を取得する。
2. `DfD::Input::loadImagesFromDirectory()`で画像群とファイル名を取得する。
3. `DfD::Input::loadOpticalParametersFromDirectory()`で各光学パラメータを取得する。
4. 画像枚数と合焦距離の要素数が一致することを確認する。
5. 読み込んだ画像群と各光学パラメータを`DfD::FocalStack()`へ渡し、インスタンス`focalStack`を作成する。
6. `DfD::depthFromDefocus(focalStack)`を呼び出し、`depthMap`、`AIFImage`の順に戻り値を取得する。
7. 成功時は0、例外発生時はエラーメッセージを表示して1を返す。

## テスト方法

以下はコード実装後に実行する検証条件とする。今回は仕様書のみの変更で、テストコードは変更・実行しない。

- 個別テスト1（対象`DfD::FocalStack()`）: 既知の`(2, 3, 1, 2)`画像と2要素の合焦距離・共通光学値を直接渡し、格納された画像・光学値が入力と一致することを確認する。
- 個別テスト2（対象`DfD::depthFromDefocus()`）: 有効な光学条件と2×2画像で作成した実`FocalStack`を直接渡し、戻り値が深度マップ・AIF画像の2要素であり、型とshapeが上表に一致すること、入力が変更されないことを確認する。実クラスと実関数を使用し、差し替えは行わない。
- 統合テスト1（対象`main()`）: 2×2のJPEG画像2枚と有効な光学条件のJSONを用意し、実行ファイルを引数なしで起動する。読み込みから実`FocalStack`の作成・実深度推定まで完了し、終了コード0、標準エラーなしとなることを確認する。主処理からの読み込み内容表示は廃止するため、従来の標準出力全体との一致比較は使用しない。既存モジュール内の進捗表示は変更しない。
- 異常系テスト1〜5: 存在しないディレクトリ、対象画像なし、params.jsonなし、合焦距離の要素数不一致、不正なJSON。
- コマンドライン引数の個数チェックは廃止したため、引数不足・過剰テストは削除する。拡張子は固定設定になったため、空の拡張子は本main()の入力テスト対象外とする。
- `main()`のテストは既存の`src/other/test/evaluateDepthFromDefocusAccuracyTest.py`を更新する。既存テストの期待値は読み込み内容表示を前提としているため、そのまま新仕様の合否判定には使用しない。C++クラス・関数へ直接入力する個別テストは、`src/other/test/`内の対象別C++テストで行う。
- 最初の不合格で停止する。テスト用入力は`data/`配下の一時ディレクトリに作成・削除する。各ケースの作業ディレクトリ以下に、設定された相対パスと同じ構成で入力を準備する。既存の実写データは変更しない。

## 処理フロー目視チェックリスト

- [x] ファイル内の設定取得後、画像読み込み、光学パラメータ読み込みの順に実行する。
- [x] 既存Inputの戻り値を宣言どおりの順で受け取る。
- [x] 枚数照合後に、画像・焦点距離・合焦距離・開口径・画素幅の順で`DfD::FocalStack()`へ渡す。
- [ ] 作成した同じ`focalStack`を`DfD::depthFromDefocus()`へ渡し、深度マップ・AIF画像の順に受け取る。
- [ ] 従来の読み込み内容表示処理が処理フロー5・6に置き換わり、コードの処理フロー番号が仕様書と対応する。
- [x] 成功・失敗それぞれの終了処理があり、例外時に後続処理を実行しない。

## 事前確認・未検証事項

- 既存コードは処理フロー1〜4を実装済み。処理フロー4の後には`DfD::FocalStack`の作成が既に追加されているが、処理フロー番号のコメントは未対応。
- 新処理フロー6の深度推定呼び出しは未実装。既存コードの処理フロー5は読み込み内容の表示、処理フロー6は終了処理のまま。実装時には新仕様の処理フロー5〜7へ対応させる。
- 仕様書のみ更新し、C++コードおよびテストコードは今回変更していない。上記目視チェックの未達2項目はコード実装時の残作業であり、仕様書の不備やテスト合格として扱わない。
- 過去の読み込みのみの全6件合格・実画像5枚の読み込み確認は旧仕様に対する結果。今回追加した深度推定呼び出しの検証には流用しない。
- 新仕様の個別・統合・異常系テストは未実行。深度推定精度、画像形式の網羅的な検証、VS CodeのGUI上でのボタン操作も未検証。
