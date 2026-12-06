# loadOpticalParametersFromDirectory 関数

## 目的・配置

指定ディレクトリ直下の`params.json`から光学パラメータを読み出す。ユーザー確認済みの戻り値を使用する。

- 宣言: `src/convertC++/include/depthFromDefocus.hpp`
- 実装: `src/convertC++/modules/depthFromDefocus.cpp`
- C++17、標準filesystem・fstream、既存依存のOpenCV FileStorageを使用する。

## 入出力

C++公開名は`DfD::loadOpticalParametersFromDirectory()`。[名前空間の共通仕様](DfDNamespace.md)を参照する。

```cpp
std::tuple<double, Eigen::VectorXd, double, double>
loadOpticalParametersFromDirectory(const std::string& directoryPath);
```

|項目|型|内容|
|---|---|---|
|directoryPath|const std::string&|ディレクトリへのパス。相対パスは作業ディレクトリ基準|
|戻り値0 focalLength|double|JSONの同名キーの数値|
|戻り値1 focusDistance|Eigen::VectorXd (K)|JSONの同名配列。元の順序を保持|
|戻り値2 apertureDiameter|double|JSONの同名キーの数値|
|戻り値3 pixelSize|double|JSONの同名キーの数値|

JSONルートはオブジェクト。4キーは必須。数値は整数・実数の両方を受け付け、focusDistanceの全要素も数値とする。余分なキーは使わない。単位・値は変換しない。既存の数値処理と同様、物理的な値域・焦点距離との大小関係・画像枚数との対応は呼び出し側が保証する。画像の読み込みやFocalStackの作成は行わない。

## 処理フロー

1. directoryPathへparams.jsonを結合し、ファイル内容を読み込む。
2. FileStorageでJSONを解析する。
3. ルート、必須キー、単一値と配列要素の数値型を確認する。
4. focusDistanceを元の順序でEigen::VectorXdへ格納する。
5. focalLength、focusDistance、apertureDiameter、pixelSizeの順で返す。

## 例外

全て`std::runtime_error`。メッセージ末尾のパスは入力ディレクトリとparams.jsonを結合した文字列。

|条件|メッセージ|
|---|---|
|ファイルなし・読み出し失敗|光学パラメータファイルを読み込めません: パス|
|JSON解析失敗・ルートがオブジェクト以外|光学パラメータのJSONが不正です: パス|
|必須キーがない|必須パラメータがありません: キー|
|単一値が数値以外・focusDistanceが配列以外・要素が数値以外|パラメータの型が不正です: キー|

## テスト

`src/other/test/loadOpticalParametersFromDirectoryTest.cpp`のmainで実関数を直接呼び出し、最初の不合格で停止する。型と4戻り値を検証する。値比較はrtol=0、atol=1e-4。専用の新規一時ディレクトリをdata/test_inputs/loadOpticalParametersFromDirectory配下に作り、その実行で作成したものだけを削除する。モックは使用しない。

- 個別1: 整数・実数・指数表記を含むJSONから4戻り値と配列順を既知値で確認する。
- 統合1: 返却値を実FocalStackへ直接渡し、各光学プロパティの保持を確認する。
- 異常系1: params.jsonなし。
- 異常系2: JSON構文不正。
- 異常系3〜6: 各必須キーを1個ずつ欠落させる。
- 異常系7〜9: 各単一数値キーを文字列にする。
- 異常系10: focusDistanceを単一数値にする。
- 異常系11: focusDistanceの1要素を文字列にする。
- 異常系12: ルートを配列にする。

例外型と日本語メッセージを完全一致で比較する。入力文字列が保持されることも確認する。C++署名で表現できないNone・引数型違反は対象外。

## 目視チェック

- [ ] params.jsonのパスを構築してからファイルを読み込んでいる。
- [ ] JSON解析後、必須キー・型を確認してから値を取り出している。
- [ ] 配列を反復順にVectorXdへ格納している。
- [ ] 4戻り値を確認済みの順序で返している。

## 検証環境

既存画像読み込み関数と同じCLT clang++、arm64、Eigen、OpenCVを使用する。新しい外部依存は追加しない。
