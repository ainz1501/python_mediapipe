# loadImagesFromDirectory 関数

## 目的・配置

指定ディレクトリ直下の画像を拡張子で選び、RGBの画像群へまとめる。ユーザーが確認した仕様に従う。

- 宣言: `src/convertC++/include/depthFromDefocus.hpp`
- 実装: `src/convertC++/modules/depthFromDefocus.cpp`
- 言語: C++17。標準filesystemとOpenCV imgcodecsを使用する。

## 入出力

C++公開名は`DfD::Input::loadImagesFromDirectory()`。[名前空間の共通仕様](DfDNamespace.md)を参照する。

```cpp
std::pair<Eigen::Tensor<double,4>, std::vector<std::string>> loadImagesFromDirectory(
    const std::string& directoryPath, const std::string& extension);
```

|項目|型・shape|契約|
|---|---|---|
|directoryPath|std::string|画像ディレクトリへのパス。相対パスは作業ディレクトリ基準|
|extension|std::string|png、.png、JPG等。先頭のドットは省略可能、ASCII大文字小文字は区別しない|
|戻り値.first|Eigen::Tensor<double,4>、(K,3,H,W)|ファイル名の辞書順。チャネル順RGB、整数画素値をdoubleで0〜255のまま保持|
|戻り値.second|std::vector<std::string>、K個|各画像に対応する拡張子付きファイル名。ディレクトリ部分を含めず、元の大文字小文字を保持。要素kは画像kに対応|

内部では(K,H,W,C)へ読み込み、最後に軸順を(K,C,H,W)へ変換して返す。結果はFocalStackへ直接渡せる。本関数内ではFocalStackを生成しない。

非再帰で通常ファイルだけを対象とする。辞書順は`filename().string()`の比較で、10.pngは2.pngより前。読み込みは`cv::imread(...,cv::IMREAD_COLOR)`とし、グレー画像も3チャネルへ変換し、アルファは除外する。OpenCVが適用するEXIFの向きに従う。全画像は読み込み後の高さ・幅が同じであること。正規化・リサイズはしない。

## 処理フロー

1. 拡張子を小文字へ変換し、先頭のドットを補う。
2. ディレクトリ直下を走査し、拡張子が一致する通常ファイルを収集する。
3. ファイル名の辞書順に並べ、対象が0枚なら例外を送出する。
4. 各画像をBGRで読み込み、最初の画像に合わせて出力Tensorを用意し、後続画像のサイズを確認する。
5. 各画素をRGB順のdouble値として(K,H,W,3)へ格納する。
6. 読み込み順にファイル名を配列へ格納する。
7. shuffle()で画像を(K,C,H,W)へ変換して所有Tensorに評価し、画像Tensorとファイル名配列をこの順で返す。

## 例外

|条件|例外・日本語メッセージ|
|---|---|
|extensionが空|std::invalid_argument: 拡張子は空にできません|
|ディレクトリなし、通常ファイルのパス、走査失敗|std::runtime_error: 画像ディレクトリを開けません: パス|
|対象0枚|std::runtime_error: 指定した拡張子の画像がありません: 拡張子|
|画像デコード失敗|std::runtime_error: 画像を読み込めません: ファイルパス|
|画像サイズ不一致|std::runtime_error: 画像サイズが一致しません: ファイルパス|

今回確認されたI/Oの失敗を明示的に検出する。既存の数値関数の入力検証を追加・変更しない。

## テスト

`src/other/test/loadImagesFromDirectoryTest.cpp`のmainで全12ケースを順に実行し、最初の不合格で停止する。実関数・OpenCVを使用し、置換・モックは使用しない。画像は専用の`data/test_inputs/loadImagesFromDirectory/`配下の新規一時ディレクトリへ生成し、そのケースの全入力を表示する。既存ファイルは変更しない。

- 個別1: 2×1のカラーPNGを2.png→10.pngの作成順で保存し、辞書順10→2のRGB配列を全要素比較。別拡張子・サブディレクトリを除外する。
- 個別2: ドットなしの大文字拡張子と大文字ファイル拡張子を読み込む。
- 個別3: 1×2グレーPNGをRGBの同値3チャネルとして比較。
- 個別4: 1×2 RGBA PNGでアルファ除外とRGB順を比較。
- 個別5: 均一RGB値のJPGを読み込み、JPEG圧縮のため元色との差は各成分3以下とする。
- 統合1: 個別1の結果を直接実FocalStackへ渡し、画像・連結行列・画像枚数の対応を固定値で比較する。
- 異常系1〜6: 存在しないパス、通常ファイルのパス、対象0枚、破損画像、画像サイズ違い、空拡張子について例外型・日本語メッセージを比較する。

PNGとチャネル変換は整数値の完全一致で確認する。戻り値型、shape、有限性・[0,255]も確認する。全正常系と統合テストでファイル名配列を固定期待値と比較し、Kとの対応、拡張子・大文字小文字の保持、ディレクトリ部分の除外を確認する。入力文字列は保持する。Python固有のNone・型違反はC++の署名上の対象外。

## 目視チェック

- [ ] 拡張子の統一後にファイル選択している。
- [ ] 直下ファイルの収集後、辞書順に並べてから読み込んでいる。
- [ ] 読み込み失敗とサイズ違いを検出してから画素を格納している。
- [ ] BGRからRGBへ対応させ、軸順をK,H,W,Cとしている。
- [ ] 全画像の格納後、同じ読み込み順のファイル名配列を組み立てている。
- [ ] 最後にshuffle()の結果を所有Tensorへ評価し、Tensor・ファイル名配列の順で返している。

## ビルド

ローカルOpenCVは`/opt/homebrew/Cellar/opencv/4.9.0_7.reinstall`。include/opencv4とlibを指定し、opencv_imgcodecs・opencv_coreをリンクする。libはrpathにも登録する。VS Codeのビルド・Code Runner・IntelliSense設定を合わせる。

Xcode選択側はライセンス未同意で起動不能だったため、利用可能な`/Library/Developer/CommandLineTools/usr/bin/clang++`と同ディレクトリ配下のMacOSX SDKを使用する。OpenCVの通常リンク先`/opt/homebrew/opt/opencv`も存在しないため、実行時は`DYLD_LIBRARY_PATH=/opt/homebrew/Cellar/opencv/4.9.0_7.reinstall/lib`を設定する。Code Runnerは自動で指定する。HomebrewやXcodeのシステム設定は変更しない。

VS Codeタスク・Code Runner・IntelliSenseは`-arch arm64`を明示し、Rosetta起動時もIntel側を選ばないようにする。
