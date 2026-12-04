# _makeDepthColorImage 関数仕様書

## 目的・配置

深度マップを表示範囲に応じて8bitの色インデックスへ変換し、TURBOカラーマップを適用したRGB画像を作成する。[保存主関数](saveDepthFromDefocusImages.md)の数値変換を担当する補助関数であり、ファイル保存は行わない。

- 宣言: `src/convertC++/include/depthFromDefocus.hpp`。
- 実装: `src/convertC++/modules/depthFromDefocus.cpp`。
- 名前空間: `DfD::Output`。`dfd::Output`でも参照可能。
- C++17、Eigen、OpenCV imgprocを使用する。`std::uint8_t`のため`<cstdint>`、`std::tuple`のため`<tuple>`を使用する。
- 実装段階: 詳細実装済み。専用C++テストで個別4件・異常系19件を検証済み。

## 入出力

```cpp
std::tuple<Eigen::Tensor<std::uint8_t, 3>, Eigen::MatrixXi,
           Eigen::Tensor<std::uint8_t, 3>> _makeDepthColorImage(
    const Eigen::MatrixXd& depthMap,
    double nearDepth,
    double farDepth);
```

|項目|型・shape|条件|
|---|---|---|
|`depthMap`|`const Eigen::MatrixXd&`、`(H,W)`|H・Wは1以上。全要素は有限かつ正。単位m|
|`nearDepth`|`double`|表示範囲の近端。有限かつ正、単位m|
|`farDepth`|`double`|表示範囲の遠端。有限かつnearDepthより大きい、単位m|
|第1戻り値: `depthColorImage`|`Eigen::Tensor<std::uint8_t,3>`、`(3,H,W)`|RGB順の8bitカラー画像|
|第2戻り値: `colorIndexMatrix`|`Eigen::MatrixXi`、`(H,W)`|各画素の丸め済み色インデックス。全要素が0〜255の整数|
|第3戻り値: `turboColorMap`|`Eigen::Tensor<std::uint8_t,3>`、`(3,H,W)`|処理フロー4でTURBOを適用した直後のBGR順の8bitカラー画像。画像配列の共通規則に従い、返却時の軸順はチャネル優先とする|

入力は変更しない。`DfDDefaults`は直接読まず、主関数が取得した範囲を引数で受け取る。

戻り値はRGBカラー画像、色インデックス行列、TURBO適用直後のBGRカラー画像の順とする。`colorIndexMatrix(y,x)`は処理フロー3で実際に計算し、`cv::applyColorMap()`へ渡した値を保持する。`turboColorMap`は同じ呼び出しで生成されたBGR画像をコピーして保持する。テスト用に後から再計算・再適用した値ではない。戻り値は内部の一時的なOpenCV画像の寿命に依存しない所有データとする。

第1・第3戻り値のチャネル対応は`depthColorImage(c,y,x) == turboColorMap(2-c,y,x)`。どちらも同じ画素位置を表す。

```cpp
const auto [depthColorImage, colorIndexMatrix, turboColorMap] =
    DfD::Output::_makeDepthColorImage(depthMap, nearDepth, farDepth);
```

## 計算と前提条件

まず深度zを`[nearDepth,farDepth]`へ制限して`zClipped`とする。各画素の色インデックスgを次式で求める。

\[
g=\operatorname{lround}\left(255\frac{farDepth-zClipped}{farDepth-nearDepth}\right)
\]

- `std::clamp()`と`std::lround()`を使用する。丸めは最も近い整数、ちょうど中間の場合は0から遠い方向。インデックスは0〜255。
- 近端以下の有効深度は255、遠端以上の有効深度は0になる。範囲外でも有限かつ正なら入力エラーにせず端の色で表示する。
- 深度0・負値・NaN・無限大は範囲外の有効深度とは区別して入力エラーとする。
- `cv::applyColorMap(...,cv::COLORMAP_TURBO)`へ渡す内部画像はH×Wの`CV_8UC1`。カラー結果はBGR順のチャネル優先Tensor`turboColorMap`へコピーして保持し、RGBへ対応させた別のTensorも作成する。
- 最終的なRGB画素値はインデックス0で`[48,18,59]`、128で`[164,252,60]`、255で`[122,4,3]`。カラー画像とインデックス行列は、どちらも深度値そのものではない。

## 処理フロー

1. 深度マップのshape・値、nearDepth・farDepthの条件を確認する。
2. H×Wの8bit単一チャネル画像と、H×Wの整数行列`colorIndexMatrix`を初期化する。
3. 深度マップの各画素を取り出し、表示範囲へ制限して色インデックスを計算し、同じ値を単一チャネル画像と`colorIndexMatrix`へ格納する。
4. `cv::applyColorMap()`でTURBOカラーマップを適用し、生成したBGR画像を`(3,H,W)`のuint8 Tensor`turboColorMap`へ格納する。
5. `(3,H,W)`のuint8 Tensorを初期化し、カラー画像の各BGR画素をRGBのチャネル順へ対応させて格納する。
6. 作成したRGB Tensor、`colorIndexMatrix`、`turboColorMap`の順で組み立てて返す。

## 例外

- 高さまたは幅が0: `std::invalid_argument`、`深度マップの高さと幅は1以上にしてください`。
- 深度に非有限値または0以下がある: `std::invalid_argument`、`深度マップは正の有限値にしてください`。
- 表示範囲が有限かつ`0 < nearDepth < farDepth`でない: `std::invalid_argument`、`表示範囲は0より大きい有限値でnearDepthよりfarDepthを大きくしてください`。
- OpenCV画像処理例外: `std::runtime_error`、`保存用画像を生成できません`。

## テスト方法

`src/other/test/_makeDepthColorImageTest.cpp`の`main()`から全テストを実行する。実関数へ直接入力し、OpenCVや補助関数を差し替えない。最初の不合格で停止する。

- 個別テスト1: `depthMap=[[1,2,3]]`、near=1、far=3。第2戻り値を期待行列`[[255,128,0]]`と直接比較する。第1戻り値の期待RGB画像は画素順に`[[122,4,3],[164,252,60],[48,18,59]]`、第3戻り値の期待BGR画像は`[[3,4,122],[60,252,164],[59,18,48]]`。戻り値が3要素で、型・shapeがそれぞれ`(3,1,3)`、`(1,3)`、`(3,1,3)`に一致すること、全戻り値の全要素と入力不変を確認する。
- 個別テスト2: `depthMap=[[0.5,4]]`、near=1、far=3。期待インデックス行列は`[[255,0]]`、期待RGBは`[[122,4,3],[48,18,59]]`、期待BGRは`[[3,4,122],[59,18,48]]`。表示範囲外の正の深度が両端のインデックス・色になることを確認する。
- 個別テスト3: 2×2の深度`[[1,3],[3,1]]`、near=1、far=3。期待インデックス行列は`[[255,0],[0,255]]`。全戻り値について上下左右の画素位置を全要素比較し、第1・第3戻り値のRGB/BGRチャネル対応も確認する。
- 個別テスト4: `depthMap=[[1.5,2,2.5]]`、near=1、far=3。丸め前は`[[191.25,127.5,63.75]]`となるため、第2戻り値を`[[191,128,64]]`と完全一致で比較する。小数部の切り下げ・ちょうど0.5の切り上げ・0.5超の切り上げを確認する。RGBの固定期待値は`[[251,129,34],[164,252,60],[40,188,235]]`。
- 異常系テスト: 高さ0・幅0、深度0・負値・NaN・正負の無限大、nearまたはfarの0・負値・非有限値、near=far・near>farを1項目ずつ不正にしたケースで例外型・メッセージを確認する。
- OpenCVの内部エラーを実入力で再現できない場合は未検証と明記し、差し替えで再現しない。

整数画像・インデックス行列の比較は完全一致。全正常系で3要素の戻り値の型・shapeを確認し、色インデックス行列の全要素の0〜255と、第1・第3戻り値のRGB/BGRチャネル対応を確認する。期待行列は固定値として記述し、テスト内で対象の変換式を再実装して期待値を生成しない。結果ファイルは`data/test_results/_makeDepthColorImage/`に共通規則で保存する。統合テストは主関数側で実施する。

## 目視チェックリスト

- [x] 入力チェックの後に単一チャネル画像と色インデックス行列を初期化している。
- [x] 深度の範囲制限、インデックス算出、カラーマップ適用の順になっている。
- [x] 同じ計算結果をカラーマップ用の単一チャネル画像と色インデックス行列へ格納し、返却のための再計算を行っていない。
- [x] TURBOを実際に適用したBGR画像をチャネル優先Tensorへ格納し、返却用にカラーマップを再適用していない。
- [x] OpenCVのBGR結果をRGBのチャネル優先Tensorへ格納している。
- [x] 保存処理やDfDDefaultsの読み取りを含めず、RGB Tensor・色インデックス行列・BGR Tensorの順に返している。

## 検証状況

- 事前確認: 対象関数は宣言・実装とも存在せず、目視チェック6項目は未実装。
- 完了確認: 仕様の処理フロー1〜6に対応する実装を確認し、目視チェック6/6項目達成。
- C++構文チェック、既存VS Codeタスクに基づくビルドに成功。OpenCV 4.9で個別4/4件・異常系19/19件、全23件合格。RGB/BGRの既知値も対象C++環境で確認済み。
- OpenCVの内部例外を実入力で再現する検証は未実施。該当時の日本語runtime_error変換は実装済みだが、テストの合格数には含めない。
- 保存主関数の実装後、`saveDepthFromDefocusImagesTest.cpp`で実深度推定からPNG保存までの統合1件を検証済み。
