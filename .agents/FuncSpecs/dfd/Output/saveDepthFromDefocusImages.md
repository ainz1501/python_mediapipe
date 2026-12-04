# saveDepthFromDefocusImages 関数仕様書

## 目的・配置

`depthFromDefocus()`が返す深度マップとAIF画像を画像へ変換し、引数で指定されたディレクトリ直下に保存する。

- 公開名: `dfd::Output::saveDepthFromDefocusImages()`。
- `dfd`は既存ヘッダーの`namespace dfd = DfD;`による別名。宣言・実装は`DfD::Output`に配置する。
- 共通の名前空間の扱いは[DfDNamespace.md](../DfDNamespace.md)を参照する。
- 宣言先: `src/convertC++/include/depthFromDefocus.hpp`。
- 実装先: `src/convertC++/modules/depthFromDefocus.cpp`。
- 使用言語: C++17。Eigen、OpenCV、標準filesystemを使用する。
- 実装段階: 保存主関数は仕様作成済み・未実装。`DfD::Output::_makeDepthColorImage()`は詳細実装済み。

## 入出力

```cpp
void saveDepthFromDefocusImages(
    const Eigen::MatrixXd& depthMap,
    const Eigen::Tensor<double, 3>& AIFImage,
    const std::string& directoryPath);
```

|項目|型・shape|内容|
|---|---|---|
|`depthMap`|`const Eigen::MatrixXd&`、`(H, W)`|`depthFromDefocus()`の第1戻り値。全要素が有限かつ正の深度、単位m|
|`AIFImage`|`const Eigen::Tensor<double, 3>&`、`(3, H, W)`|同関数の第2戻り値。RGBのチャネル優先画像、画素値は有限のdoubleで[0,255]|
|`directoryPath`|`const std::string&`|空でない保存ディレクトリ。呼び出し側では`data/`配下を指定する。相対パスは作業ディレクトリ基準|
|戻り値|`void`|成功時は正常終了。失敗時は例外を送出する|

AIF画像と深度マップの高さ・幅は1以上で一致する。入力は変更しない。入力画像配列はチャネル優先形式を保ち、保存直前の内部画像としてのみ`(H, W, 3)`形式へ変換する。

## 設定値と保存結果

ユーザーの指定により、表示範囲は`DfD::DfDDefaults::nearDepth`と`farDepth`を呼び出し時に取得して使用する。値はmで、有限かつ`0 < nearDepth < farDepth`。関数の先頭で読み取った値を、1回の保存処理全体で使用する。画像ごとの最小値・最大値による自動調整は行わない。

|保存名|内容|保存形式|
|---|---|---|
|`AIFImage_0001.png`|全焦点RGB画像|8bit、3チャネル、H×W|
|`depthColor_0001.png`|深度をTURBOカラーマップで可視化した画像|8bit、3チャネル、H×W|

- 保存するのは上表のPNG2枚。グレースケール画像・CSV・カラーバー・別の設定ファイルは出力しない。
- 保存ディレクトリがなければ、親ディレクトリも含めて作成する。
- 連番は1から検索し、2枚で同じ番号を使用する。最低4桁のゼロ埋めとし、10000以降も桁を切り詰めない。
- 片方でも同名のディレクトリエントリが存在する番号は使用しない。ファイル・ディレクトリ・シンボリックリンクを含み、リンク先が存在しない場合も予約済みとする。両方が未使用の最小番号で保存し、既存データは上書きしない。
- 同一保存先へ同時に書き込む複数呼び出しの排他制御は今回の仕様に含めない。通常の逐次呼び出しで連番を決定する。
- 途中で保存に失敗した場合、既に作成できた画像は削除せず例外を返す。次回は残った画像の番号も使用済みとして扱う。2枚の一括保存を保証する処理は行わない。

## 画像変換

### AIF画像

`(3, H, W)`の各画素を取り出し、内部RGB画像`cv::Mat(CV_8UC3)`の座標`(y,x)`へ`[R,G,B]`の順に格納する。doubleからuint8への変換は小数部を切り捨てる。例えば`[10.9,20.1,30.8]`は`[10,20,30]`となる。値域違反は入力エラーとし、画像ごとの正規化は行わない。

この内部画像を`cv::cvtColor(..., cv::COLOR_RGB2BGR)`でBGRに変換し、`cv::imwrite()`へ渡す。軸の並べ替えは画素座標によるコピーで行い、Eigen TensorのメモリをHWCと見なして直接ラップしない。

### 深度カラー画像

数値計算とカラーマップ適用は補助関数[`_makeDepthColorImage()`](_makeDepthColorImage.md)へ分離する。

```cpp
const auto [depthColorImage, colorIndexMatrix, turboColorMap] =
    DfD::Output::_makeDepthColorImage(depthMap, nearDepth, farDepth);
```

第1戻り値はRGBの`(3,H,W)`、第2戻り値は実際に使用した色インデックスを保持する`Eigen::MatrixXi`の`(H,W)`、第3戻り値はTURBOを適用した直後のBGR画像を保持するuint8 Tensorの`(3,H,W)`。主関数は第1戻り値を保存に使用し、テスト確認用の第2・第3戻り値は追加保存しない。近い距離をTURBOの高いインデックス、遠い距離を低いインデックスに割り当てる。有限かつ正で表示範囲外の深度は端の色へ制限する。変換式・丸め・範囲条件は補助関数仕様に記載する。

保存時に各画素をBGRの`cv::Mat(CV_8UC3)`へコピーする。出力画像の高さ・幅と画素位置は入力深度マップと同じにする。

## 処理フロー

1. `DfDDefaults`から`nearDepth`と`farDepth`を取得する。
2. 保存先文字列、入力のshape・値域・対応関係、表示範囲の条件を確認する。
3. `_makeDepthColorImage(depthMap, nearDepth, farDepth)`を呼び出し、深度カラー画像、色インデックス行列、TURBO適用直後のBGR画像の順で取得する。
4. AIF画像の各画素を取り出し、内部RGB画像へuint8で格納する。
5. `cv::cvtColor()`でAIF画像を保存用のBGR画像へ変換する。
6. 深度カラー画像の各画素を取り出し、保存用のBGR画像へ格納する。
7. `std::filesystem::create_directories()`で保存ディレクトリを用意する。
8. 連番を1から順に取り出し、2枚の保存先がどちらも未使用になる番号を選ぶ。
9. `cv::imwrite()`でAIF画像、深度カラー画像の順に保存し、各呼び出しの戻り値を確認する。
10. 両画像の保存に成功したら正常終了する。

入力チェックはディレクトリ作成や保存より前に完了させる。失敗した時点で例外を送出し、後続の処理を実行しない。

## 例外

|条件|例外・日本語メッセージ|
|---|---|
|保存先文字列が空|`std::invalid_argument`: 保存ディレクトリは空にできません|
|深度マップの高さまたは幅が0|`std::invalid_argument`: 深度マップの高さと幅は1以上にしてください|
|AIF画像のチャネル数が3以外|`std::invalid_argument`: AIF画像のチャネル数は3にしてください|
|AIF画像の高さ・幅と深度マップが不一致|`std::invalid_argument`: AIF画像と深度マップの高さ・幅が一致しません|
|AIF画像に非有限値、または[0,255]外の値がある|`std::invalid_argument`: AIF画像は0以上255以下の有限値にしてください|
|深度に非有限値、または0以下の値がある|`std::invalid_argument`: 深度マップは正の有限値にしてください|
|表示範囲のいずれかが非有限値、または`0 < nearDepth < farDepth`に違反|`std::invalid_argument`: 表示範囲は0より大きい有限値でnearDepthよりfarDepthを大きくしてください|
|ディレクトリの作成・走査・保存先状態の取得に失敗|`std::runtime_error`: 保存ディレクトリを使用できません: パス|
|画像変換でOpenCV例外が発生|`std::runtime_error`: 保存用画像を生成できません|
|`imwrite()`がfalseを返す、または保存時にOpenCV例外が発生|`std::runtime_error`: 画像を保存できません: ファイルパス|

C++の参照・型付き引数を使用するため、PythonのNoneや異なる型を渡す実行時テストは対象外。複数条件を同時に不正にした入力の検証順はテスト対象にしない。

## 呼び出し例

```cpp
const auto [depthMap, AIFImage] = dfd::depthFromDefocus(focalStack);
dfd::Output::saveDepthFromDefocusImages(
    depthMap, AIFImage, "data/outputs/evaluation/evaluateDepthFromDefocusAccuracy");
```

呼び出し元の変更は別途実装時に行う。本関数内では深度推定を呼び直さない。

## テスト方法

`src/other/test/saveDepthFromDefocusImagesTest.cpp`の`main()`から、実関数へ入力を直接渡して全ケースを順に実行する。最初の不合格で停止する。補助関数・OpenCVの差し替えは行わない。入力準備として公開設定の`DfDDefaults`へ既知の表示範囲を設定し、終了後に元の値へ戻すことは通常の設定操作とする。

- 個別テスト1: `nearDepth=1`、`farDepth=3`、深度`[[1,2,3]]`と`(3,1,3)`のAIF画像を入力する。AIFの各RGB画素`[[255,0,0],[10.9,20.1,30.8],[0,128,255]]`に対し、保存PNGをRGBで読み戻した値が`[[255,0,0],[10,20,30],[0,128,255]]`と完全一致する。深度カラーのRGB期待値は補助関数仕様の既知値と比較する。入力不変、H×W、PNGの8bit3チャネルも確認する。
- 個別テスト2: 空の保存先から2回呼び出し、0001と0002の2組が生成され、最初の2枚の内容が変わらないことを確認する。
- 個別テスト3: 0001はAIF画像側だけを事前作成し、0002を選ぶことを確認する。深度カラー側だけが存在する場合も別ケースとして確認する。ディレクトリやリンクも使用済みとして扱うケースを追加する。
- 個別テスト4: 存在しない親ディレクトリを指定し、階層作成とPNG2枚の保存を確認する。
- 個別テスト5: 異なる正しい`DfDDefaults`の表示範囲で呼び出し、呼び出し時の設定値が深度カラー画像へ反映されることを確認する。
- 統合テスト1: 小さい有効入力を実`depthFromDefocus()`へ渡し、その戻り値をそのまま本関数へ入力する。生成されるPNG2枚の型・shapeと、AIF画像の変換結果・補助関数の色変換結果との一致を確認する。数値的な深度推定精度のテストとは区別する。
- 異常系テスト: 例外表の各入力条件を1項目ずつ不正にし、型・日本語メッセージと保存が始まっていないことを確認する。高さ0・幅0、shapeの高さ・幅不一致、AIF値の下限・上限違反、NaN・無限大、深度0・負値、表示範囲0・負値・同値・逆転・非有限値をそれぞれ別ケースとする。
- I/O異常系: 保存先に通常ファイルを指定する。実際に書き込みできないテスト用ディレクトリを用意できる環境では書き込み失敗も確認する。実環境で再現できないI/O失敗や途中失敗は、理由付きで未検証とし、モックで通過させない。

テスト入力と生成画像は`data/test_inputs/saveDepthFromDefocusImages/`配下の専用一時ディレクトリを使用する。実行結果はプロジェクト共通規則に従って`data/test_results/saveDepthFromDefocusImages/`へ保存する。画像はOpenCVで読み戻す際にBGRからRGBへ変換して、期待値と同じ形式で比較する。PNGの整数画素値とファイル名は完全一致で判定する。

## 目視チェックリスト

- [ ] 宣言・実装が`DfD::Output`にあり、小文字別名`dfd::Output`から参照できる。
- [ ] 全入力チェック後に補助関数を呼び出し、保存先の作成・書き込みを行う。
- [ ] AIF画像の軸変換とRGBからBGRへの変換が保存前に行われる。
- [ ] 深度の数値変換は補助関数に任せ、同じ呼び出しで取得した表示範囲を渡し、RGBカラー画像・色インデックス行列・TURBO適用直後のBGR画像の順に受け取る。
- [ ] 2枚の保存先をまとめて確認してから、共通の連番を決める。
- [ ] AIF画像、深度カラー画像の順に保存し、各結果を確認してから次へ進む。
- [ ] 例外時には後続処理へ進まず、保存済み画像は削除しない。

## 仕様根拠

- 既存ヘッダーの`depthFromDefocus()`は、深度マップ`(H, W)`とAIF画像`(C, H, W)`をこの順で返す。
- 既存ヘッダーには`DfD::Output`と小文字の名前空間別名`dfd`がある。
- ローカルOpenCV 4.9の`imgcodecs.hpp`は8bit単一チャネルおよびBGR3チャネル画像の保存、`imgproc.hpp`は`applyColorMap()`と`COLORMAP_TURBO`を提供している。

## 実装準備・検証状況

- 既存コードとの差分: 保存主関数は未実装。上記目視チェック7項目は保存主関数の実装時に確認する。
- 補助関数`_makeDepthColorImage()`は実装済み。個別4件・異常系19件の全23件合格。保存主関数のコード・テストは未作成で、PNG保存を含む動作検証は未実行。
- 未確定の必須事項はなし。保存範囲・PNG2枚・連番保存はユーザーの回答に基づく。関数名、ファイル名形式、TURBO、入力検証・例外・丸め・失敗時の扱いは本仕様で定める設計上の選択。
- `cv::cvtColor()`と`cv::applyColorMap()`を使うため、既存の`opencv_core`・`opencv_imgcodecs`に加えて`opencv_imgproc`をリンクする。補助関数実装時にVS CodeビルドタスクとCode Runner設定へリンク指定を追加済み。
