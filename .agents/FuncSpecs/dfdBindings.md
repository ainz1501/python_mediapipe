# dfd_cpp Pythonバインディング

## 目的・配置

C++のdepthFromDefocus.hppで宣言された全ての自由関数と、それらの呼び出しに必要なFocalStackをPythonへ公開する。ユーザー指定によりGaussian重み生成の公開名も`_makeGaussianWeight`とする。

- バインディング: `src/convertC++/bindings.cpp`
- 型スタブ: `src/convertC++/dfd_cpp.pyi`
- 既存の表示プログラム: `src/other/test.py`
- 専用テスト: `src/other/test/dfdBindingsTest.py`
- 出力: `src/convertC++/dfd_cpp.cpython-312-darwin.so`（現在のPython 3.12 arm64環境。生成物はコミットしない）

## 公開契約

- モジュール名は`dfd_cpp`。DfD直下の自由関数は先頭のアンダーバーを含めC++と同名で直下に公開する。`depthFromDefocus`はそのままの名前とする。
- Inputの3関数は`dfd_cpp.Input`に同名で公開する。Outputは空のサブモジュールとする。
- 旧名`makeGaussianWeight`は公開しない。直接のPython呼び出し元も`_makeGaussianWeight`へ更新する。
- 引数名・順序・戻り値の個数はヘッダと一致させる。pair・tupleはPythonのtuple、文字列vectorはlist[str]、Eigen行列・ベクトル・TensorはNumPy配列へ変換する。
- Tensorの軸順はC++と同じCHW/KCHW。配列のC/F配置によって軸を入れ替えない。必要に応じてpybind11がdtype・メモリ配置を変換する。
- FocalStackのコンストラクタ、全公開プロパティ、makeAllImage()・getFlattenedImage()を公開する。プロパティを変更した際の連結行列等の自動再計算は追加しない。
- 既定引数はモジュール初期化時のC++既定値を登録する。Pythonで異なる値を用いる場合は該当引数を明示する。既定値変数をPythonへ公開する作業は対象外。
- 数値計算・物理的な入力条件は既存C++仕様をそのまま使用し、新たな計算や入力検証は追加しない。pybind11による型・次元数の検証とC++例外の標準変換を使用する。
- .pyiは同じ公開名・引数・戻り値構造を宣言する。Input/Outputは補完用の名前空間として記述する。

## 処理フロー

1. Eigen行列・TensorとSTLの変換ヘッダを読み込む。
2. FocalStackのコンストラクタ・プロパティ・メソッドを登録する。
3. DfD直下の全自由関数を引数名・既定引数付きで登録する。
4. Input/Outputを作成し、Inputの全関数を登録する。

## 検証

- 構文確認、.soビルド、実モジュールのimportの順で実行する。
- ヘッダの全自由関数・クラスのメソッドと公開名を対応付け、未登録・旧名がないことを検証する。
- 全関数・コンストラクタ・メソッドを実際に呼ぶ。4以下の小規模な既知入力で、戻り値個数・型・shape・既知値または有限性や値域等の既存不変条件を比較する。許容誤差はrtol=0、atol=1e-4。
- C/F配置・非連続スライスでTensor軸順と全要素の保持を確認する。
- Inputの実画像ファイル・params.json読み込みと仮想画像生成を確認する。専用の新規一時ディレクトリをdata/test_inputs/dfdBindings配下に作り、その実行が作成したものだけを削除する。
- 型違反・Tensor次元違反のTypeError、既存I/O例外を確認する。モック・差し替えを使用しない。
- スタブの全公開名・引数名を実バインディングと比較し、既存のtest.pyが新しい公開名を呼べることを確認する。
- テスト中に使用する.soは新規ビルドした実装とし、全合格後に通常の.soを更新する。C++の計算本体は変更しない。

## 目視チェック

- [ ] 変換ヘッダを登録処理より前に読み込んでいる。
- [ ] FocalStackを自由関数より前に登録している。
- [ ] 関数ポインタ・引数名・既定値の登録がヘッダの宣言順と対応している。
- [ ] Inputの関数をサブモジュールへ登録し、処理の置き換えを行っていない。
