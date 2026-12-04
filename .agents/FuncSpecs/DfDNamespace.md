# Depth from Defocus C++版の名前空間

## 目的・配置

ユーザー指定に従い、`src/convertC++/include/depthFromDefocus.hpp`と`src/convertC++/modules/depthFromDefocus.cpp`の公開APIを`DfD`へまとめる。Python版は対象外。

## 公開名

- `DfD::Input::loadImagesFromDirectory()`。
- `DfD::Output`は既存実装では空の名前空間。保存APIの追加仕様は[`saveDepthFromDefocusImages()`](saveDepthFromDefocusImages.md)と補助関数[`_makeDepthColorImage()`](_makeDepthColorImage.md)に従う。現段階は仕様作成のみで、関数宣言・実装の追加は未実施。
- それ以外の既存関数は`DfD`直下に置く。光学パラメータ読み込みは`DfD::loadOpticalParametersFromDirectory()`、主処理は`DfD::depthFromDefocus()`。
- クラスは`DfD::FocalStack`。関連する既定値は`DfD::DfDDefaults`。
- 既存の引数・戻り値・既定値・計算処理・例外・画像軸順は保持する。ヘッダ末尾で`namespace dfd = DfD;`を宣言し、小文字の別名からも同じ公開APIを参照できるようにする。
- 各関数のアルゴリズム・処理フロー・目視チェックは既存の同名仕様書を適用する。この文書はC++公開名の共通仕様として優先する。

## 変更フロー

1. ヘッダのクラス・既定値・関数宣言をDfDへまとめ、画像読み込み宣言だけInputへ入れ、Outputを用意する。
2. 実装を対応する名前空間へまとめる。
3. 直接の呼び出し元を修飾名へ更新する。

## 検証

- 既存C++テスト22ファイルを新しい公開名で構文確認・ビルド・実行し、全ケースの数値・型・shape・例外を確認する。
- `src/convertC++/test.cpp`も新しい公開名でビルドする。ユーザー編集のデモであり、数値精度の合格判定には用いない。
- ヘッダを別翻訳単位からincludeし、InputとOutputへの名前空間別名宣言と、公開関数・クラス・既定値の参照がコンパイルできることを確認する。
- 名前空間の囲みを除くモジュール本文の一致を検証し、計算処理が変更されていないことを確認する。

## 目視チェック

- [ ] includeを名前空間の外に置いている。
- [ ] 画像読み込みだけをInputへ置き、光学パラメータ読み込みはDfD直下へ戻している。
- [ ] ヘッダの宣言と実装の名前空間が対応している。
- [ ] 呼び出し元で新しい修飾名を使用している。

## 既存テストの不一致への対応

名前空間変更前からoptimizeDepthMap()は4要素tupleを返すが、専用テストは3要素tupleを期待しており、static_assertで構文チェックが失敗していた。後続のユーザー依頼により専用テストと同名仕様書を4要素へ合わせ、第4戻り値MSEも固定期待値と比較する。実装の計算処理は変更しない。専用テストを含む22ファイル全体を再検証する。

## 小文字の名前空間別名

`dfd`は新しい実装ではなく`DfD`そのものの別名とする。`dfd::_makeGaussianWeight()`、`dfd::FocalStack`、`dfd::Input`、`dfd::Output`、`dfd::DfDDefaults`が使用できる。既存の`DfD::`表記も保持する。

- 宣言手順: ヘッダでDfDを閉じた後、グローバルスコープに別名を宣言する。
- 検証: 別翻訳単位からヘッダを読み、関数ポインタ・クラスの型・既定値のアドレスが両表記で同一であることをstatic_assertで確認する。Input・Outputの参照と、小文字の別名を使った関数呼び出しも構文確認する。
- 目視: 別名宣言がDfDの外側にあり、ヘッダだけの追加で計算本体を変更していないことを確認する。
- この別名追加では数値アルゴリズムを変更しないため、既存22テストの数値ケースの再実行は行わない。
