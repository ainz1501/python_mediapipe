#include "include/depthFromDefocus.hpp"

#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>

int main() {
    // 処理フロー 1: ファイル内で指定した画像ディレクトリ、拡張子、出力ディレクトリを取得する。
    // 入出力先を変更する場合は次の設定を編集する。相対パスはプロジェクト直下を基準とする。
    const std::string directoryPath = "data/inputs/focalStacks/focusRange_1.00-1.40m_step_0.10m";
    const std::string extension = "jpg";
    const std::string outputDirectoryPath = "data/outputs/evaluation/evaluateDepthFromDefocusAccuracy";

    try {
        // 処理フロー 2: DfD::Input::loadImagesFromDirectory()で画像群とファイル名を取得する。
        const auto [images, imageFileNames] =
            DfD::Input::loadImagesFromDirectory(directoryPath, extension);

        // 処理フロー 3: DfD::Input::loadOpticalParametersFromDirectory()で各光学パラメータを取得する。
        const auto [focalLength, focusDistance, apertureDiameter, pixelSize] =
            DfD::Input::loadOpticalParametersFromDirectory(directoryPath);

        // ===== 入力チェック開始 =====
        // 処理フロー 4: 画像枚数と合焦距離の要素数が一致することを確認する。
        if (images.dimension(0) != focusDistance.size()) {
            throw std::invalid_argument("画像枚数と合焦距離の要素数が一致しません");
        }
        // ===== 入力チェック終了 =====

        // 処理フロー 5: 読み込んだ画像群と各光学パラメータをDfD::FocalStack()へ渡し、インスタンスfocalStackを作成する。
        const DfD::FocalStack focalStack(images, focalLength, focusDistance, apertureDiameter, pixelSize);
        std::cout << "Input OK" << std::endl;

        // 処理フロー 6: DfD::depthFromDefocus(focalStack)を呼び出し、depthMap、AIFImageの順に戻り値を取得する。
        const auto [depthMap, AIFImage, GSSiterationMap] = DfD::depthFromDefocus(focalStack);
        std::cout << "DfD OK" << std::endl;

        // 処理フロー 7: DfD::Output::saveDepthFromDefocusImages(depthMap, AIFImage, outputDirectoryPath)を呼び出し、指定出力ディレクトリにAIF画像と深度マップのTURBOカラー画像を保存する。
        DfD::Output::saveDepthFromDefocusImages(depthMap, AIFImage, outputDirectoryPath);

        // 処理フロー 8: 両画像の保存成功時は0、例外発生時はエラーメッセージを表示して1を返す。
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "評価処理エラー: " << error.what() << '\n';
        return 1;
    }
}
