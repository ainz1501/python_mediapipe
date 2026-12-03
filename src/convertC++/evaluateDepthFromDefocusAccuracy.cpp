#include "include/depthFromDefocus.hpp"

#include <exception>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>

int main(int argc, char* argv[]) {
    // ===== 入力チェック開始 =====
    // 処理フロー 1: 引数の個数を確認し、画像ディレクトリと拡張子を取得する。
    if (argc != 3) {
        std::cerr << "使用方法: " << argv[0] << " <画像ディレクトリ> <拡張子>\n";
        return 1;
    }
    const std::string directoryPath = argv[1];
    const std::string extension = argv[2];
    // ===== 入力チェック終了 =====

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

        // 処理フロー 5: shape、共通光学パラメータ、各ファイル名と対応する合焦距離を表示する。
        std::cout << std::setprecision(17)
                  << "画像shape (K, C, H, W): (" << images.dimension(0) << ", "
                  << images.dimension(1) << ", " << images.dimension(2) << ", "
                  << images.dimension(3) << ")\n"
                  << "焦点距離 [m]: " << focalLength << '\n'
                  << "開口径 [m]: " << apertureDiameter << '\n'
                  << "画素幅 [m/pixel]: " << pixelSize << '\n';
        for (Eigen::Index k = 0; k < images.dimension(0); ++k) {
            std::cout << "画像: " << imageFileNames[static_cast<std::size_t>(k)]
                      << ", 合焦距離 [m]: " << focusDistance(k) << '\n';
        }

        // 処理フロー 6: 成功時は0、例外発生時はエラーメッセージを表示して1を返す。
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "読み込みエラー: " << error.what() << '\n';
        return 1;
    }
}
