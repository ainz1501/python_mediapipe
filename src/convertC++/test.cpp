#include "include/depthFromDefocus.hpp"
#include <iostream>
#include <string>

int main() {
    // 入力準備: 指定ディレクトリ直下のJPG画像を読み込む。
    const std::string directoryPath =
        "data/inputs/focalStacks/focusRange_1.00-1.40m_step_0.10m";
    const auto [images, filenames] = loadImagesFromDirectory(directoryPath, ".JPG");

    // 画像配列は画素値を表示せず、shape (K, C, H, W)だけを表示する。
    std::cout << "images shape (K, C, H, W): ("
              << images.dimension(0) << ", " << images.dimension(1) << ", "
              << images.dimension(2) << ", " << images.dimension(3) << ")\n";

    // ファイル名配列を画像と同じ読み込み順で表示する。
    std::cout << "filenames:\n";
    for (const auto& filename : filenames) {
        std::cout << filename << '\n';
    }
    return 0;
}
