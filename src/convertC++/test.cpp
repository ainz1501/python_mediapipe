#include "include/depthFromDefocus.hpp"
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <filesystem>
#include <iostream>
#include <stdexcept>

int main() {
    // 入力準備: 1〜3の整数値を持つ3×3の深度マップ（単位m）。
    Eigen::MatrixXd depthMap(3, 3);
    depthMap << 1, 2, 3,
                3.5, 1.5, 2.5,
                2, 3, 0.1;
    const double nearDepth = 1.0;
    const double farDepth = 3.0;

    // 実関数へ入力し、RGB画像・色インデックス行列・BGR画像を受け取る。
    const auto [depthColorImage, colorIndexMatrix, turboColorMap] =
        DfD::Output::_makeDepthColorImage(depthMap, nearDepth, farDepth);

    // RGB画像をチャネル別に表示する。uint8_tは文字扱いを避けて整数へ変換する。
    const char* rgbNames[] = {"R", "G", "B"};
    std::cout << "depthColorImage (RGB, C,H,W) = ("
              << depthColorImage.dimension(0) << ',' << depthColorImage.dimension(1)
              << ',' << depthColorImage.dimension(2) << ")\n";
    for (Eigen::Index c = 0; c < depthColorImage.dimension(0); ++c) {
        Eigen::MatrixXi channelImage(depthColorImage.dimension(1), depthColorImage.dimension(2));
        for (Eigen::Index y = 0; y < channelImage.rows(); ++y) {
            for (Eigen::Index x = 0; x < channelImage.cols(); ++x) {
                channelImage(y, x) = static_cast<int>(depthColorImage(c, y, x));
            }
        }
        std::cout << "C=" << c << " (" << rgbNames[c] << ")\n"
                  << channelImage << "\n\n";
    }

    // 色インデックス行列を表示する。
    std::cout << "colorIndexMatrix (H,W) = (" << colorIndexMatrix.rows()
              << ',' << colorIndexMatrix.cols() << ")\n"
              << colorIndexMatrix << "\n\n";

    // TURBO適用直後のBGR画像をチャネル別に整数で表示する。
    const char* bgrNames[] = {"B", "G", "R"};
    std::cout << "turboColorMap (BGR, C,H,W) = ("
              << turboColorMap.dimension(0) << ',' << turboColorMap.dimension(1)
              << ',' << turboColorMap.dimension(2) << ")\n";
    for (Eigen::Index c = 0; c < turboColorMap.dimension(0); ++c) {
        Eigen::MatrixXi channelImage(turboColorMap.dimension(1), turboColorMap.dimension(2));
        for (Eigen::Index y = 0; y < channelImage.rows(); ++y) {
            for (Eigen::Index x = 0; x < channelImage.cols(); ++x) {
                channelImage(y, x) = static_cast<int>(turboColorMap(c, y, x));
            }
        }
        std::cout << "C=" << c << " (" << bgrNames[c] << ")\n"
                  << channelImage << "\n\n";
    }
    // 画像表示用: RGBのCHW Tensorを、OpenCV用BGRのHWC画像へ変換する。
    cv::Mat bgrImage(static_cast<int>(depthColorImage.dimension(1)),
                     static_cast<int>(depthColorImage.dimension(2)), CV_8UC3);
    for (int y = 0; y < bgrImage.rows; ++y) {
        for (int x = 0; x < bgrImage.cols; ++x) {
            auto& pixel = bgrImage.at<cv::Vec3b>(y, x);
            for (int c = 0; c < 3; ++c) {
                pixel[c] = depthColorImage(2 - c, y, x);
            }
        }
    }

    // 最近傍補間で各画素を拡大し、色を混ぜずにPNGへ保存する。
    cv::Mat displayImage;
    cv::resize(bgrImage, displayImage, cv::Size(600, 600), 0, 0, cv::INTER_NEAREST);
    const std::filesystem::path outputPath =
        "data/outputs/_makeDepthColorImage/depthColorImage.png";
    std::filesystem::create_directories(outputPath.parent_path());
    if (!cv::imwrite(outputPath.string(), displayImage)) {
        throw std::runtime_error("深度カラー画像を保存できません");
    }
    return 0;
}
