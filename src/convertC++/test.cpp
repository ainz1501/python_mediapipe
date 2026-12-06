#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>

int main() {
    // 入力準備: 焦点スタック用の画像を1枚読み込む。
    const std::string inputPath =
        "data/inputs/focalStacks/focusRange_1.00-1.40m_step_0.10m/IMG_0001.JPG";
    const cv::Mat original = cv::imread(inputPath, cv::IMREAD_COLOR);
    if (original.empty()) {
        throw std::runtime_error("画像を読み込めません: " + inputPath);
    }

    // 幅640・高さ480へリサイズする。縮小用の面積補間を明示する。
    cv::Mat resized;
    cv::resize(original, resized, cv::Size(640, 480), 0, 0, cv::INTER_AREA);

    // 元画像とリサイズ画像を実寸のまま左右に並べ、上にサイズを表示する。
    const int labelHeight = 40;
    const int gap = 20;
    cv::Mat comparison(std::max(original.rows, resized.rows) + labelHeight,
                       original.cols + gap + resized.cols, CV_8UC3, cv::Scalar(32, 32, 32));
    original.copyTo(comparison(cv::Rect(0, labelHeight, original.cols, original.rows)));
    resized.copyTo(comparison(cv::Rect(original.cols + gap, labelHeight, resized.cols, resized.rows)));
    const std::string originalLabel = "Original: " + std::to_string(original.cols)
                                    + " x " + std::to_string(original.rows);
    cv::putText(comparison, originalLabel, cv::Point(10, 28),
                cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(255, 255, 255), 1, cv::LINE_AA);
    cv::putText(comparison, "Resized: 640 x 480", cv::Point(original.cols + gap + 10, 28),
                cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(255, 255, 255), 1, cv::LINE_AA);

    // 比較用画像と640×480画像を保存する。comparison.pngを開くと左右を比較できる。
    const std::filesystem::path outputDirectory = "data/outputs/resizeComparison";
    std::filesystem::create_directories(outputDirectory);
    if (!cv::imwrite((outputDirectory / "comparison.png").string(), comparison) ||
        !cv::imwrite((outputDirectory / "resized_640x480.png").string(), resized)) {
        throw std::runtime_error("比較画像を保存できません");
    }
    std::cout << originalLabel << '\n'
              << "Resized: " << resized.cols << " x " << resized.rows << '\n';
    return 0;
}
