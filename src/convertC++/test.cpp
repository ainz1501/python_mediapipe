#include "depthFromDefocus.hpp"
#include <opencv2/imgcodecs.hpp>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>

int main() {
    // 仮想入力: 9×9の深度を、上・中・下の3段で1m・2m・3mとする。
    const Eigen::Index H = 9;
    const Eigen::Index W = 9;
    Eigen::MatrixXd trueDepthMap(H, W);
    Eigen::Tensor<double, 3> trueAIFImage(3, H, W);
    trueAIFImage.setZero();
    for (Eigen::Index y = 0; y < H; ++y) {
        for (Eigen::Index x = 0; x < W; ++x) {
            trueDepthMap(y, x) = 1.0 + y / 3;
            // 市松模様の全チャネルを前回より25上げ、205/0を230/25へ変更する。
            for (Eigen::Index c = 0; c < 3; ++c) {
                trueAIFImage(c, y, x) = ((x + y) % 2 != 0 || c == y / 3) ? 240.0 : 25.0;
            }
        }
    }

    // 仮想光学パラメータ: 合焦距離の異なる5枚を生成する。
    const double focalLength = 0.05;         // m
    Eigen::VectorXd focusDistance(5);
    focusDistance << 1.0, 1.5, 2.0, 2.5, 3.0; // m
    const double apertureDiameter = 0.00625; // m
    const double pixelSize = 0.000012;       // m/pixel
    const int kernelSize = 9;
    const auto [imgs, K, C, imageHeight, imageWidth] =
        DfD::Input::makeVirtualFocalStackImages(trueAIFImage, trueDepthMap, focalLength, focusDistance, apertureDiameter, pixelSize, kernelSize);

    const std::filesystem::path outputDirectory = "data/outputs/test_outputs";
    std::filesystem::create_directories(outputDirectory);

    // 元のAIF画像もRGBのCHW形式からBGRへコピーし、9×9のPNGで保存する。
    cv::Mat aifImage(static_cast<int>(H), static_cast<int>(W), CV_8UC3);
    for (Eigen::Index y = 0; y < H; ++y) {
        for (Eigen::Index x = 0; x < W; ++x) {
            auto& pixel = aifImage.at<cv::Vec3b>(static_cast<int>(y), static_cast<int>(x));
            for (Eigen::Index c = 0; c < 3; ++c) {
                pixel[2 - c] = static_cast<std::uint8_t>(trueAIFImage(c, y, x));
            }
        }
    }
    const auto aifPath = outputDirectory / "trueAIFImage.png";
    if (!cv::imwrite(aifPath.string(), aifImage)) {
        throw std::runtime_error("AIF画像を保存できません: " + aifPath.string());
    }
    std::cout << aifPath.string() << '\n';

    // 真値深度を1〜3mの範囲でカラー化し、近端は青系・遠端は赤系で保存する。
    const auto depthColorImage = std::get<0>(DfD::Output::_makeDepthColorImage(trueDepthMap, 1.0, 3.0));
    cv::Mat depthImage(static_cast<int>(H), static_cast<int>(W), CV_8UC3);
    for (Eigen::Index y = 0; y < H; ++y) {
        for (Eigen::Index x = 0; x < W; ++x) {
            auto& pixel = depthImage.at<cv::Vec3b>(static_cast<int>(y), static_cast<int>(x));
            for (Eigen::Index c = 0; c < 3; ++c) {
                pixel[2 - c] = depthColorImage(c, y, x);
            }
        }
    }
    const auto depthPath = outputDirectory / "trueDepthMap.png";
    if (!cv::imwrite(depthPath.string(), depthImage)) {
        throw std::runtime_error("真値深度マップ画像を保存できません: " + depthPath.string());
    }
    std::cout << depthPath.string() << '\n';

    // 焦点スタックもKCHWのRGB画素をBGRへコピーし、9×9のPNGで保存する。
    for (Eigen::Index k = 0; k < K; ++k) {
        cv::Mat image(static_cast<int>(imageHeight), static_cast<int>(imageWidth), CV_8UC3);
        for (Eigen::Index y = 0; y < imageHeight; ++y) {
            for (Eigen::Index x = 0; x < imageWidth; ++x) {
                auto& pixel = image.at<cv::Vec3b>(static_cast<int>(y), static_cast<int>(x));
                for (Eigen::Index c = 0; c < C; ++c) {
                    pixel[2 - c] = static_cast<std::uint8_t>(imgs(k, c, y, x));
                }
            }
        }
        std::ostringstream filename;
        filename << "focalStack_" << std::setw(4) << std::setfill('0') << k + 1 << ".png";
        const auto outputPath = outputDirectory / filename.str();
        if (!cv::imwrite(outputPath.string(), image)) {
            throw std::runtime_error("焦点スタック画像を保存できません: " + outputPath.string());
        }
        std::cout << outputPath.string() << '\n';
    }
    // 現在のスタックで使用するカーネルから、ぼけなし・弱・強の3例を生成する。
    const double kernelFocusDistance = focusDistance(2); // 2m
    const std::array<double, 3> kernelDepths{2.0, 3.0, 1.0};
    const std::array<const char*, 3> kernelNames{
        "blurKernel_noBlur.png", "blurKernel_weak.png", "blurKernel_strong.png"
    };
    for (std::size_t i = 0; i < kernelDepths.size(); ++i) {
        const auto kernelResult = DfD::_makeGaussianBlurKernel(kernelDepths[i], focalLength, kernelFocusDistance, apertureDiameter, pixelSize, kernelSize);
        const Eigen::MatrixXd& kernel = std::get<0>(kernelResult);

        // 可視化用コピーのみ最大値を255へ揃える。ぼかし計算用の重みは変更しない。
        const double maxWeight = kernel.maxCoeff();
        cv::Mat grayKernel(kernelSize, kernelSize, CV_8UC1);
        for (int y = 0; y < kernelSize; ++y) {
            for (int x = 0; x < kernelSize; ++x) {
                grayKernel.at<std::uint8_t>(y, x) =
                    static_cast<std::uint8_t>(std::lround(255.0 * kernel(y, x) / maxWeight));
            }
        }
        const auto kernelPath = outputDirectory / kernelNames[i];
        if (!cv::imwrite(kernelPath.string(), grayKernel)) {
            throw std::runtime_error("ぼかしカーネル画像を保存できません: " + kernelPath.string());
        }
        std::cout << kernelPath.string() << '\n';
    }
    return 0;
}
