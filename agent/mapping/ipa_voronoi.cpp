#include <algorithm>
#include <cstring>
#include <exception>
#include <mutex>
#include <ipa_room_segmentation/voronoi_segmentation.h>

class QuietOutput {
    std::ios::iostate flags = std::cout.rdstate();
public:
    QuietOutput() { std::cout.setstate(std::ios::failbit); }
    ~QuietOutput() { std::cout.clear(flags); }
};

static cv::Mat observed_walls;

bool ipa_supported_cut(const cv::Mat& map, cv::Point centre,
                       cv::Point first, cv::Point second) {
    bool supported = false;
    for (const auto endpoint : {first, second}) {
        cv::LineIterator line(map, centre, endpoint, 8);
        bool endpoint_supported = false;
        for (int index = 0; index < line.count; ++index, ++line) {
            const auto point = line.pos();
            for (int dy = -1; dy <= 1; ++dy)
                for (int dx = -1; dx <= 1; ++dx) {
                    const int x = point.x + dx, y = point.y + dy;
                    if (x < 0 || y < 0 || x >= map.cols || y >= map.rows)
                        return false;
                    if (map.at<unsigned char>(y, x) != 0)
                        continue;
                    if (!observed_walls.at<unsigned char>(y, x))
                        return false;
                    endpoint_supported = true;
                }
        }
        if (!endpoint_supported)
            return false;
        supported = true;
    }
    return supported;
}

extern "C" int ipa_voronoi_frontier(const unsigned char* input,
                           const unsigned char* walls, int width, int height,
                           double resolution, int* output, char* error,
                           int error_size) {
    static std::mutex mutex;
    std::lock_guard<std::mutex> lock(mutex);
    QuietOutput quiet;
    try {
        cv::Mat map(height, width, CV_8UC1, const_cast<unsigned char*>(input));
        observed_walls = cv::Mat(height, width, CV_8UC1, const_cast<unsigned char*>(walls));
        cv::Mat segmented;
        VoronoiSegmentation segmenter;
        srand(1);
        segmenter.segmentMap(map, segmented, resolution, 0.1, 1000000.0,
                             280, 150, 0.5, 12.5, false);
        for (int row = 0; row < height; ++row)
            std::copy(segmented.ptr<int>(row), segmented.ptr<int>(row) + width,
                      output + row * width);
        return 0;
    } catch (const std::exception& exception) {
        std::strncpy(error, exception.what(), error_size - 1);
        error[error_size - 1] = 0;
        return 1;
    }
}
