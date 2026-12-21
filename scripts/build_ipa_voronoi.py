"""Build pinned IPA Voronoi as a headless shared library for live segmentation."""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent import state


COMMIT = "986c18384ed884dadd3bc857cd0c47c13b7d4716"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Existing ipa_coverage_planning checkout")
    parser.add_argument("--opencv-root", type=Path, help="Root with usr/include/opencv4 and usr/lib")
    args = parser.parse_args()
    output = state.DATA_ROOT / "native"
    output.mkdir(parents=True, exist_ok=True)
    source = args.source or output / "ipa_coverage_planning"
    if not source.exists():
        subprocess.run(["git", "clone", "https://github.com/ipa320/ipa_coverage_planning.git", str(source)], check=True)
        subprocess.run(["git", "-C", str(source), "checkout", COMMIT], check=True)
    revision = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    if revision != COMMIT:
        parser.error(f"IPA checkout must be at {COMMIT}")
    shim = output / "include"
    (shim / "ros").mkdir(parents=True, exist_ok=True)
    (shim / "ros/ros.h").write_text("#pragma once\n#define ROS_INFO(...) ((void)0)\n")
    (shim / "opencv2/highgui").mkdir(parents=True, exist_ok=True)
    (shim / "opencv2/opencv.hpp").write_text("#pragma once\n#include <map>\n#include <opencv2/core.hpp>\n#include <opencv2/imgproc.hpp>\n#include <opencv2/core/version.hpp>\n")
    (shim / "opencv2/highgui/highgui.hpp").write_text("#pragma once\n#include <opencv2/core.hpp>\nnamespace cv { inline void imshow(const char*, InputArray) {} inline int waitKey(int=0) { return 0; } }\n")
    common = source / "ipa_room_segmentation/common"
    command = ["g++", "-O2", "-std=c++14", "-shared", "-fPIC", "-D__LINUX__", f"-I{shim}", f"-I{common / 'include'}"]
    if args.opencv_root:
        includes = args.opencv_root / "usr/include/opencv4"
        libraries = args.opencv_root / "usr/lib/x86_64-linux-gnu"
        command += [f"-I{includes}", f"-L{libraries}"]
        for pattern in ("libopencv_core.so.*", "libopencv_imgproc.so.*", "libtbb.so.*", "libtbbmalloc.so.*"):
            for library in libraries.glob(pattern):
                shutil.copyfile(library.resolve(), output / library.name)
    else:
        command += subprocess.check_output(["pkg-config", "--cflags", "--libs", "opencv4"], text=True).split()
    upstream = (common / "src/voronoi_segmentation.cpp").read_text()
    marker = "\t//3. Check which critical points should be used for the segmentation."
    if upstream.count(marker) != 1:
        parser.error("IPA critical-line insertion point is unavailable")
    filtering = """
    for (int i = static_cast<int>(critical_points.size()) - 1; i >= 0; --i) {
        if (ipa_supported_cut(map_to_be_labeled, critical_points[i],
                              basis_points_1[i], basis_points_2[i]))
            continue;
        critical_points.erase(critical_points.begin() + i);
        basis_points_1.erase(basis_points_1.begin() + i);
        basis_points_2.erase(basis_points_2.begin() + i);
        angles.erase(angles.begin() + i);
        length_of_critical_line.erase(length_of_critical_line.begin() + i);
    }
"""
    declaration = "\nbool ipa_supported_cut(const cv::Mat&, cv::Point, cv::Point, cv::Point);\n"
    patched = output / "voronoi_segmentation.cpp"
    upstream = upstream.replace(marker, filtering + marker)
    include = "#include <ipa_room_segmentation/voronoi_segmentation.h>"
    if include not in upstream:
        parser.error("IPA Voronoi include is unavailable")
    patched.write_text(upstream.replace(include, include + declaration))
    command.append(str(state.REPO_ROOT / "agent/mapping/ipa_voronoi.cpp"))
    command += [str(common / "src" / f"{name}.cpp") for name in (
        "abstract_voronoi_segmentation", "room_class", "wavefront_region_growing")]
    command.append(str(patched))
    command += ["-lopencv_core", "-lopencv_imgproc", "-Wl,--disable-new-dtags,-rpath,$ORIGIN", "-o", str(output / "libipa_voronoi.so")]
    subprocess.run(command, check=True)
    (output / "ipa_voronoi_revision.txt").write_text(revision + "\n")
    print(output / "libipa_voronoi.so")


if __name__ == "__main__":
    main()
