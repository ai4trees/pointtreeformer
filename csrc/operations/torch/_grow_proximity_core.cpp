#include <omp.h>
#include <pybind11/eigen.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/stl_bind.h>

#include <Eigen/Dense>
#include <iostream>
#include <queue>
#include <vector>

PYBIND11_MAKE_OPAQUE(std::vector<int>)
PYBIND11_MAKE_OPAQUE(std::vector<std::vector<int>>)

namespace py = pybind11;

using namespace Eigen;

using ArrayXl = Eigen::Array<long, Eigen::Dynamic, 1>;
using ArrayXXl = Eigen::Array<long, Eigen::Dynamic, Eigen::Dynamic>;
using ArrayXb = Eigen::Array<bool, Eigen::Dynamic, 1>;

std::vector<std::vector<long>> grow_proximity_core_single_batch_item(
    int starting_point, int end_point, const ArrayXXl& neighbor_indices, ArrayXb& visited, int min_cluster_size)
{
    int num_points = end_point - starting_point;

    std::vector<std::vector<long>> clusters;

    for (int i = starting_point; i < end_point; i++) {
        if (visited[i]) continue;

        std::vector<long> cluster;

        std::vector<long> queue;
        queue.push_back(i);
        visited(i) = true;
        cluster.push_back(i);

        int current_cluster_size = 1;
        while (!queue.empty()) {
            long k = queue.back();
            queue.pop_back();

            for (int j = 0; j < neighbor_indices.cols(); j++) {
                long nei = neighbor_indices(k, j);

                if (nei == -1) break;

                if (!visited(nei)) {
                    visited(nei) = true;
                    queue.push_back(nei);
                    cluster.push_back(nei);
                    current_cluster_size++;
                }
            }
        }

        if (cluster.size() >= min_cluster_size) {
            clusters.push_back(std::move(cluster));
        }
    }

    return clusters;
}

std::vector<std::vector<long>> grow_proximity_core(
    const ArrayXXl& neighbor_indices, const ArrayXl& point_cloud_sizes, int min_cluster_size)
{
    int num_points = neighbor_indices.rows();

    int num_batch_items = point_cloud_sizes.rows();

    ArrayXi start_indices(num_batch_items + 1);

    // initialize different tiles
    int last_index = 0;
    start_indices(0) = 0;
    for (int i = 0; i < point_cloud_sizes.rows(); i++) {
        start_indices(i + 1) = point_cloud_sizes(i) + last_index;
        last_index = start_indices(i + 1);
    }

    start_indices(num_batch_items) = num_points;
    ArrayXb visited(num_points);
    visited.setZero();

    // calculate parallelized
    std::vector<std::vector<long>> final_clusters;
#pragma omp parallel for
    for (int i = 0; i < num_batch_items; i++) {
        std::vector<std::vector<long>> new_clusters = grow_proximity_core_single_batch_item(
            start_indices(i), start_indices(i + 1), neighbor_indices, visited, min_cluster_size);

#pragma omp critical
        {
            for (auto& cluster : new_clusters) {
                final_clusters.push_back(std::move(cluster));
            }
        }
    }
    return final_clusters;
}

PYBIND11_MODULE(_grow_proximity_core_cpp, m)
{
    m.doc() = "c++ module for clustering points based on their neighbors using multi-threading";

    py::bind_vector<std::vector<int>>(m, "IntVector");
    py::bind_vector<std::vector<std::vector<int>>>(m, "IntIntVector");

    m.def("grow_proximity_core", &grow_proximity_core, "clusters points for each tile");

    m.attr("__version__") = "dev";
}