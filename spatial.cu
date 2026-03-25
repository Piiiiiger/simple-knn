/*
 * Copyright (C) 2023, Inria
 * GRAPHDECO research group, https://team.inria.fr/graphdeco
 * All rights reserved.
 *
 * This software is free for non-commercial, research and evaluation use 
 * under the terms of the LICENSE.md file.
 *
 * For inquiries contact  george.drettakis@inria.fr
 */

#include "spatial.h"
#include "simple_knn.h"
#include <algorithm>
#include <limits>

torch::Tensor
distCUDA2(const torch::Tensor& points)
{
  const int P = points.size(0);
  auto points_contiguous = points.contiguous();

  auto float_opts = points.options().dtype(torch::kFloat32);
  torch::Tensor means = torch::full({P}, 0.0, float_opts);
  
  SimpleKNN::knn(P, (float3*)points_contiguous.data_ptr<float>(), means.data_ptr<float>());

  return means;
}

std::tuple<torch::Tensor, torch::Tensor>
knnCUDA(const torch::Tensor& points, int64_t k)
{
  TORCH_CHECK(points.is_cuda(), "knnCUDA expects a CUDA tensor.");
  TORCH_CHECK(points.scalar_type() == torch::kFloat32, "knnCUDA expects float32 points.");
  TORCH_CHECK(points.dim() == 2 && points.size(1) == 3, "knnCUDA expects points with shape [N, 3].");
  TORCH_CHECK(k >= 1, "knnCUDA expects k >= 1.");
  TORCH_CHECK(k <= 64, "knnCUDA currently supports k <= 64.");

  const int P = points.size(0);
  TORCH_CHECK(P >= 2, "knnCUDA expects at least 2 points.");
  const int K = std::min<int64_t>(k, P - 1);

  auto points_contiguous = points.contiguous();
  auto index_opts = points.options().dtype(torch::kInt64);
  auto float_opts = points.options().dtype(torch::kFloat32);

  torch::Tensor indices = torch::full({P, K}, -1, index_opts);
  torch::Tensor dists = torch::full({P, K}, std::numeric_limits<float>::infinity(), float_opts);

  SimpleKNN::knn(
      P,
      (float3*)points_contiguous.data_ptr<float>(),
      K,
      indices.data_ptr<int64_t>(),
      dists.data_ptr<float>());

  return std::make_tuple(indices, dists);
}
