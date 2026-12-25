// MFEM's DeviceTensor and Reshape, as far as the tests use them: D extents that
// a kernel reads from the launch, the first index the fastest.

#pragma once

template <typename T, int D> struct DeviceTensor {
  int capacity;
  T *data;
  int sizes[D];
  template <typename... I>
  __attribute__((host, device)) T &operator()(I... i) const {
    const int idx[D] = {i...};
    int r = idx[D - 1];
    for (int k = D - 2; k >= 0; --k)
      r = idx[k] + sizes[k] * r;
    return data[r];
  }
};

template <typename T, typename... I>
DeviceTensor<T, sizeof...(I)> Reshape(T *p, I... n) {
  DeviceTensor<T, sizeof...(I)> t{1, p, {n...}};
  for (int k = 0; k < (int)sizeof...(I); ++k)
    t.capacity *= t.sizes[k];
  return t;
}
