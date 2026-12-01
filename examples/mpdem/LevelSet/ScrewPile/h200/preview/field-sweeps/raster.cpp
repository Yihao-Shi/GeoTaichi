#include "../plastic-strain/raster.cpp"

extern "C" long project_bands(const float* position, const float* strain, const float* stress,
                              long count, const double* transform, double first_cut,
                              double cut_interval, int cuts, int width, int height,
                              float* depth, float* strain_image, float* stress_image) {
    long visible = 0;
    for (long p = 0; p < count; ++p, position += 3) {
        const double x = position[0], y = position[1], z = position[2];
        const int i = std::floor(transform[0]*x + transform[1]*y + transform[2]*z + transform[3]);
        const int j = std::floor(transform[4]*x + transform[5]*y + transform[6]*z + transform[7]);
        if (i < 0 || i >= width || j < 0 || j >= height) continue;
        ++visible;
        const int band = std::clamp(int(std::floor((y - first_cut) / cut_interval)) + 1, 0, cuts);
        const long k = (long(band) * height + j) * width + i;
        const float d = transform[8]*x + transform[9]*y + transform[10]*z + transform[11];
        if (d > depth[k]) {
            depth[k] = d;
            strain_image[k] = strain[p];
            stress_image[k] = stress[p];
        }
    }
    return visible;
}
