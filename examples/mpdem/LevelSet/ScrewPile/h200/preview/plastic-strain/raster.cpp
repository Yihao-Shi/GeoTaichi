#include <algorithm>
#include <cmath>
#include <cstdint>

extern "C" long project(const double* state, long size, const double* transform,
                         double split_y, int width, int height, float* full, float* section,
                         float* full_height, float* section_height) {
    long visible = 0;
    for (long p = 0; p < size; ++p, state += 14) {
        const double x = state[0], y = state[1], z = state[2];
        int i = std::floor(transform[0]*x + transform[1]*y + transform[2]*z + transform[3]);
        int j = std::floor(transform[4]*x + transform[5]*y + transform[6]*z + transform[7]);
        if (i < 0 || i >= width || j < 0 || j >= height) continue;
        ++visible;
        int k = j * width + i;
        float depth = transform[8]*x + transform[9]*y + transform[10]*z + transform[11];
        if (depth > full[k]) {
            full[k] = depth;
            full_height[k] = state[13];
        }
        if (y >= split_y && depth > section[k]) {
            section[k] = depth;
            section_height[k] = state[13];
        }
    }
    return visible;
}

extern "C" void raster_mesh(const double* triangles, const uint8_t* colors, int count,
                            int width, int height, const float* soil, float* depth, uint8_t* rgb) {
    for (int f = 0; f < count; ++f) {
        const double* t = triangles + 9*f;
        double ux = t[3]-t[0], uy=t[4]-t[1], vx=t[6]-t[0], vy=t[7]-t[1];
        double det = ux*vy-uy*vx;
        if (std::abs(det) < 1e-9) continue;
        int xmin = std::max(0, (int)std::floor(std::min({t[0],t[3],t[6]})));
        int xmax = std::min(width-1, (int)std::ceil(std::max({t[0],t[3],t[6]})));
        int ymin = std::max(0, (int)std::floor(std::min({t[1],t[4],t[7]})));
        int ymax = std::min(height-1, (int)std::ceil(std::max({t[1],t[4],t[7]})));
        for (int j = ymin; j <= ymax; ++j) for (int i = xmin; i <= xmax; ++i) {
            double x=i+.5-t[0], y=j+.5-t[1];
            double u=(x*vy-y*vx)/det, v=(ux*y-uy*x)/det;
            if (u<0 || v<0 || u+v>1) continue;
            int k=j*width+i;
            float z=t[2]+u*(t[5]-t[2])+v*(t[8]-t[2]);
            if (z <= soil[k] || z <= depth[k]) continue;
            depth[k]=z;
            for (int c=0; c<3; ++c) rgb[3*k+c]=colors[3*f+c];
        }
    }
}
