#include <cstdint>
#include <misa77/misa77.h>

extern "C" {

uint64_t misa77_cpp_compress_bound(uint64_t src_size, int8_t level) {
    return misa77::compress_bound(src_size, misa77::config(level));
}

uint64_t misa77_cpp_compress(
    const uint8_t* src,
    uint64_t src_size,
    uint8_t* dst,
    uint64_t dst_cap,
    int8_t level
) {
    return misa77::compress(src, src_size, dst, dst_cap, misa77::config(level));
}

uint64_t misa77_cpp_decompressed_buffer_bound(uint64_t src_size) {
    return misa77::decompressed_buffer_bound(src_size);
}

uint64_t misa77_cpp_decompress(
    const uint8_t* src,
    uint64_t src_size,
    uint8_t* dst,
    uint64_t dst_cap
) {
    return misa77::decompress(src, src_size, dst, dst_cap);
}

} // extern "C"
