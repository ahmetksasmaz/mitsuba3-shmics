#include <mitsuba/core/bitmap.h>
#include <mitsuba/core/filesystem.h>
#include <mitsuba/core/plugin.h>
#include <mitsuba/core/properties.h>
#include <mitsuba/core/spectrum.h>
#include <mitsuba/render/film.h>
#include <mitsuba/render/imageblock.h>

NAMESPACE_BEGIN(mitsuba)

/**!

.. _film-shmicsfilm:

SHMICS 31-band film (:monosp:`shmicsfilm`)
------------------------------------------

.. pluginparameters::

 * - width, height
   - |int|
   - Width and height of the camera sensor in pixels.

Stores the 31 bands 400, 410, .., 700 nm without any colour conversion. Used
together with the :monosp:`shmics` integrator, writing ``name.exr`` produces
the same four files as raytracer_ai's spectral export:

- ``name_radiance.exr``, ``name_illumination.exr``, ``name_reflectance.exr``:
  float32 channels ``0400nm`` .. ``0700nm``
- ``name.exr``: linear sRGB of the radiance, normalized so that a flat unit
  spectrum maps to (1, 1, 1)

The reconstruction filter is always a box filter of one pixel. This film
requires a variant whose spectrum carries 31 wavelengths (cuda_spectral31).

 */

namespace {
    constexpr size_t kBands = 31;

    // CIE 1931 2 degree observer at 400, 410, .., 700 nm, as tabulated by
    // raytracer_ai (include/Spectrum.hpp).
    constexpr double kCieX[kBands] = {
        0.01431, 0.04351, 0.13438, 0.2839, 0.34828, 0.3362, 0.2908, 0.19536,
        0.09564, 0.03201, 0.0049, 0.0093, 0.06327, 0.1655, 0.2904, 0.43345,
        0.5945, 0.7621, 0.9163, 1.0263, 1.0622, 1.0026, 0.85445, 0.6424,
        0.4479, 0.2835, 0.1649, 0.0874, 0.04677, 0.0227, 0.011359 };
    constexpr double kCieY[kBands] = {
        0.000396, 0.00121, 0.004, 0.0116, 0.023, 0.038, 0.06, 0.09098,
        0.13902, 0.20802, 0.323, 0.503, 0.71, 0.862, 0.954, 0.99495,
        0.995, 0.952, 0.87, 0.757, 0.631, 0.503, 0.381, 0.265,
        0.175, 0.107, 0.061, 0.032, 0.017, 0.00821, 0.004102 };
    constexpr double kCieZ[kBands] = {
        0.06785, 0.2074, 0.6456, 1.3856, 1.74706, 1.77211, 1.6692, 1.28764,
        0.81295, 0.46518, 0.272, 0.1582, 0.07825, 0.04216, 0.0203, 0.00875,
        0.0039, 0.0021, 0.00165, 0.0011, 0.0008, 0.00034, 0.00019, 5e-05,
        2e-05, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };

    /// Spectrum to linear sRGB (raytracer_ai's SpectrumToLinearSRGB)
    void bands_to_rgb(const double *s, double *rgb) {
        double X = 0, Y = 0, Z = 0;
        for (size_t i = 0; i < kBands; ++i) {
            X += s[i] * kCieX[i];
            Y += s[i] * kCieY[i];
            Z += s[i] * kCieZ[i];
        }
        rgb[0] =  3.2404542 * X - 1.5371385 * Y - 0.4985314 * Z;
        rgb[1] = -0.9692660 * X + 1.8760108 * Y + 0.0415560 * Z;
        rgb[2] =  0.0556434 * X - 0.2040259 * Y + 1.0572252 * Z;
    }
}

template <typename Float, typename Spectrum>
class ShmicsFilm final : public Film<Float, Spectrum> {
public:
    MI_IMPORT_BASE(Film, m_size, m_crop_size, m_crop_offset, m_filter,
                   m_file_format, m_component_format, m_base_channels,
                   m_channels, alloc_storage, bitmap)
    MI_IMPORT_TYPES(ImageBlock)

    ShmicsFilm(const Properties &props) : Base(props) {
        if constexpr (dr::size_v<UnpolarizedSpectrum> != kBands ||
                      !is_spectral_v<Spectrum>)
            Throw("shmicsfilm requires a spectral variant with %zu "
                  "wavelengths (cuda_spectral31).", kBands);

        m_filter = PluginManager::instance()
                       ->create_object<ReconstructionFilter>(Properties("box"));
        m_file_format = Bitmap::FileFormat::OpenEXR;
        m_component_format = sj::Type::Float32;

        m_base_channels.clear();
        for (size_t i = 0; i < kBands; ++i)
            m_base_channels.push_back(tfm::format("%04dnm", 400 + 10 * (int) i));

        alloc_storage();
    }

    /// Store the bands as they are
    void prepare_sample(const UnpolarizedSpectrum &spec,
                        const Wavelength & /* wavelengths */, Float *out,
                        Mask /* valid */, Mask /* active */) const override {
        for (size_t i = 0; i < dr::size_v<UnpolarizedSpectrum>; ++i)
            out[i] = spec[i];
    }

    void write(const fs::path &path) const override {
        fs::path base = path;
        std::string extension = string::to_lower(base.extension().string());
        if (extension == ".exr")
            base.replace_extension("");
        std::string stem = base.string();

        ref<Bitmap> source = bitmap();
        if (source->component_format() != sj::Type::Float32)
            Throw("shmicsfilm requires a single precision variant.");
        const float *src = (const float *) source->data();
        size_t channels = source->channel_count(),
               pixels   = source->pixel_count();

        write_cube(src, channels, pixels, 0, stem + "_radiance.exr");

        // The integrator appends its cubes as "<cube>.<band>" channels
        for (const char *cube : { "illumination", "reflectance" }) {
            std::string first = std::string(cube) + "." + m_base_channels[0];
            for (size_t c = kBands; c + kBands <= channels; ++c) {
                if (m_channels[c] == first) {
                    write_cube(src, channels, pixels, c,
                               stem + "_" + cube + ".exr");
                    break;
                }
            }
        }

        // Linear RGB, normalized by the response to a flat unit spectrum
        double flat[kBands], white[3];
        std::fill(flat, flat + kBands, 1.0);
        bands_to_rgb(flat, white);

        ref<Bitmap> rgb = new Bitmap(Bitmap::PixelFormat::RGB,
                                     sj::Type::Float32, source->size());
        float *dst = (float *) rgb->data();
        for (size_t p = 0; p < pixels; ++p) {
            double s[kBands], value[3];
            for (size_t i = 0; i < kBands; ++i)
                s[i] = (double) src[p * channels + i];
            bands_to_rgb(s, value);
            for (size_t k = 0; k < 3; ++k)
                dst[p * 3 + k] = (float) (value[k] / white[k]);
        }
        rgb->write(fs::path(stem + ".exr"), Bitmap::FileFormat::OpenEXR);
        Log(Info, "Wrote \"%s{,_radiance,_illumination,_reflectance}.exr\"", stem);
    }

    std::string to_string() const override {
        std::ostringstream oss;
        oss << "ShmicsFilm[" << std::endl
            << "  size = " << m_size << "," << std::endl
            << "  crop_size = " << m_crop_size << "," << std::endl
            << "  crop_offset = " << m_crop_offset << std::endl
            << "]";
        return oss.str();
    }

    MI_DECLARE_CLASS(ShmicsFilm)

private:
    void write_cube(const float *src, size_t channels, size_t pixels,
                    size_t offset, const std::string &filename) const {
        std::vector<std::string> names(m_base_channels.begin(),
                                       m_base_channels.begin() + kBands);
        ref<Bitmap> cube =
            new Bitmap(Bitmap::PixelFormat::MultiChannel, sj::Type::Float32,
                       ScalarVector2u(m_crop_size), kBands, names);
        float *dst = (float *) cube->data();
        for (size_t p = 0; p < pixels; ++p)
            for (size_t i = 0; i < kBands; ++i)
                dst[p * kBands + i] = src[p * channels + offset + i];
        cube->write(fs::path(filename), Bitmap::FileFormat::OpenEXR);
    }

    using ReconstructionFilter = mitsuba::ReconstructionFilter<Float, Spectrum>;
};

MI_EXPORT_PLUGIN(ShmicsFilm)
NAMESPACE_END(mitsuba)
