#include <mitsuba/core/properties.h>
#include <mitsuba/core/ray.h>
#include <mitsuba/core/warp.h>
#include <mitsuba/render/bsdf.h>
#include <mitsuba/render/emitter.h>
#include <mitsuba/render/film.h>
#include <mitsuba/render/integrator.h>
#include <mitsuba/render/records.h>
#include <mitsuba/render/sensor.h>

NAMESPACE_BEGIN(mitsuba)

/**!

.. _integrator-shmics:

Radiance / illumination / reflectance path tracer (:monosp:`shmics`)
--------------------------------------------------------------------

.. pluginparameters::

 * - max_depth
   - |int|
   - Longest path depth, as in the ``path`` integrator. pbrt's ``maxdepth N``
     corresponds to ``N + 1`` here. (Default: 9)

 * - rr_depth
   - |int|
   - Number of scattering events after which Russian roulette starts.
     (Default: 3)

 * - surface_offset
   - |float|
   - Distance by which light samples and new rays start above the surface, in
     addition to Mitsuba's own tiny offset. raytracer_ai uses 0.001 scene units
     (its ShadowRayEpsilon), which brightens surfaces near lights slightly.
     Only needed to reproduce its images. (Default: 0)

 * - emitters_only_emit
   - |bool|
   - End every path at a surface that carries an area light, as raytracer_ai
     does. When false, only surface points that emit towards the viewer end the
     path; e.g. the back of a lamp is shaded with its BSDF. (Default: true)

Port of ``trace_path`` of raytracer_ai (src/GPU/GPUKernels.cu). Three
quantities are estimated with the same paths:

- radiance: the usual path traced estimate.
- reflectance: the diffuse albedo at the *capture vertex*, i.e. the first
  vertex that is not specular. Mirrors and glass pass the capture on to the
  surface that is seen in or through them.
- illumination: the light transport of the capture vertex evaluated with a
  white Lambertian surface (albedo 1) at that vertex. It is not radiance
  divided by albedo, and it does not include the tint of specular surfaces in
  front of the capture vertex.

A light source or the environment that is reached before any capture reports
reflectance 1 and its own radiance as illumination. Paths that never capture
contribute zero to both.

As in raytracer_ai, the roulette probability is the largest throughput
component clamped to [0.05, 0.95], light samples and BSDF samples are combined
with the balance heuristic, and radiance is not scaled by the squared relative
index of refraction inside dielectrics.

Materials that raytracer_ai does not have are handled as follows: a surface
without a diffuse lobe (rough metal, rough glass) counts as specular. A
surface with a diffuse lobe under a coating (plastic, principled) captures the
diffuse albedo. Null interactions (opacity masks) are passed without counting
as a vertex.

 */

template <typename Float, typename Spectrum>
class ShmicsIntegrator final : public MonteCarloIntegrator<Float, Spectrum> {
public:
    MI_IMPORT_BASE(MonteCarloIntegrator, m_max_depth, m_rr_depth)
    MI_IMPORT_TYPES(Scene, Sampler, Sensor, Film, Medium, Emitter, EmitterPtr,
                    BSDF, BSDFPtr)

    static constexpr size_t Channels = dr::size_v<UnpolarizedSpectrum>;

    ShmicsIntegrator(const Properties &props) : Base(props) {
        if (!props.has_property("max_depth"))
            m_max_depth = 9;
        if (!props.has_property("rr_depth"))
            m_rr_depth = 3;
        m_emitters_only_emit = props.get<bool>("emitters_only_emit", true);
        m_surface_offset = props.get<ScalarFloat>("surface_offset", 0.f);
        if constexpr (is_polarized_v<Spectrum>)
            Throw("The shmics integrator does not support polarization.");
    }

    std::vector<std::string> aov_names(const Film *film) const override {
        std::vector<std::string> bands;
        if constexpr (is_spectral_v<Spectrum>) {
            const std::vector<std::string> &base = film->base_channels();
            for (size_t i = 0; i < Channels; ++i)
                bands.push_back(base.size() == Channels ? base[i]
                                                        : tfm::format("%02zu", i));
        } else {
            for (size_t i = 0; i < Channels; ++i)
                bands.push_back(Channels == 3 ? std::string(1, "RGB"[i])
                                              : std::string("Y"));
        }

        std::vector<std::string> result;
        for (const char *cube : { "illumination", "reflectance" })
            for (const std::string &band : bands)
                result.push_back(std::string(cube) + "." + band);
        return result;
    }

    Float *sample_channels(const Scene *scene, const Sensor *sensor,
                           Sampler *sampler, const Ray3f &ray,
                           const Spectrum &ray_weight,
                           const Medium * /* medium */, Float *out,
                           Mask active) const override {
        Result r = trace(scene, sampler, ray, active);

        const Film *film = sensor->film();
        UnpolarizedSpectrum weight = unpolarized_spectrum(ray_weight),
                            L = sanitize(weight * r.L),
                            E = sanitize(weight * r.E),
                            R = sanitize(r.R);

        film->prepare_sample(L, ray.wavelengths, out, r.valid, active);
        out += film->base_channels().size();
        for (size_t i = 0; i < Channels; ++i)
            *out++ = E[i];
        for (size_t i = 0; i < Channels; ++i)
            *out++ = R[i];
        return out;
    }

    std::pair<Spectrum, Bool> sample(const Scene *scene, Sampler *sampler,
                                     const Ray3f &ray,
                                     const Medium * /* medium */,
                                     Bool active) const override {
        Result r = trace(scene, sampler, ray, active);
        return { Spectrum(r.L), r.valid };
    }

    std::string to_string() const override {
        return tfm::format("ShmicsIntegrator[\n"
                           "  max_depth = %u,\n"
                           "  rr_depth = %u,\n"
                           "  surface_offset = %f,\n"
                           "  emitters_only_emit = %s\n"
                           "]", m_max_depth, m_rr_depth, m_surface_offset,
                           m_emitters_only_emit ? "true" : "false");
    }

    MI_DECLARE_CLASS(ShmicsIntegrator)

private:
    struct Result {
        UnpolarizedSpectrum L, E, R;
        Mask valid;
    };

    /// Non-finite bands of a sample count as zero
    static UnpolarizedSpectrum sanitize(const UnpolarizedSpectrum &s) {
        return dr::select(dr::isfinite(s), s, 0.f);
    }

    /// Balance heuristic
    static Float mis_weight(const Float &pdf_a, const Float &pdf_b) {
        Float w = pdf_a / (pdf_a + pdf_b);
        return dr::select(dr::isfinite(w), w, 0.f);
    }

    Result trace(const Scene *scene, Sampler *sampler, const Ray3f &ray_,
                 Mask active) const {
        if (unlikely(m_max_depth == 0))
            return { 0.f, 0.f, 0.f, false };

        const bool has_null = scene->has_null_shapes();

        // 'Importance' drops the squared relative IOR of refraction, which
        // raytracer_ai does not apply. Null lobes are handled separately.
        BSDFContext ctx(TransportMode::Importance,
                        (uint32_t) BSDFFlags::All & ~(uint32_t) BSDFFlags::Null);

        struct LoopState {
            Ray3f ray;
            PreliminaryIntersection3f pi;
            /// Throughput, and throughput with a white capture vertex
            UnpolarizedSpectrum T, W;
            UnpolarizedSpectrum L, E, R;
            /// Roulette compensation of the current depth
            Float rr_scale;
            Mask captured;
            Mask valid;
            /// Last scattering vertex: position, density, sidedness
            Interaction3f prev_si;
            Float prev_pdf;
            Mask prev_delta;
            Mask prev_two_sided;
            UInt32 depth;
            UInt32 ray_mask;
            Mask active;
            Sampler *sampler;

            DRJIT_STRUCT(LoopState, ray, pi, T, W, L, E, R, rr_scale, captured,
                         valid, prev_si, prev_pdf, prev_delta, prev_two_sided,
                         depth, ray_mask, active, sampler)
        } ls = {
            ray_,
            dr::zeros<PreliminaryIntersection3f>(),
            UnpolarizedSpectrum(1.f), UnpolarizedSpectrum(0.f),
            UnpolarizedSpectrum(0.f), UnpolarizedSpectrum(0.f),
            UnpolarizedSpectrum(0.f),
            Float(1.f),
            Mask(false), Mask(false),
            dr::zeros<Interaction3f>(), Float(1.f), Mask(true), Mask(true),
            UInt32(0), UInt32(+RayMask::Primary),
            active,
            sampler
        };

        ls.pi = scene->ray_intersect_preliminary(
            ls.ray, /* coherent = */ true, +RayMask::Primary, ls.active);

        dr::tie(ls) = dr::while_loop(dr::make_tuple(ls),
            [](const LoopState &ls) { return ls.active; },
            [this, scene, ctx, has_null](LoopState &ls) {

            SurfaceInteraction3f si = scene->compute_surface_interaction(
                ls.ray, ls.pi, +RayFlags::Default);

            // ---------------------- Direct emission ----------------------

            EmitterPtr emitter = si.emitter(scene, ls.ray_mask);
            Mask has_emitter = emitter != nullptr,
                 emits       = false;

            if (dr::any_or<true>(has_emitter)) {
                DirectionSample3f ds(scene, si, ls.prev_si, ls.ray_mask);
                Float em_pdf = 0.f;
                if (dr::any_or<true>(!ls.prev_delta))
                    em_pdf = scene->pdf_emitter_direction(
                        ls.prev_si, ds, ls.prev_two_sided, !ls.prev_delta);

                Float mis = dr::select(ls.prev_delta, 1.f,
                                       mis_weight(ls.prev_pdf, em_pdf));
                UnpolarizedSpectrum radiance =
                    unpolarized_spectrum(emitter->eval(si));
                radiance = dr::select(has_emitter, radiance, 0.f);

                emits = has_emitter && dr::max(radiance) > 0.f;
                Mask capture = emits && !ls.captured;

                ls.L += ls.T * radiance * mis;

                // A light that is seen directly or via specular surfaces is
                // its own illumination, with nothing to take out. Vertices
                // before the capture are specular for this purpose, even if
                // a glossy lobe used light sampling for its radiance.
                ls.E += dr::select(ls.captured, ls.W * radiance * mis,
                                   radiance * ls.rr_scale);
                dr::masked(ls.R, capture) = UnpolarizedSpectrum(1.f);
                ls.captured |= capture;
                ls.valid |= has_emitter;
            }

            Mask ends_here = m_emitters_only_emit ? has_emitter : emits;
            Mask on_surface = si.is_valid() && !ends_here;

            if (dr::none_or<false>(on_surface)) {
                ls.active = false;
                return; // early exit for scalar mode
            }

            // Move the interaction to the side that the path arrived from
            Vector3f offset = 0.f;
            if (m_surface_offset != 0.f) {
                offset = si.n * dr::select(dr::dot(si.n, ls.ray.d) > 0.f,
                                           -m_surface_offset, m_surface_offset);
                dr::masked(si.p, on_surface) = si.p + offset;
            }

            BSDFPtr bsdf = si.bsdf();
            UInt32 flags = bsdf->flags();

            // ----------------------- Null crossings ----------------------

            // Decide first whether the path passes through. The remaining
            // lobes are then evaluated conditional on not passing through.
            Mask crosses = false;
            Float keep_scale = 1.f;
            UnpolarizedSpectrum null_weight = 1.f;
            if (has_null) {
                Mask may_cross = on_surface && has_flag(flags, BSDFFlags::Null);
                UnpolarizedSpectrum tr = dr::select(
                    may_cross,
                    unpolarized_spectrum(bsdf->eval_null(si, may_cross)), 0.f);
                Float p_null = dr::clip(dr::mean(tr), 0.f, 1.f);
                crosses     = may_cross && ls.sampler->next_1d() < p_null;
                null_weight = tr / p_null;
                keep_scale  = dr::select(may_cross, dr::rcp(1.f - p_null), 1.f);
            }

            // Null crossings are no vertices and ignore the depth limit
            Mask scatters = on_surface && !crosses &&
                            ls.depth + 1 < m_max_depth;

            // --------------------- Capture decision ----------------------

            // A pure metal in a material model that also has a diffuse lobe
            // (principled) reports a zero diffuse albedo and is specular.
            Mask has_diffuse = has_flag(flags, BSDFFlags::Diffuse),
                 pure_diffuse =
                     has_flag(flags, BSDFFlags::DiffuseReflection) &&
                     (flags & UInt32(uint32_t(BSDFFlags::Glossy) |
                                     uint32_t(BSDFFlags::DeltaReflection) |
                                     uint32_t(BSDFFlags::DeltaTransmission) |
                                     uint32_t(BSDFFlags::Delta1D) |
                                     uint32_t(BSDFFlags::DiffuseTransmission))) == 0u;

            Mask maybe_capture = scatters && !ls.captured && has_diffuse,
                 capture       = false;
            Normal3f n_white   = si.sh_frame.n;

            if (dr::any_or<true>(maybe_capture)) {
                BSDFFeatures3f features = bsdf->eval_features(si, maybe_capture);
                UnpolarizedSpectrum albedo = features.diffuse_albedo * keep_scale;
                capture = maybe_capture &&
                          (pure_diffuse || dr::max(albedo) > 0.f);
                dr::masked(ls.R, capture) = albedo;
                dr::masked(ls.W, capture) = UnpolarizedSpectrum(ls.rr_scale);
                ls.captured |= capture;
                n_white = dr::select(capture, Normal3f(features.sh_frame.n),
                                     n_white);
            }

            // White Lambertian surface, facing the side the path arrived from
            n_white = dr::select(dr::dot(n_white, ls.ray.d) > 0.f, -n_white,
                                 n_white);
            auto white = [&](const Vector3f &wo_world) {
                return dr::maximum(dr::dot(n_white, wo_world), 0.f) *
                       dr::InvPi<Float>;
            };

            // A purely diffuse BSDF already samples the cosine density of the
            // white surface. Other lobes at a capture vertex could rarely
            // choose directions that matter for the white surface, hence half
            // of the directions come from its cosine density there.
            Mask mixture   = capture && !pure_diffuse;
            Float p_cosine = dr::select(mixture, Float(.5f), Float(0.f));

            // ---------------- Emitter sampling, BSDF sampling -------------

            Mask active_em = scatters && has_flag(flags, BSDFFlags::Smooth);
            Mask two_sided = has_flag(flags, BSDFFlags::Transmission) ||
                             dr::dot(si.n, ls.ray.d) >= 0.f;

            DirectionSample3f ds = dr::zeros<DirectionSample3f>();
            Spectrum em_weight   = dr::zeros<Spectrum>();
            if (dr::any_or<true>(active_em)) {
                std::tie(ds, em_weight) = scene->sample_emitter_direction(
                    si, ls.sampler->next_2d(), true, two_sided, active_em);
                active_em &= ds.pdf != 0.f;
            }

            Float sample_1 = ls.sampler->next_1d();
            Point2f sample_2 = ls.sampler->next_2d();
            Mask use_cosine = mixture && sample_1 < p_cosine;
            Float sample_1b = dr::select(
                mixture && !use_cosine,
                dr::minimum((sample_1 - p_cosine) / (1.f - p_cosine),
                            dr::OneMinusEpsilon<Float>),
                sample_1);

            // One call for the light sample and the next direction
            auto [em_value, em_bsdf_pdf, bs, bs_weight] = bsdf->eval_pdf_sample(
                ctx, si, si.to_local(ds.d), sample_1b, sample_2, scatters);

            if (dr::any_or<true>(active_em)) {
                Float pdf = dr::lerp(em_bsdf_pdf, white(ds.d), p_cosine),
                      mis = dr::select(ds.delta, 1.f, mis_weight(ds.pdf, pdf));

                UnpolarizedSpectrum light = unpolarized_spectrum(em_weight) * mis,
                                    f = unpolarized_spectrum(em_value) * keep_scale;

                dr::masked(ls.L, active_em) += ls.T * f * light;
                dr::masked(ls.E, active_em && ls.captured) +=
                    ls.W * dr::select(capture, UnpolarizedSpectrum(white(ds.d)), f) *
                    light;
            }

            // ------------------------ Next direction ----------------------

            Vector3f wo = si.to_world(bs.wo);
            Mask delta  = scatters && !use_cosine && bs.is_delta();
            Float pdf   = bs.pdf;

            UnpolarizedSpectrum weight_T = unpolarized_spectrum(bs_weight) * keep_scale,
                                weight_W = dr::select(
                                    capture, UnpolarizedSpectrum(dr::select(
                                        pdf > 0.f, white(wo) / pdf, 0.f)),
                                    weight_T);

            if (dr::any_or<true>(mixture)) {
                dr::masked(wo, use_cosine) = Frame3f(n_white).to_world(
                    warp::square_to_cosine_hemisphere(sample_2));

                Mask smooth = mixture && !delta;
                auto [value, bsdf_pdf] =
                    bsdf->eval_pdf(ctx, si, si.to_local(wo), smooth);
                Float white_value = white(wo),
                      pdf_smooth  = dr::lerp(bsdf_pdf, white_value, p_cosine);
                Mask ok = pdf_smooth > 0.f;

                dr::masked(pdf, smooth) = pdf_smooth;
                dr::masked(weight_T, smooth) =
                    dr::select(ok, unpolarized_spectrum(value) * keep_scale /
                                       pdf_smooth, 0.f);
                dr::masked(weight_W, smooth) = UnpolarizedSpectrum(
                    dr::select(ok, white_value / pdf_smooth, 0.f));

                // The white surface has no delta lobes
                Mask sharp = mixture && delta;
                dr::masked(weight_T, sharp) = weight_T / (1.f - p_cosine);
                dr::masked(weight_W, sharp) = UnpolarizedSpectrum(0.f);
            }

            // Before the capture, W is zero and stays zero
            ls.T *= dr::select(crosses, null_weight, weight_T);
            ls.W *= dr::select(crosses, null_weight, weight_W);

            dr::masked(ls.prev_si, scatters) = Interaction3f(si);

            // Directions that continue below the surface start below it
            Vector3f d = dr::select(crosses, ls.ray.d, wo);
            if (m_surface_offset != 0.f)
                dr::masked(si.p, dr::dot(d, offset) < 0.f) = si.p - 2.f * offset;
            ls.ray = si.spawn_ray(d);

            // ----------------------- Next path vertex ---------------------

            dr::masked(ls.prev_pdf, scatters)       = pdf;
            dr::masked(ls.prev_delta, scatters)     = delta;
            dr::masked(ls.prev_two_sided, scatters) = two_sided;
            dr::masked(ls.ray_mask, scatters && !delta) = UInt32(+RayMask::Secondary);
            ls.valid |= scatters;
            dr::masked(ls.depth, scatters) = ls.depth + 1;

            // ----------------------- Russian roulette ---------------------

            Float t_max = dr::max(ls.T),
                  p_rr  = dr::clip(t_max, .05f, .95f);
            Mask roulette = scatters && ls.depth >= m_rr_depth,
                 survives = ls.sampler->next_1d() <= p_rr;
            Float scale = dr::select(roulette, dr::rcp(p_rr), 1.f);

            ls.T *= scale;
            ls.W *= scale;
            dr::masked(ls.rr_scale, scatters) = scale;

            // raytracer_ai ends paths without throughput only once roulette is
            // active: below a black capture vertex, W still collects light.
            ls.active = (scatters || crosses) &&
                        (t_max > 0.f || dr::max(ls.W) > 0.f) &&
                        (!roulette || (t_max > 0.f && survives));

            ls.pi = scene->ray_intersect_preliminary(
                ls.ray, /* coherent = */ false, ls.ray_mask, ls.active,
                /* reorder = */ jit_flag(JitFlag::LoopRecord));
        });

        return { ls.L, ls.E, ls.R, ls.valid };
    }

    bool m_emitters_only_emit;
    ScalarFloat m_surface_offset;
};

MI_EXPORT_PLUGIN(ShmicsIntegrator)
NAMESPACE_END(mitsuba)
