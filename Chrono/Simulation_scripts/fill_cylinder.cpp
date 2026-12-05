// =============================================================================
// PROJECT CHRONO - http://projectchrono.org
//
// Copyright (c) 2019 projectchrono.org
// All rights reserved.
//
// Use of this source code is governed by a BSD-style license that can be found
// in the LICENSE file at the top level of the distribution and at
// http://projectchrono.org/license-chrono.txt.
//
// =============================================================================
// Authors: David Reger (original), modified by Isabella
// =============================================================================
// Fills a CAD vessel (triangle mesh) with spherical pebbles.
// Layers of pebbles are Poisson-disk sampled in a thin disk at the inflow height
// and dropped into the vessel. A new layer is added whenever the inflow region
// is clear, until PARTICLES_MAX pebbles exist. The bed is then left to settle
// for SETTLE_TIME and a checkpoint is written (input for the cycling script).
//
// All user inputs are in the USER SETTINGS block below. Contact/friction
// parameters, sphere radius/density, box size and step size still come from
// the JSON file (output_dir in the JSON is no longer used).
// =============================================================================

#include <iostream>
#include <string>
#include <vector>
#include <cmath>
#include <chrono>
#include <ctime>
#include <random>
#include <algorithm>
#include <sstream>

#include "chrono/core/ChVector2.h"
#include "chrono/core/ChMatrix33.h"
#include "chrono/core/ChQuaternion.h"
#include "chrono_dem/physics/ChSystemDem.h"
#include "chrono_dem/utils/ChDemJsonParser.h"
#include "chrono/utils/ChUtilsSamplers.h"
#include "chrono_thirdparty/filesystem/path.h"
#include "chrono/core/ChDataPath.h"
#include "chrono/geometry/ChTriangleMeshConnected.h"

using namespace chrono;
using namespace chrono::dem;

// ============================================================================
// ============================== USER SETTINGS ===============================
// ============================================================================
// Distances marked "_R" are in units of the pebble radius from the JSON file.
// Positions are in the final (shifted) simulation coordinates.

// ---- Output ----------------------------------------------------------------
// Folder for CSVs, mesh and checkpoint, relative to where you run the program
// (for your SLURM job, the submit directory). Nested folders are created.
const std::string OUTPUT_DIR = "Output/fill_core";
const std::string CHECKPOINT_NAME = "checkpoint.dat";

// ---- Vessel mesh -----------------------------------------------------------
// Use the SAME values in the cycling script, or the filled bed won't line up
// with the vessel there.
const std::string MESH_FILE = "Dec26_Straight.obj";  // resolved via GetChronoDataFile()
const float MESH_MASS = 100000.f;                    // irrelevant for a fixed vessel
const ChVector3d MESH_SCALE(1.0, 1.0, 1.0);          // e.g. 0.001 for mm -> m
const ChVector3d MESH_OFFSET(0.0, 0.0, 0.0);         // translation after rotate/scale
const double MESH_ROT_X_DEG = 0.0;
const double MESH_ROT_Y_DEG = 0.0;
const double MESH_ROT_Z_DEG = 0.0;

// ---- Fill target -----------------------------------------------------------
const int PARTICLES_MAX = 52000;       // number of pebbles to load. Safe to overestimate:
                                       // see FULL_STALL_TIME below.
const bool TRIM_LAST_LAYER = true;     // true: drop surplus pebbles from the last
                                       // layer so the count is exactly PARTICLES_MAX

// ---- Inflow (where new layers are created) ---------------------------------
const ChVector2d INFLOW_XY(-1.03, 0.0);  // x,y of the inflow disk centre
const float INFLOW_RADIUS = 0.25f;     // m, max horizontal distance of pebble centres.
                                       // Chute radius 0.3 m - 1.5 r = 0.255 m max.
const double INFLOW_HEIGHT = 2.92;     // m, z of the CENTRE of the inflow slab. The slab
                                       // spans INFLOW_HEIGHT +/- INFLOW_HALF_THICKNESS_R*r,
                                       // so with 12r it is 0.72 m tall: put its centre
                                       // ~13r (0.39 m) below the top of the chute.
const float INFLOW_HALF_THICKNESS_R = 12.0f; // slab half height. 12r gives roughly ten
                                       // sheets of pebbles per slab (fewer when the random
                                       // spacing is near SPACING_MAX_R).
const ChVector3f INFLOW_VELOCITY(0.f, 0.f, -1.f);  // initial velocity of new pebbles (m/s)
const float INITIAL_SPACING_R = 2.2f;  // centre spacing of the very first layer
const float SPACING_MIN_R = 2.1f;      // later layers: spacing picked at random in
const float SPACING_MAX_R = 3.0f;      //   [MIN, MAX] each layer
const float INLET_CLEAR_DEPTH_R = 15.0f;// a new layer is added only when no pebble is
                                       // above INFLOW_HEIGHT - this. Must be at least
                                       // INFLOW_HALF_THICKNESS_R + 2 (else new pebbles
                                       // can be created inside old ones); +3 adds a gap.
// Optional: raise the inflow height after every layer (0 = fixed height)
const double INFLOW_RISE_PER_LAYER = 0.0;   // m
const double INFLOW_MAX_HEIGHT = 8.12;      // m, cap for the rising inflow

// ---- Core / chute: when to stop and what to keep ---------------------------
// CORE_TOP_Z is where the core ends and the inlet chute begins.
const double CORE_TOP_Z = 1.66;        // m  (chute spans z = 1.66 to 4.18)

// Stop adding slabs once the SETTLED bed (pebbles slower than BED_SETTLED_SPEED)
// reaches CORE_TOP_Z + STOP_BED_ABOVE_CORE_R*r, held for BED_CONFIRM_TIME (so a
// bouncing pebble at the top of its arc can't trigger it). Pebbles still
// falling in the chute land on top; the trim below removes them.
const bool STOP_AT_CORE_TOP = true;
const float STOP_BED_ABOVE_CORE_R = 4.0f;
const float BED_SETTLED_SPEED = 0.05f; // m/s
const double BED_CONFIRM_TIME = 0.2;   // s
const int BED_CHECK_EVERY_N_FRAMES = 5;

// After settling, delete every pebble whose centre is above
// CORE_TOP_Z + KEEP_ABOVE_CORE_R*r before the checkpoint is written.
// 2r keeps about one layer of pebbles in the chute above the core.
const bool TRIM_ABOVE_CORE_AT_END = true;
const float KEEP_ABOVE_CORE_R = 2.0f;

// Fallback: if no new slab could be added for FULL_STALL_TIME (the inflow is
// blocked), stop filling, settle and write the checkpoint anyway.
// PARTICLES_MAX then only acts as an upper limit, so it is safe to overestimate.
const double FULL_STALL_TIME = 5.0;    // s; 0 = off

// ---- Time / output ---------------------------------------------------------
const int FRAME_RATE = 100;            // simulation frames per simulated second.
                                       // The inflow check (and so new layers) happens
                                       // once per frame.
const int OUTPUT_FPS = 50;             // CSV snapshots per simulated second
                                       // (FRAME_RATE must be a multiple of this)
const double SETTLE_TIME = -1.0;       // s simulated after the last pebble is added;
                                       // < 0 = use time_end from the JSON
const double MAX_FILL_TIME = 0.0;      // s; stop with an error if filling takes longer
                                       // (0 = no limit)
const double CHECKPOINT_INTERVAL = 0;  // s between restart checkpoints; 0 = only at end
const int STATUS_EVERY_N_FRAMES = 10;  // console progress line interval (frames)

// ---- Randomness ------------------------------------------------------------
const unsigned RNG_SEED = 0;           // 0 = different every run (time based)

// ---- Materials / gravity ---------------------------------------------------
const double YOUNG_MODULUS = 8e9;      // Pa (sphere, wall, mesh)
const double POISSON_RATIO = 0.12;
const double RESTITUTION = 0.6;
const double GRAVITY_TILT_DEG = 90.0;  // 90 = gravity along -z
// ============================================================================

// Creates every folder in a path like "Output/fill_core" (one level at a time).
static void MakeDirs(const std::string& path) {
    std::string cur = (!path.empty() && path[0] == '/') ? "/" : "";
    std::stringstream ss(path);
    std::string part;
    while (std::getline(ss, part, '/')) {
        if (part.empty()) continue;
        cur += part + "/";
        filesystem::create_directory(filesystem::path(cur));
    }
}

// Rotation (applied about x, then y, then z, in degrees) combined with a
// per-axis scale, as one 3x3 matrix for ChTriangleMeshConnected::Transform.
// Built by hand so it doesn't depend on version-specific rotation helpers.
static ChMatrix33<> MeshRotScale(double ax_deg, double ay_deg, double az_deg, const ChVector3d& scale) {
    const double d2r = M_PI / 180.0;
    const double cx = std::cos(ax_deg * d2r), sx = std::sin(ax_deg * d2r);
    const double cy = std::cos(ay_deg * d2r), sy = std::sin(ay_deg * d2r);
    const double cz = std::cos(az_deg * d2r), sz = std::sin(az_deg * d2r);
    const double R[3][3] = {{cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx},
                            {sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx},
                            {-sy, cy * sx, cy * cx}};
    ChMatrix33<> rs;
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++)
            rs(i, j) = R[i][j] * scale[j];  // R * diag(scale)
    return rs;
}

int main(int argc, char* argv[]) {
    ChDemSimulationParameters params;
    if (argc != 2 || ParseJSON(GetChronoDataFile(argv[1]), params) == false) {
        std::cout << "Usage:\n" << argv[0] << " <json_file>" << std::endl;
        return 1;
    }
    const float r = params.sphere_radius;

    // ---------------- settings sanity checks ----------------
    if (FRAME_RATE % OUTPUT_FPS != 0) {
        std::cerr << "[error] FRAME_RATE must be a multiple of OUTPUT_FPS" << std::endl;
        return 1;
    }
    if (SPACING_MIN_R > SPACING_MAX_R || SPACING_MIN_R < 2.0f || INITIAL_SPACING_R < 2.0f) {
        std::cerr << "[error] layer spacings must be >= 2 (pebbles would overlap) and MIN <= MAX" << std::endl;
        return 1;
    }
    if (INLET_CLEAR_DEPTH_R < INFLOW_HALF_THICKNESS_R + 2.0f) {
        std::cerr << "[error] INLET_CLEAR_DEPTH_R must be >= INFLOW_HALF_THICKNESS_R + 2, otherwise a new layer "
                     "can be created on top of pebbles that haven't left the inflow yet" << std::endl;
        return 1;
    }
    {   // the whole inflow layer must sit inside the box domain from the JSON
        double z_top = INFLOW_MAX_HEIGHT > INFLOW_HEIGHT && INFLOW_RISE_PER_LAYER > 0 ? INFLOW_MAX_HEIGHT
                                                                                       : INFLOW_HEIGHT;
        z_top += (INFLOW_HALF_THICKNESS_R + 1.0f) * r;
        double z_bot = INFLOW_HEIGHT - (INFLOW_HALF_THICKNESS_R + 1.0f) * r;
        if (z_top > 0.5 * params.box_Z || z_bot < -0.5 * params.box_Z ||
            std::fabs(INFLOW_XY.x()) + INFLOW_RADIUS + r > 0.5 * params.box_X ||
            std::fabs(INFLOW_XY.y()) + INFLOW_RADIUS + r > 0.5 * params.box_Y) {
            std::cerr << "[error] the inflow layer (z up to " << z_top << ") is outside the box domain, which "
                      << "spans z = +/-" << 0.5 * params.box_Z << ", x = +/-" << 0.5 * params.box_X
                      << ", y = +/-" << 0.5 * params.box_Y << " (box_X/Y/Z in the JSON)" << std::endl;
            return 1;
        }
    }
    if (STOP_AT_CORE_TOP && TRIM_ABOVE_CORE_AT_END && STOP_BED_ABOVE_CORE_R <= KEEP_ABOVE_CORE_R)
        std::cout << "[warning] STOP_BED_ABOVE_CORE_R <= KEEP_ABOVE_CORE_R: the kept layer in the chute may "
                     "be incomplete" << std::endl;
    if (STOP_AT_CORE_TOP && INFLOW_HEIGHT - (INFLOW_HALF_THICKNESS_R + 1.0f) * r <= CORE_TOP_Z)
        std::cout << "[warning] the inflow slab reaches below CORE_TOP_Z; is CORE_TOP_Z set?" << std::endl;
    const int output_every = FRAME_RATE / OUTPUT_FPS;
    const double settle_time = SETTLE_TIME >= 0 ? SETTLE_TIME : params.time_end;
    const int settle_frames = (int)std::lround(settle_time * FRAME_RATE);
    const int max_fill_frames = MAX_FILL_TIME > 0 ? (int)std::lround(MAX_FILL_TIME * FRAME_RATE) : 0;
    const int checkpoint_every =
        CHECKPOINT_INTERVAL > 0 ? std::max(1, (int)std::lround(CHECKPOINT_INTERVAL * FRAME_RATE)) : 0;

    std::mt19937 rng(RNG_SEED != 0 ? RNG_SEED : (unsigned)time(NULL));
    std::uniform_real_distribution<float> spacing_dist(SPACING_MIN_R, SPACING_MAX_R);

    // ---------------- system ----------------
    ChSystemDemMesh dem_sys(params.sphere_radius, params.sphere_density,
                            ChVector3f(params.box_X, params.box_Y, params.box_Z));

    // ---------------- vessel mesh ----------------
    auto vessel_mesh = chrono_types::make_shared<ChTriangleMeshConnected>();
    if (!vessel_mesh->LoadWavefrontMesh(GetChronoDataFile(MESH_FILE), true, false)) {
        std::cerr << "[error] could not load mesh " << GetChronoDataFile(MESH_FILE) << std::endl;
        return 1;
    }
    ChMatrix33<> rotscale = MeshRotScale(MESH_ROT_X_DEG, MESH_ROT_Y_DEG, MESH_ROT_Z_DEG, MESH_SCALE);
    vessel_mesh->Transform(MESH_OFFSET, rotscale);
    dem_sys.AddMesh(vessel_mesh, MESH_MASS);

    // ---------------- system parameters ----------------
    dem_sys.EnableMeshCollision(true);
    dem_sys.SetBDFixed(true);
    dem_sys.SetVerbosity(params.verbose);
    dem_sys.SetPsiFactors(params.psi_T, params.psi_L);

    // Stiffness and damping come from the material properties.
    dem_sys.UseMaterialBasedModel(true);
    dem_sys.SetYoungModulus_SPH(YOUNG_MODULUS);
    dem_sys.SetYoungModulus_WALL(YOUNG_MODULUS);
    dem_sys.SetYoungModulus_MESH(YOUNG_MODULUS);
    dem_sys.SetPoissonRatio_SPH(POISSON_RATIO);
    dem_sys.SetPoissonRatio_WALL(POISSON_RATIO);
    dem_sys.SetPoissonRatio_MESH(POISSON_RATIO);
    dem_sys.SetRestitution_SPH(RESTITUTION);
    dem_sys.SetRestitution_WALL(RESTITUTION);
    dem_sys.SetRestitution_MESH(RESTITUTION);

    dem_sys.SetStaticFrictionCoeff_SPH2SPH(params.static_friction_coeffS2S);
    dem_sys.SetStaticFrictionCoeff_SPH2WALL(params.static_friction_coeffS2W);
    dem_sys.SetStaticFrictionCoeff_SPH2MESH(params.static_friction_coeffS2M);
    dem_sys.SetRollingCoeff_SPH2SPH(params.rolling_friction_coeffS2S);
    dem_sys.SetRollingCoeff_SPH2WALL(params.rolling_friction_coeffS2W);
    dem_sys.SetRollingCoeff_SPH2MESH(params.rolling_friction_coeffS2M);

    dem_sys.SetCohesionRatio(params.cohesion_ratio);
    dem_sys.SetAdhesionRatio_SPH2WALL(params.adhesion_ratio_s2w);
    dem_sys.SetAdhesionRatio_SPH2MESH(params.adhesion_ratio_s2m);

    double theta = GRAVITY_TILT_DEG * M_PI / 180.0;
    dem_sys.SetGravitationalAcceleration(
        ChVector3f(-cos(theta) * params.grav_Z, params.grav_Y, sin(theta) * params.grav_Z));
    dem_sys.SetParticleOutputMode(params.write_mode);
    dem_sys.SetTimeIntegrator(CHDEM_TIME_INTEGRATOR::EXTENDED_TAYLOR);
    dem_sys.SetFixedStepSize(params.step_size);
    dem_sys.SetFrictionMode(CHDEM_FRICTION_MODE::MULTI_STEP);
    dem_sys.SetRollingMode(CHDEM_ROLLING_MODE::SCHWARTZ);

    // ---------------- inflow layer sampler ----------------
    double inflow_height = INFLOW_HEIGHT;
    // Samples one layer at the current inflow height, trimmed so the total
    // never exceeds PARTICLES_MAX when TRIM_LAST_LAYER is on.
    auto sample_layer = [&](float spacing_R, int n_existing) {
        chrono::utils::ChPDSampler<float> sampler(spacing_R * r);
        ChVector3f center((float)INFLOW_XY.x(), (float)INFLOW_XY.y(), (float)inflow_height);
        auto pts = sampler.SampleCylinderZ(center, INFLOW_RADIUS, INFLOW_HALF_THICKNESS_R * r);
        if (TRIM_LAST_LAYER && n_existing + (int)pts.size() > PARTICLES_MAX)
            pts.resize(std::max(0, PARTICLES_MAX - n_existing));
        return pts;
    };

    // ---------------- first layer ----------------
    std::vector<ChVector3f> body_points = sample_layer(INITIAL_SPACING_R, 0);
    std::vector<ChVector3f> velocity(body_points.size(), INFLOW_VELOCITY);
    std::vector<ChVector3f> ang_velocity(body_points.size(), ChVector3f(0.f, 0.f, 0.f));
    if (body_points.empty()) {
        std::cerr << "[error] the inflow disk produced no pebbles; check INFLOW_RADIUS" << std::endl;
        return 1;
    }
    dem_sys.SetParticles(body_points, velocity, ang_velocity);

    // ---------------- output directory ----------------
    const std::string out_dir = OUTPUT_DIR;
    MakeDirs(out_dir);
    const std::string checkpoint_file = out_dir + "/" + CHECKPOINT_NAME;
    const bool write_csv = params.write_mode != CHDEM_OUTPUT_MODE::NONE;

    dem_sys.SetDefragmentOnInitialize(false);  // keep pebble order the same
    dem_sys.Initialize();
    std::cout << dem_sys.GetNumMeshes() << " mesh(es); first layer: " << body_points.size() << " pebbles"
              << std::endl;

    // ---------------- initial output ----------------
    char filename[512];
    if (write_csv) {
        sprintf(filename, "%s/step%06d.csv", out_dir.c_str(), 0);
        dem_sys.WriteParticleFile(std::string(filename));
    }
    sprintf(filename, "%s/vessel_mesh", out_dir.c_str());  // vessel is fixed: written once
    dem_sys.WriteMeshes(std::string(filename));

    std::cout << "Frame step " << 1.0 / FRAME_RATE << " s, output every " << output_every << " frame(s), target "
              << PARTICLES_MAX << " pebbles, settle time " << settle_time << " s" << std::endl;

    // ---------------- main loop ----------------
    const float frame_step = 1.f / FRAME_RATE;
    int n_particles = dem_sys.GetNumParticles();
    bool filled = n_particles >= PARTICLES_MAX;
    int settled_frames = 0;
    int n_layers = 1;
    int last_layer_frame = 0;
    std::string stop_reason = "reached PARTICLES_MAX";
    const int stall_frames = FULL_STALL_TIME > 0 ? (int)std::lround(FULL_STALL_TIME * FRAME_RATE) : 0;
    const float stop_bed_z = (float)(CORE_TOP_Z + STOP_BED_ABOVE_CORE_R * r);
    const int confirm_frames = std::max(1, (int)std::lround(BED_CONFIRM_TIME * FRAME_RATE));
    int bed_high_since = -1;  // frame the settled bed first reached stop_bed_z
    float settled_bed_top = -1e30f;
    auto start = std::chrono::high_resolution_clock::now();

    for (int frame = 1;; frame++) {
        dem_sys.AdvanceSimulation(frame_step);
        const double t = frame / (double)FRAME_RATE;

        if (!filled) {
            // Add a new layer once nothing is left in the inflow region.
            int n_in_inlet = dem_sys.GetNumParticleAboveZ((float)(inflow_height - INLET_CLEAR_DEPTH_R * r));
            if (n_in_inlet == 0) {
                // Re-initializing replaces all particles, so first copy the
                // current state of the existing ones. This is serial and gets
                // slower as the pebble count grows.
                body_points.resize(n_particles);
                velocity.resize(n_particles);
                ang_velocity.resize(n_particles);
                for (int n = 0; n < n_particles; n++) {
                    body_points[n] = dem_sys.GetParticlePosition(n);
                    velocity[n] = dem_sys.GetParticleVelocity(n);
                    ang_velocity[n] = dem_sys.GetParticleAngVelocity(n);
                }
                auto pts = sample_layer(spacing_dist(rng), n_particles);
                body_points.insert(body_points.end(), pts.begin(), pts.end());
                velocity.resize(body_points.size(), INFLOW_VELOCITY);
                ang_velocity.resize(body_points.size(), ChVector3f(0.f, 0.f, 0.f));

                dem_sys.SetParticles(body_points, velocity, ang_velocity);
                dem_sys.Initialize();
                n_layers++;
                last_layer_frame = frame;

                if (INFLOW_RISE_PER_LAYER > 0)
                    inflow_height = std::min(inflow_height + INFLOW_RISE_PER_LAYER, INFLOW_MAX_HEIGHT);
            }
            n_particles = dem_sys.GetNumParticles();

            // Track the settled bed height.
            bool bed_at_target = false;
            if (STOP_AT_CORE_TOP && frame % BED_CHECK_EVERY_N_FRAMES == 0) {
                settled_bed_top = -1e30f;
                for (int n = 0; n < n_particles; n++)
                    if (dem_sys.GetParticleVelocity(n).Length() < BED_SETTLED_SPEED)
                        settled_bed_top = std::max(settled_bed_top, dem_sys.GetParticlePosition(n).z());
                if (settled_bed_top >= stop_bed_z) {
                    if (bed_high_since < 0) bed_high_since = frame;
                } else {
                    bed_high_since = -1;
                }
            }
            if (bed_high_since >= 0 && frame - bed_high_since >= confirm_frames)
                bed_at_target = true;

            bool stop = false;
            if (n_particles >= PARTICLES_MAX) {
                stop = true;
                stop_reason = "reached PARTICLES_MAX";
            } else if (bed_at_target) {
                stop = true;
                stop_reason = "settled bed reached CORE_TOP_Z + " + std::to_string(STOP_BED_ABOVE_CORE_R) + "r";
            } else if (stall_frames > 0 && frame - last_layer_frame >= stall_frames) {
                stop = true;
                stop_reason = "inflow blocked for " + std::to_string(FULL_STALL_TIME) + " s (vessel full)";
            }
            if (stop) {
                filled = true;
                std::chrono::duration<double> load = std::chrono::high_resolution_clock::now() - start;
                std::cout << "Filling stopped (" << stop_reason << ") with " << n_particles << " pebbles, "
                          << n_layers << " slabs, at t=" << t << " s; wall time " << load.count()
                          << " s. Settling for " << settle_time << " s." << std::endl;
            } else if (max_fill_frames > 0 && frame >= max_fill_frames) {
                std::cerr << "[error] only " << n_particles << " of " << PARTICLES_MAX << " pebbles after "
                          << MAX_FILL_TIME << " s; stopping. Wrote fill_incomplete_" << CHECKPOINT_NAME
                          << std::endl;
                dem_sys.WriteCheckpointFile(out_dir + "/fill_incomplete_" + CHECKPOINT_NAME);
                return 2;
            }
        } else {
            settled_frames++;
        }

        if (write_csv && frame % output_every == 0) {
            sprintf(filename, "%s/step%06d.csv", out_dir.c_str(), frame);
            dem_sys.WriteParticleFile(std::string(filename));
        }
        if (checkpoint_every > 0 && frame % checkpoint_every == 0)
            dem_sys.WriteCheckpointFile(checkpoint_file);
        if (frame % STATUS_EVERY_N_FRAMES == 0)
            std::cout << "frame " << frame << "  t=" << t << " s  pebbles " << n_particles << "/" << PARTICLES_MAX
                      << "  settled bed top " << settled_bed_top << (filled ? "  (settling)" : "") << std::endl;

        if (filled && settled_frames >= settle_frames)
            break;
    }

    if (TRIM_ABOVE_CORE_AT_END) {
        // Rebuild the particle set without the pebbles above the keep height.
        const double REMOVE_ABOVE_Z = CORE_TOP_Z + KEEP_ABOVE_CORE_R * r;
        n_particles = dem_sys.GetNumParticles();
        std::vector<ChVector3f> keep_pos, keep_vel, keep_ang;
        for (int n = 0; n < n_particles; n++) {
            ChVector3f p = dem_sys.GetParticlePosition(n);
            if (p.z() > REMOVE_ABOVE_Z) continue;
            keep_pos.push_back(p);
            keep_vel.push_back(dem_sys.GetParticleVelocity(n));
            keep_ang.push_back(dem_sys.GetParticleAngVelocity(n));
        }
        std::cout << "Removing " << n_particles - (int)keep_pos.size() << " pebble(s) above z=" << REMOVE_ABOVE_Z
                  << "; " << keep_pos.size() << " remain." << std::endl;
        if (keep_pos.size() < (size_t)n_particles) {
            dem_sys.SetParticles(keep_pos, keep_vel, keep_ang);
            dem_sys.Initialize();
            if (write_csv) {
                sprintf(filename, "%s/final_trimmed.csv", out_dir.c_str());
                dem_sys.WriteParticleFile(std::string(filename));
            }
        }
    }

    std::cout << "Final pebble count: " << dem_sys.GetNumParticles()
              << " (filling stopped because: " << stop_reason << ")" << std::endl;
    std::chrono::duration<double> total = std::chrono::high_resolution_clock::now() - start;
    std::cout << total.count() << " seconds wall time" << std::endl;
    dem_sys.WriteCheckpointFile(checkpoint_file);
    std::cout << "Wrote " << checkpoint_file << std::endl;
    return 0;
}