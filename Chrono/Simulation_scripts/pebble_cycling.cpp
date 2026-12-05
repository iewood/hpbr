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
// Pebble cycling in a CAD vessel (triangle mesh), modified by Isabella
// =============================================================================
// Resumes from the checkpoint written by the fill script. Every
// RECYCLE_INTERVAL, pebbles below the outlet height (picked at random) are
// moved, as a group, onto non-overlapping drop spots in the inlet chute: first a vertical
// line on the chute axis, then side-by-side layers. A batch that can't be
// placed stops the run (see FAIL_IF_INLET_FULL). The run ends once
// PEBBLES_TO_CYCLE pebbles have been moved, and can be restarted with RESUME.
//
// All user inputs are in the USER SETTINGS block below. Friction coefficients,
// sphere radius, box size, step size and time_end come from the JSON file,
// which should be the same JSON used for the fill.
//
// IMPORTANT: the mesh settings must be identical to the fill script's, or the
// filled bed won't line up with the vessel and will blow up on the first step.
// =============================================================================

#include <iostream>
#include <string>
#include <vector>
#include <cmath>
#include <chrono>
#include <ctime>
#include <algorithm>
#include <random>
#include <fstream>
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

// ---- Files -----------------------------------------------------------------
// Paths are relative to where you run the program; nested folders are created.
const std::string CHECKPOINT_IN = "Output/fill_core/checkpoint.dat";  // from the fill script
const std::string OUTPUT_DIR = "Output/cycle_core";   // CSVs, mesh and checkpoints
const std::string CHECKPOINT_NAME = "checkpoint.dat";

// Restarting a long run: set RESUME = true to continue from the last periodic
// checkpoint in OUTPUT_DIR (CHECKPOINT_NAME + progress.txt) instead of
// CHECKPOINT_IN. The cycled count, frame number and CSV numbering carry on.
const bool RESUME = false;

// ---- Vessel mesh -----------------------------------------------------------
// MUST be identical to the fill script.
const std::string MESH_FILE = "Dec26_Straight.obj";  // resolved via GetChronoDataFile()
const float MESH_MASS = 100000.f;                    // irrelevant for a fixed vessel
const ChVector3d MESH_SCALE(1.0, 1.0, 1.0);          // e.g. 0.001 for mm -> m
const ChVector3d MESH_OFFSET(0.0, 0.0, 0.0);         // translation after rotate/scale
const double MESH_ROT_X_DEG = 0.0;
const double MESH_ROT_Y_DEG = 0.0;
const double MESH_ROT_Z_DEG = 0.0;

// ---- Recycling -------------------------------------------------------------
const double RECYCLE_INTERVAL = 1.0;   // s between batches. Must give the previous
                                       // batch time to fall clear of the drop spots;
                                       // the startup check prints the minimum.
const int BATCH_SIZE = 100;             // max pebbles moved per batch (fewer if fewer
                                       // pebbles are below the outlet)
const long PEBBLES_TO_CYCLE = 114000;  // stop after this many pebbles have been moved
                                       // from the outlet to the inlet (the last batch
                                       // is cut short to hit it exactly); 0 = no limit
const double SETTLE_TIME_AFTER_LAST_BATCH = 1.0;  // s simulated after the last batch

// ---- Outlet (which pebbles get recycled) -----------------------------------
// Pebbles with centre below Z_OUTLET (and, if OUTLET_RADIUS > 0, within that
// horizontal distance of OUTLET_XY) are candidates for recycling. Each batch
// takes BATCH_SIZE of them, chosen at random (or the lowest ones if
// PICK_RANDOM_FROM_OUTLET is false). The startup printout shows how many
// pebbles are below Z_OUTLET.
const float Z_OUTLET = -2.0f;          // m
const bool PICK_RANDOM_FROM_OUTLET = true;
const ChVector2d OUTLET_XY(0.0, 0.0);
const float OUTLET_RADIUS = -1.f;      // <= 0: any x,y

// ---- Inlet (where recycled pebbles are dropped) ----------------------------
// The inlet chute: axis at INLET_AXIS_XY, radius 0.3 m, z = 1.66 to 4.18.
// Values are pebble CENTRE positions. After the fill, the bed in the chute
// sits at about z = 1.72 (core top 1.66 + one layer).
//   INLET_RADIUS  max distance of a centre from the axis (chute radius - 1.5r)
//   INLET_Z_MIN   lowest drop height; keep it a few radii above the bed. Every
//                 spot is also checked against the real pebbles each batch and
//                 only used if CLEARANCE_R away from all of them.
//   INLET_Z_MAX   highest drop height. Higher = longer vertical line, but
//                 harder landings and a longer minimum RECYCLE_INTERVAL.
// Spots are filled in this order:
//   1) a vertical line on the axis, bottom up (if PREFER_VERTICAL_COLUMN)
//   2) side-by-side layers inside INLET_RADIUS, bottom layer first
// Or list your own drop positions in INLET_SLOTS_FILE (one "x,y,z" per line,
// '#' comments allowed); they are used in file order instead of 1) and 2).
const ChVector2d INLET_AXIS_XY(-1.03, 0.0);  // same as INFLOW_XY in the fill script
const float INLET_RADIUS = 0.25f;
const float INLET_Z_MIN = 2.0f;
const float INLET_Z_MAX = 4.0f;
const bool PREFER_VERTICAL_COLUMN = false;
const std::string INLET_SLOTS_FILE = "";     // "" = generate spots from the settings above

// If a batch can't be fully placed:
//   true  -> stop the run (writes checkpoint_at_failure.dat + a CSV first)
//   false -> place what fits; the rest wait for the next batch
const bool FAIL_IF_INLET_FULL = true;

const float SLOT_SPACING_R = 3.0f;     // spot centre spacing (3r = 1r gap)
const float CLEARANCE_R = 3.0f;        // min centre distance from existing pebbles
const float MESH_CLEARANCE_R = 1.5f;   // min centre distance from the vessel mesh
const float BOX_MARGIN_R = 4.0f;       // min distance of spots from the box walls
const ChVector3d DROP_VELOCITY(0.0, 0.0, 0.0);  // initial velocity of dropped pebbles (m/s)

// ---- Time / output ---------------------------------------------------------
const int FRAME_RATE = 100;            // simulation frames per simulated second.
                                       // Batches happen on frame boundaries.
const int OUTPUT_FPS = 5;              // CSV snapshots per simulated second
                                       // (FRAME_RATE must be a multiple of this).
                                       // A 114,000-pebble run is ~2850 s simulated:
                                       // at 50 fps that would be ~140,000 CSV files.
const double END_TIME = 0.0;           // s, optional hard time limit. 0 = none (the run
                                       // ends when PEBBLES_TO_CYCLE is reached);
                                       // < 0 = use time_end from the JSON
const double CHECKPOINT_INTERVAL = 50; // s (simulated) between restart checkpoints +
                                       // progress.txt; 0 = only at the end
const int PROFILE_EVERY_N_FRAMES = 200;// timing printout interval (frames)
const float BED_SETTLED_SPEED = 0.05f; // m/s; slower pebbles count toward the bed-top report

// ---- Randomness ------------------------------------------------------------
const unsigned RNG_SEED = 0;           // 0 = different every run (time based)

// ---- Materials / gravity ---------------------------------------------------
// Keep these identical to the fill script.
const double YOUNG_MODULUS = 8e9;      // Pa (sphere, wall, mesh)
const double POISSON_RATIO = 0.12;
const double RESTITUTION = 0.6;
const double GRAVITY_TILT_DEG = 90.0;  // 90 = gravity along -z
// ============================================================================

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

// Closest point on triangle abc to p (Ericson, Real-Time Collision Detection).
static ChVector3d ClosestPtTriangle(const ChVector3d& p, const ChVector3d& a, const ChVector3d& b,
                                    const ChVector3d& c) {
    ChVector3d ab = b - a, ac = c - a, ap = p - a;
    double d1 = ab.Dot(ap), d2 = ac.Dot(ap);
    if (d1 <= 0 && d2 <= 0) return a;
    ChVector3d bp = p - b;
    double d3 = ab.Dot(bp), d4 = ac.Dot(bp);
    if (d3 >= 0 && d4 <= d3) return b;
    double vc = d1 * d4 - d3 * d2;
    if (vc <= 0 && d1 >= 0 && d3 <= 0) return a + ab * (d1 / (d1 - d3));
    ChVector3d cp = p - c;
    double d5 = ab.Dot(cp), d6 = ac.Dot(cp);
    if (d6 >= 0 && d5 <= d6) return c;
    double vb = d5 * d2 - d1 * d6;
    if (vb <= 0 && d2 >= 0 && d6 <= 0) return a + ac * (d2 / (d2 - d6));
    double va = d3 * d6 - d5 * d4;
    if (va <= 0 && (d4 - d3) >= 0 && (d5 - d6) >= 0)
        return b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6)));
    double denom = 1.0 / (va + vb + vc);
    return a + ab * (vb * denom) + ac * (vc * denom);
}

// True if p is closer than dist to any triangle of the mesh.
static bool TooCloseToMesh(const ChTriangleMeshConnected& mesh, const ChVector3d& p, double dist) {
    const auto& V = const_cast<ChTriangleMeshConnected&>(mesh).GetCoordsVertices();
    const auto& F = const_cast<ChTriangleMeshConnected&>(mesh).GetIndicesVertexes();
    const double d2 = dist * dist;
    for (const auto& f : F) {
        const ChVector3d& a = V[f.x()];
        const ChVector3d& b = V[f.y()];
        const ChVector3d& c = V[f.z()];
        // cheap bounding-box reject
        if (p.x() + dist < std::min({a.x(), b.x(), c.x()}) || p.x() - dist > std::max({a.x(), b.x(), c.x()}) ||
            p.y() + dist < std::min({a.y(), b.y(), c.y()}) || p.y() - dist > std::max({a.y(), b.y(), c.y()}) ||
            p.z() + dist < std::min({a.z(), b.z(), c.z()}) || p.z() - dist > std::max({a.z(), b.z(), c.z()}))
            continue;
        if ((ClosestPtTriangle(p, a, b, c) - p).Length2() < d2)
            return true;
    }
    return false;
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
    const int recycle_every = std::max(1, (int)std::lround(RECYCLE_INTERVAL * FRAME_RATE));
    const int output_every = FRAME_RATE / OUTPUT_FPS;
    const int checkpoint_every =
        CHECKPOINT_INTERVAL > 0 ? std::max(1, (int)std::lround(CHECKPOINT_INTERVAL * FRAME_RATE)) : 0;
    const double end_time = END_TIME > 0 ? END_TIME : (END_TIME < 0 ? params.time_end : 0.0);
    const long n_frames = end_time > 0 ? std::lround(end_time * FRAME_RATE) : 0;  // 0 = no limit
    if (PEBBLES_TO_CYCLE <= 0 && n_frames == 0) {
        std::cerr << "[error] with PEBBLES_TO_CYCLE = 0 and END_TIME = 0 the run would never end" << std::endl;
        return 1;
    }
    const int settle_frames = (int)std::lround(SETTLE_TIME_AFTER_LAST_BATCH * FRAME_RATE);
    if (std::fabs(recycle_every - RECYCLE_INTERVAL * FRAME_RATE) > 1e-6)
        std::cout << "[note] RECYCLE_INTERVAL rounded to " << recycle_every / (double)FRAME_RATE << " s" << std::endl;

    // Box domain is centred on the origin. The box actually used is the one
    // stored in the checkpoint; this assumes the JSON matches the fill's JSON.
    const float bd_z_min = -0.5f * params.box_Z, bd_z_max = 0.5f * params.box_Z;
    const float box_margin = BOX_MARGIN_R * r;
    auto inside_box = [&](const ChVector3d& p) {
        return std::fabs(p.x()) <= 0.5 * params.box_X - box_margin &&
               std::fabs(p.y()) <= 0.5 * params.box_Y - box_margin && p.z() >= bd_z_min + box_margin &&
               p.z() <= bd_z_max - box_margin;
    };
    if (INLET_SLOTS_FILE.empty()) {
        if (INLET_Z_MAX < INLET_Z_MIN || INLET_RADIUS < 0) {
            std::cerr << "[error] need INLET_Z_MIN <= INLET_Z_MAX and INLET_RADIUS >= 0" << std::endl;
            return 1;
        }
        if (Z_OUTLET >= INLET_Z_MIN) {
            std::cerr << "[error] Z_OUTLET must be below INLET_Z_MIN" << std::endl;
            return 1;
        }
        for (double dx : {-1.0, 1.0})
            for (double dy : {-1.0, 1.0})
                for (double z : {(double)INLET_Z_MIN, (double)INLET_Z_MAX}) {
                    ChVector3d corner(INLET_AXIS_XY.x() + dx * INLET_RADIUS, INLET_AXIS_XY.y() + dy * INLET_RADIUS, z);
                    if (!inside_box(corner)) {
                        std::cerr << "[error] inlet region reaches outside the box domain (or within "
                                  << BOX_MARGIN_R << "r of its walls) at " << corner << std::endl;
                        return 1;
                    }
                }
    }

    std::mt19937 rng(RNG_SEED != 0 ? RNG_SEED : (unsigned)time(NULL));

    // ---------------- system ----------------
    const std::string out_dir = OUTPUT_DIR;
    MakeDirs(out_dir);
    const std::string checkpoint_out = out_dir + "/" + CHECKPOINT_NAME;
    const std::string progress_file = out_dir + "/progress.txt";

    long start_frame = 0, total_recycled = 0;
    int batches_done = 0;
    std::string checkpoint_in = CHECKPOINT_IN;
    if (RESUME) {
        std::ifstream pin(progress_file);
        std::string key;
        bool got_frame = false, got_cycled = false;
        while (pin >> key) {
            if (key == "frame") got_frame = static_cast<bool>(pin >> start_frame);
            else if (key == "cycled") got_cycled = static_cast<bool>(pin >> total_recycled);
            else if (key == "batches") pin >> batches_done;
            else pin.ignore(1000, '\n');
        }
        if (!got_frame || !got_cycled) {
            std::cerr << "[error] RESUME is on but " << progress_file << " is missing or incomplete" << std::endl;
            return 1;
        }
        checkpoint_in = checkpoint_out;
        std::cout << "Resuming at frame " << start_frame << " (t=" << start_frame / (double)FRAME_RATE << " s) with "
                  << total_recycled << " pebbles already cycled" << std::endl;
    }
    std::cout << "Loading checkpoint: " << checkpoint_in << std::endl;
    ChSystemDemMesh dem_sys(checkpoint_in);

    // ---------------- vessel mesh ----------------
    auto vessel_mesh = chrono_types::make_shared<ChTriangleMeshConnected>();
    if (!vessel_mesh->LoadWavefrontMesh(GetChronoDataFile(MESH_FILE), true, false)) {
        std::cerr << "[error] could not load mesh " << GetChronoDataFile(MESH_FILE) << std::endl;
        return 1;
    }
    ChMatrix33<> rotscale = MeshRotScale(MESH_ROT_X_DEG, MESH_ROT_Y_DEG, MESH_ROT_Z_DEG, MESH_SCALE);
    vessel_mesh->Transform(MESH_OFFSET, rotscale);
    unsigned int vessel_id = dem_sys.AddMesh(vessel_mesh, MESH_MASS);
    {
        ChVector3d lo(1e30, 1e30, 1e30), hi(-1e30, -1e30, -1e30);
        for (const auto& v : vessel_mesh->GetCoordsVertices())
            for (int k = 0; k < 3; k++) { lo[k] = std::min(lo[k], v[k]); hi[k] = std::max(hi[k], v[k]); }
        std::cout << "Vessel mesh: " << vessel_mesh->GetNumTriangles() << " triangles, extent [" << lo << "] to ["
                  << hi << "]" << std::endl;
    }

    // ---------------- system parameters (same as the fill script) ----------------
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

    dem_sys.SetDefragmentOnInitialize(false);  // keep pebble order the same
    dem_sys.Initialize();
    const int n_particles = dem_sys.GetNumParticles();

    // Fixed vessel: identity pose, zero velocity (re-applied every frame).
    auto hold_vessel = [&]() {
        dem_sys.ApplyMeshMotion(vessel_id, ChVector3d(0, 0, 0), ChQuaternion<>(1, 0, 0, 0), ChVector3d(0, 0, 0),
                                ChVector3d(0, 0, 0));
    };
    hold_vessel();

    {   // where the bed is, to help set Z_OUTLET
        float zmin = 1e30f, zmax = -1e30f;
        int n_below = 0;
        for (int n = 0; n < n_particles; n++) {
            float z = dem_sys.GetParticlePosition(n).z();
            zmin = std::min(zmin, z);
            zmax = std::max(zmax, z);
            if (z < Z_OUTLET) n_below++;
        }
        std::cout << "Loaded " << n_particles << " pebbles, centres from z=" << zmin << " to z=" << zmax << "; "
                  << n_below << " are below Z_OUTLET=" << Z_OUTLET << std::endl;
        if (zmin >= Z_OUTLET)
            std::cout << "[warning] no pebble is below Z_OUTLET yet, so nothing will be recycled until one is"
                      << std::endl;
    }

    const bool write_csv = params.write_mode != CHDEM_OUTPUT_MODE::NONE;

    // ---------------- inlet drop spots (computed once) ----------------
    // Spots are kept in groups, filled in group order. Side-by-side layers are
    // shuffled each batch so pebbles spread evenly; the vertical line and any
    // user-supplied list keep their order.
    const float slot_spacing = SLOT_SPACING_R * r;
    const double mesh_clear = MESH_CLEARANCE_R * r;
    struct SlotGroup {
        std::vector<ChVector3f> pts;
        bool shuffle;
    };
    std::vector<SlotGroup> groups;

    if (!INLET_SLOTS_FILE.empty()) {
        // User-supplied drop positions: any problem is a hard error.
        std::ifstream in(INLET_SLOTS_FILE);
        if (!in) {
            std::cerr << "[error] cannot open INLET_SLOTS_FILE " << INLET_SLOTS_FILE << std::endl;
            return 1;
        }
        SlotGroup g{{}, false};
        std::string line;
        int lineno = 0;
        while (std::getline(in, line)) {
            lineno++;
            auto hash = line.find('#');
            if (hash != std::string::npos) line = line.substr(0, hash);
            std::replace(line.begin(), line.end(), ',', ' ');
            std::istringstream ss(line);
            double x, y, z;
            if (!(ss >> x >> y >> z)) continue;  // blank / comment line
            ChVector3d p(x, y, z);
            if (!inside_box(p)) {
                std::cerr << "[error] spot on line " << lineno << " " << p << " is outside the box domain" << std::endl;
                return 1;
            }
            if (z <= Z_OUTLET) {
                std::cerr << "[error] spot on line " << lineno << " is below Z_OUTLET" << std::endl;
                return 1;
            }
            if (TooCloseToMesh(*vessel_mesh, p, mesh_clear)) {
                std::cerr << "[error] spot on line " << lineno << " " << p << " is within " << MESH_CLEARANCE_R
                          << "r of the vessel mesh" << std::endl;
                return 1;
            }
            ChVector3f pf((float)x, (float)y, (float)z);
            for (const auto& q : g.pts)
                if ((q - pf).Length() < 2.05f * r) {
                    std::cerr << "[error] spot on line " << lineno << " overlaps an earlier spot" << std::endl;
                    return 1;
                }
            g.pts.push_back(pf);
        }
        std::cout << "Inlet: " << g.pts.size() << " user-supplied spots from " << INLET_SLOTS_FILE << std::endl;
        groups.push_back(g);
    } else {
        int n_levels = 1 + (int)std::floor((INLET_Z_MAX - INLET_Z_MIN) / slot_spacing + 1e-4);
        if (PREFER_VERTICAL_COLUMN) {
            SlotGroup col{{}, false};
            for (int l = 0; l < n_levels; l++) {
                ChVector3d p(INLET_AXIS_XY.x(), INLET_AXIS_XY.y(), INLET_Z_MIN + l * slot_spacing);
                if (TooCloseToMesh(*vessel_mesh, p, mesh_clear)) {
                    std::cout << "[warning] axis spot at z=" << p.z()
                              << " is too close to the vessel mesh; skipped (is INLET_AXIS_XY right?)" << std::endl;
                    continue;
                }
                col.pts.push_back(ChVector3f((float)p.x(), (float)p.y(), (float)p.z()));
            }
            std::cout << "Inlet vertical line: " << col.pts.size() << " spot(s)" << std::endl;
            groups.push_back(col);
        }
        chrono::utils::ChPDSampler<float> sampler(slot_spacing);
        auto disk = sampler.SampleCylinderZ(ChVector3f(0, 0, 0), INLET_RADIUS, 0.0f);
        int skipped_mesh = 0;
        for (int l = 0; l < n_levels; l++) {
            SlotGroup layer{{}, true};
            for (const auto& s : disk) {
                ChVector3d p(INLET_AXIS_XY.x() + s.x(), INLET_AXIS_XY.y() + s.y(), INLET_Z_MIN + l * slot_spacing);
                if (TooCloseToMesh(*vessel_mesh, p, mesh_clear)) { skipped_mesh++; continue; }
                layer.pts.push_back(ChVector3f((float)p.x(), (float)p.y(), (float)p.z()));
            }
            groups.push_back(layer);
        }
        std::cout << "Inlet side-by-side layers: " << n_levels << " from z=" << INLET_Z_MIN << " to z="
                  << INLET_Z_MIN + (n_levels - 1) * slot_spacing << ", " << disk.size() << " spots each, "
                  << skipped_mesh << " dropped for being too close to the mesh" << std::endl;
    }

    float slot_z_min = 1e30f, slot_z_max = -1e30f;
    for (const auto& g : groups)
        for (const auto& s : g.pts) {
            slot_z_min = std::min(slot_z_min, s.z());
            slot_z_max = std::max(slot_z_max, s.z());
        }

    const float c2 = (CLEARANCE_R * r) * (CLEARANCE_R * r);
    // Pebbles placed in the same batch start together and fall together, so
    // they only need to not overlap each other. Slightly under the spot
    // spacing so float rounding never rejects an exactly spaced spot.
    const float placed_clear =
        INLET_SLOTS_FILE.empty() ? std::min(CLEARANCE_R, SLOT_SPACING_R) * r * 0.99f : 2.0f * r;
    const float c2_placed = placed_clear * placed_clear;

    // Choose up to n_wanted spots, given pebbles that may block them.
    auto plan_batch = [&](const std::vector<ChVector3f>& existing, size_t n_wanted, int* n_blocked) {
        std::vector<ChVector3f> chosen;
        int blocked = 0;
        for (auto& g : groups) {
            if (chosen.size() >= n_wanted) break;
            if (g.shuffle) std::shuffle(g.pts.begin(), g.pts.end(), rng);
            for (const auto& s : g.pts) {
                if (chosen.size() >= n_wanted) break;
                bool ok = true;
                for (const auto& q : existing)
                    if ((q - s).Length2() < c2) { ok = false; blocked++; break; }
                if (!ok) continue;
                for (const auto& q : chosen)
                    if ((q - s).Length2() < c2_placed) { ok = false; break; }
                if (ok) chosen.push_back(s);
            }
        }
        if (n_blocked) *n_blocked = blocked;
        return chosen;
    };

    // Capacity of an EMPTY inlet: below BATCH_SIZE the settings can never fit a batch.
    size_t capacity = plan_batch({}, (size_t)-1, nullptr).size();
    std::cout << "Inlet capacity (empty inlet): " << capacity << " pebbles per batch" << std::endl;
    if ((int)capacity < BATCH_SIZE) {
        if (FAIL_IF_INLET_FULL) {
            std::cerr << "[error] the inlet can hold at most " << capacity << " pebbles but BATCH_SIZE is "
                      << BATCH_SIZE << ". Enlarge INLET_RADIUS / the z range, or reduce BATCH_SIZE." << std::endl;
            return 1;
        }
        std::cout << "[warning] inlet capacity below BATCH_SIZE; batches will be partial" << std::endl;
    }

    // Minimum RECYCLE_INTERVAL: the highest dropped pebble must fall below the
    // lowest spot minus the clearance before the next batch, otherwise the
    // previous batch still blocks the spots (free fall, ignoring the landing).
    {
        double drop = slot_z_max - (slot_z_min - CLEARANCE_R * r);
        double v0 = -DROP_VELOCITY.z();  // downward speed
        double g = std::fabs(params.grav_Z);
        double t_min = g > 0 ? (-v0 + std::sqrt(v0 * v0 + 2 * g * drop)) / g : 0;
        std::cout << "Minimum RECYCLE_INTERVAL for these drop spots: about " << t_min << " s (set: "
                  << recycle_every / (double)FRAME_RATE << " s)" << std::endl;
        if (recycle_every / (double)FRAME_RATE < t_min)
            std::cout << "[warning] RECYCLE_INTERVAL is shorter than that; batches will find the spots blocked"
                      << (FAIL_IF_INLET_FULL ? " and the run will stop." : ".") << std::endl;
    }

    // ---------------- main loop ----------------
    std::vector<ChVector3f> pos(n_particles);
    std::vector<int> outlet_ids;
    std::vector<ChVector3f> near_inlet;

    double advance_s = 0, recycle_s = 0;
    int profiled = 0;
    long last_batch_frame = -1;

    // Checkpoint and progress are written together so a restart is consistent.
    auto save_checkpoint = [&](long frame) {
        dem_sys.WriteCheckpointFile(checkpoint_out);
        std::ofstream pout(progress_file);
        pout << "frame " << frame << "\ncycled " << total_recycled << "\nbatches " << batches_done
             << "\n# simulated time " << frame / (double)FRAME_RATE << " s\n";
    };

    char filename[512];
    if (write_csv && !RESUME) {
        sprintf(filename, "%s/step%06d.csv", out_dir.c_str(), 0);
        dem_sys.WriteParticleFile(std::string(filename));
    }
    sprintf(filename, "%s/vessel_mesh", out_dir.c_str());  // vessel is fixed: written once
    dem_sys.WriteMeshes(std::string(filename));

    std::cout << "Frame step " << 1.0 / FRAME_RATE << " s, output every " << output_every << " frame(s), batch of "
              << BATCH_SIZE << " every " << recycle_every << " frame(s), target "
              << (PEBBLES_TO_CYCLE > 0 ? std::to_string(PEBBLES_TO_CYCLE) + " pebbles cycled" : "unlimited")
              << ", time limit " << (n_frames > 0 ? std::to_string(end_time) + " s" : "none") << std::endl;
    if (PEBBLES_TO_CYCLE > 0)
        std::cout << "At a full batch every " << recycle_every / (double)FRAME_RATE << " s this needs about "
                  << std::ceil((PEBBLES_TO_CYCLE - total_recycled) / (double)BATCH_SIZE) * recycle_every /
                         (double)FRAME_RATE
                  << " s of simulated time." << std::endl;
    bool finished = false;

    auto wall_start = std::chrono::high_resolution_clock::now();
    const float frame_step = 1.f / FRAME_RATE;
    long frame = start_frame;
    while (true) {
        frame++;
        if (n_frames > 0 && frame > n_frames) {
            frame--;
            std::cout << "Time limit " << end_time << " s reached before the target; " << total_recycled
                      << " pebbles cycled. Set RESUME = true to continue from the checkpoint." << std::endl;
            break;
        }
        hold_vessel();
        auto t0 = std::chrono::high_resolution_clock::now();
        dem_sys.AdvanceSimulation(frame_step);
        advance_s += std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t0).count();
        const double t = frame / (double)FRAME_RATE;

        const long remaining = PEBBLES_TO_CYCLE > 0 ? PEBBLES_TO_CYCLE - total_recycled : BATCH_SIZE;
        if (remaining > 0 && frame % recycle_every == 0) {
            auto tr0 = std::chrono::high_resolution_clock::now();

            float max_speed = 0.f, bed_top = -1e30f, top_near_inlet = -1e30f;
            outlet_ids.clear();
            near_inlet.clear();
            for (int n = 0; n < n_particles; n++) {
                pos[n] = dem_sys.GetParticlePosition(n);
                float sp = dem_sys.GetParticleVelocity(n).Length();
                max_speed = std::max(max_speed, sp);
                if (sp < BED_SETTLED_SPEED) bed_top = std::max(bed_top, pos[n].z());
                if (pos[n].z() < Z_OUTLET) {
                    bool in_radius = OUTLET_RADIUS <= 0 ||
                        std::hypot(pos[n].x() - OUTLET_XY.x(), pos[n].y() - OUTLET_XY.y()) < OUTLET_RADIUS;
                    if (in_radius) outlet_ids.push_back(n);
                }
                if (pos[n].z() > slot_z_min - CLEARANCE_R * r) {
                    near_inlet.push_back(pos[n]);
                    top_near_inlet = std::max(top_near_inlet, pos[n].z());
                }
            }
            const size_t n_candidates = outlet_ids.size();
            if (PICK_RANDOM_FROM_OUTLET)
                std::shuffle(outlet_ids.begin(), outlet_ids.end(), rng);
            else
                std::sort(outlet_ids.begin(), outlet_ids.end(),
                          [&pos](int a, int b) { return pos[a].z() < pos[b].z(); });
            const size_t wanted = (size_t)std::min<long>(BATCH_SIZE, remaining);
            if (outlet_ids.size() > wanted) outlet_ids.resize(wanted);

            // Plan first and apply only if acceptable, so a failed batch never
            // leaves the system half-modified.
            int n_blocked = 0;
            auto chosen = plan_batch(near_inlet, outlet_ids.size(), &n_blocked);

            if (chosen.size() < outlet_ids.size() && FAIL_IF_INLET_FULL) {
                std::cerr << "\n[error] t=" << t << ": could fit only " << chosen.size() << " of "
                          << outlet_ids.size() << " pebbles in the inlet.\n"
                          << "  spots blocked by existing pebbles: " << n_blocked << "\n"
                          << "  highest pebble at/above the inlet: z=" << top_near_inlet
                          << " (lowest spot z=" << slot_z_min << ", clearance " << CLEARANCE_R * r << ")\n"
                          << "  settled bed top: z=" << bed_top << "\n"
                          << "  Lengthen RECYCLE_INTERVAL, raise INLET_Z_MIN, lower INLET_Z_MAX, widen\n"
                          << "  INLET_RADIUS or lower BATCH_SIZE." << std::endl;
                sprintf(filename, "%s/step%06ld_failure.csv", out_dir.c_str(), frame);
                dem_sys.WriteParticleFile(std::string(filename));
                dem_sys.WriteCheckpointFile(out_dir + "/checkpoint_at_failure.dat");
                std::cerr << "  wrote " << filename << " and checkpoint_at_failure.dat" << std::endl;
                return 2;
            }

            for (size_t k = 0; k < chosen.size(); k++) {
                const auto& s = chosen[k];
                dem_sys.SetParticlePosition(outlet_ids[k], ChVector3d(s.x(), s.y(), s.z()));
                dem_sys.SetParticleVelocity(outlet_ids[k], DROP_VELOCITY);
            }

            if (!chosen.empty()) {
                batches_done++;
                total_recycled += chosen.size();
                last_batch_frame = frame;
            }
            std::cout << "t=" << t << "  batch " << batches_done << ": moved " << chosen.size() << "/"
                      << outlet_ids.size() << " (of " << n_candidates << " below Z_OUTLET)  settled bed top " << bed_top << "  max speed " << max_speed
                      << " m/s  total cycled " << total_recycled
                      << (PEBBLES_TO_CYCLE > 0 ? " / " + std::to_string(PEBBLES_TO_CYCLE) : "") << std::endl;
            if (chosen.size() < outlet_ids.size())
                std::cout << "  [note] inlet full; " << outlet_ids.size() - chosen.size()
                          << " pebble(s) wait for the next batch" << std::endl;

            recycle_s += std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - tr0).count();
        }

        if (++profiled >= PROFILE_EVERY_N_FRAMES) {
            std::cout << "  [profile] last " << profiled << " frames: AdvanceSimulation " << advance_s
                      << " s, recycling " << recycle_s << " s";
            if (PEBBLES_TO_CYCLE > 0 && total_recycled < PEBBLES_TO_CYCLE) {
                double wall_per_sim_s = (advance_s + recycle_s) / (profiled / (double)FRAME_RATE);
                double sim_left = std::ceil((PEBBLES_TO_CYCLE - total_recycled) / (double)BATCH_SIZE) *
                                      recycle_every / (double)FRAME_RATE + SETTLE_TIME_AFTER_LAST_BATCH;
                std::cout << "; estimated wall time left " << sim_left * wall_per_sim_s / 3600.0 << " h";
            }
            std::cout << std::endl;
            advance_s = recycle_s = 0;
            profiled = 0;
        }

        if (write_csv && frame % output_every == 0) {
            sprintf(filename, "%s/step%06ld.csv", out_dir.c_str(), frame);
            dem_sys.WriteParticleFile(std::string(filename));
        }
        if (checkpoint_every > 0 && frame % checkpoint_every == 0)
            save_checkpoint(frame);

        if (PEBBLES_TO_CYCLE > 0 && total_recycled >= PEBBLES_TO_CYCLE && frame - last_batch_frame >= settle_frames) {
            finished = true;
            std::cout << "All " << PEBBLES_TO_CYCLE << " pebbles cycled and settled; stopping at t=" << t << " s"
                      << std::endl;
            break;
        }
    }

    std::chrono::duration<double> wall = std::chrono::high_resolution_clock::now() - wall_start;
    std::cout << wall.count() << " seconds wall time, " << batches_done << " batches, " << total_recycled
              << " pebbles cycled" << (finished ? "" : " (target not reached)") << std::endl;
    save_checkpoint(frame);
    std::cout << "Wrote " << checkpoint_out << std::endl;
    return 0;
}