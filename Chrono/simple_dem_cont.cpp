// Modified Chrono DEM code to resume from a checkpoint without adding new particles
// =============================================================================

#include <iostream>
#include <string>
#include <vector>
#include <cmath>
#include <chrono>
#include <ctime>

#include "chrono/core/ChVector2.h"
#include "chrono/core/ChMatrix33.h"

#include "chrono_dem/physics/ChSystemDem.h"

#include "chrono_dem/utils/ChDemJsonParser.h"
#include "chrono/utils/ChUtilsSamplers.h"

#include "chrono_thirdparty/filesystem/path.h"

#include "chrono/core/ChDataPath.h"

#include <chrono/geometry/ChTriangleMeshConnected.h> 
#include <fstream>

using namespace chrono;
using namespace chrono::dem;

int main(int argc, char* argv[]) {
    srand(time(NULL));
    ChDemSimulationParameters params;

    // add custom printing
    bool custom_print = true;

    if (argc != 2 || ParseJSON(GetChronoDataFile(argv[1]), params) == false) {
        std::cout << "Usage:\n./demo_DEM_ballcosim <json_file>" << std::endl;
        return 1;
    }

    std::string checkpoint_file_settled = "../tracking/DEMO_OUTPUT/simple_dem/Run2_80k_0811/checkpoint.dat";
    ChSystemDemMesh dem_sys(checkpoint_file_settled);
    std::cout << "Loading checkpoint: " << checkpoint_file_settled << std::endl;

    float vessel_mass = 100000;
    ChVector3f scaling(1.f, 1.f, 1.f);
    auto vessel_mesh = chrono_types::make_shared<ChTriangleMeshConnected>();
    vessel_mesh->LoadWavefrontMesh(GetChronoDataFile("tricyl_0811C.obj"), true, false); //EDIT load vessel .obj file
    vessel_mesh->Transform(ChVector3f(0, 0, 2.75), ChMatrix33<>(scaling)); //EDIT shifting the vessel
    dem_sys.AddMesh(vessel_mesh, vessel_mass);

    dem_sys.EnableMeshCollision(true);
    dem_sys.SetBDFixed(true);
    dem_sys.SetVerbosity(params.verbose);
    dem_sys.SetPsiFactors(params.psi_T, params.psi_L);

    dem_sys.SetKn_SPH2SPH(params.normalStiffS2S);
    dem_sys.SetKn_SPH2WALL(params.normalStiffS2W);
    dem_sys.SetKn_SPH2MESH(params.normalStiffS2M);
    dem_sys.SetGn_SPH2SPH(params.normalDampS2S);
    dem_sys.SetGn_SPH2WALL(params.normalDampS2W);
    dem_sys.SetGn_SPH2MESH(params.normalDampS2M);

    dem_sys.SetKt_SPH2SPH(params.tangentStiffS2S);
    dem_sys.SetKt_SPH2WALL(params.tangentStiffS2W);
    dem_sys.SetKt_SPH2MESH(params.tangentStiffS2M);
    dem_sys.SetGt_SPH2SPH(params.tangentDampS2S);
    dem_sys.SetGt_SPH2WALL(params.tangentDampS2W);
    dem_sys.SetGt_SPH2MESH(params.tangentDampS2M);

    dem_sys.UseMaterialBasedModel(true);
    dem_sys.SetYoungModulus_SPH(8e9);
    dem_sys.SetYoungModulus_WALL(8e9);
    dem_sys.SetYoungModulus_MESH(8e9);
    dem_sys.SetPoissonRatio_SPH(0.12);
    dem_sys.SetPoissonRatio_WALL(0.12);
    dem_sys.SetPoissonRatio_MESH(0.12);
    dem_sys.SetRestitution_SPH(0.6);
    dem_sys.SetRestitution_WALL(0.6);
    dem_sys.SetRestitution_MESH(0.6);

    dem_sys.SetStaticFrictionCoeff_SPH2SPH(params.static_friction_coeffS2S);
    dem_sys.SetStaticFrictionCoeff_SPH2WALL(params.static_friction_coeffS2W);
    dem_sys.SetStaticFrictionCoeff_SPH2MESH(params.static_friction_coeffS2M);
    dem_sys.SetRollingCoeff_SPH2SPH(params.rolling_friction_coeffS2S);
    dem_sys.SetRollingCoeff_SPH2WALL(params.rolling_friction_coeffS2W);
    dem_sys.SetRollingCoeff_SPH2MESH(params.rolling_friction_coeffS2M);

    dem_sys.SetCohesionRatio(params.cohesion_ratio);
    dem_sys.SetAdhesionRatio_SPH2WALL(params.adhesion_ratio_s2w);
    dem_sys.SetAdhesionRatio_SPH2MESH(params.adhesion_ratio_s2m);

    double theta = 90 * M_PI / 180.0; //EDIT
    dem_sys.SetGravitationalAcceleration(ChVector3f(-cos(theta) * params.grav_Z, params.grav_Y, sin(theta) * params.grav_Z));
    dem_sys.SetParticleOutputMode(params.write_mode);
    dem_sys.SetTimeIntegrator(CHDEM_TIME_INTEGRATOR::EXTENDED_TAYLOR);
    dem_sys.SetFixedStepSize(params.step_size);
    dem_sys.SetFrictionMode(CHDEM_FRICTION_MODE::MULTI_STEP);
    dem_sys.SetRollingMode(CHDEM_ROLLING_MODE::SCHWARTZ);

    dem_sys.Initialize();
    std::cout << "Initialized with " << dem_sys.GetNumParticles() << " particles" << std::endl;

    std::string out_dir;
    if (params.write_mode != CHDEM_OUTPUT_MODE::NONE) {
        out_dir = GetChronoOutputPath() + "simple_dem/";
        filesystem::create_directory(filesystem::path(out_dir));
        out_dir = out_dir + params.output_dir;
        filesystem::create_directory(filesystem::path(out_dir));
    }

    std::string checkpoint_file = out_dir + "/checkpoint.dat";

    int fps = 50; //EDIT changes frames per second
    int fps_print = 5; //EDIT changes how frequently csv is printed, i.e. if  fps=50 and fps_print=5 then a csv is printed ever 1/(50/5) seconds
    float frame_step = 1.f / fps;
    float curr_time = 0;
    int currframe = 6810; //EDIT change to last frame of previous sim, value chosen may change if fps_print ≠ 1
    unsigned int total_frames = (unsigned int)(params.time_end * fps + currframe);

    char filename[100];
    char mesh_filename[100];
    sprintf(filename, "%s/step%06d.csv", out_dir.c_str(), currframe++);
    sprintf(mesh_filename, "%s/step%06d_mesh", out_dir.c_str(), currframe);
    dem_sys.WriteParticleFile(std::string(filename));
    dem_sys.WriteMeshes(std::string(mesh_filename));

    std::cout << "frame step is " << frame_step << std::endl;
    auto start = std::chrono::high_resolution_clock::now();

    while (curr_time < params.time_end) {
        dem_sys.AdvanceSimulation(frame_step);

        printf("rendering frame %u\n", currframe);
        sprintf(filename, "%s/step%06d.csv", out_dir.c_str(), currframe++);
        sprintf(mesh_filename, "%s/step%06d_mesh", out_dir.c_str(), currframe);
       
       // outputing based on fps_print
        if (currframe % (fps / fps_print) == 0) {
            sprintf(filename, "%s/step%06d.csv", out_dir.c_str(), currframe);
            dem_sys.WriteParticleFile(std::string(filename));

            //custom csv outputting, prints only a set number of particles, this can safely be commented out
            //I use this for good visualization to see how pebbles are moving and that they've exited as I want
            if (custom_print) {

                char tracked_filename[100];
                sprintf(tracked_filename, "%s/step%06d_tracked.csv", out_dir.c_str(), currframe);
                std::ofstream tracked_file(tracked_filename);
                tracked_file << "time,particle_id,x,y,z\n";

                for (int i = 50000; i <= 50500; i++) {
                    ChVector3f pos = dem_sys.GetParticlePosition(i);
                    tracked_file << curr_time << "," << i << ","
                    << pos.x() << "," << pos.y() << "," << pos.z() << "\n";
                }

                tracked_file.close();
            }
        }

        curr_time += frame_step;
    }

    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> time_sec = end - start;
    std::cout << time_sec.count() << " seconds" << std::endl;

    dem_sys.WriteCheckpointFile(checkpoint_file);
    return 0;
}