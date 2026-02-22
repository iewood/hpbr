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
// Authors: David Reger
// =============================================================================
// Simple Chrono::Dem example packing of a cylindrical bed with sperical particles.
// Pebbles are sampled in cylindrical sheets and dropped into the vessel.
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

//XX Script for testing CAD

using namespace chrono;
using namespace chrono::dem;

// -----------------------------------------------------------------------------
// Show command line usage
// -----------------------------------------------------------------------------
int main(int argc, char* argv[]) {
    srand(time(NULL));
    ChDemSimulationParameters params;

std::cout << "Running Repose Check With Custom CSV Writing" << std::endl;

//for custom csv output
bool started_tracking = false;

//for printing time
bool pebbles_added = false;

    // Some of the default values are overwritten by user via command line
    if (argc != 2 || ParseJSON(GetChronoDataFile(argv[1]), params) == false) {
        std::cout << "Usage:\n./demo_DEM_ballcosim <json_file>" << std::endl;
        return 1;
    }

    // Setup simulation
    double cylinder_Z = params.box_Z/2.0;
    //double fill_top = params.box_Z/2.0-1.1*params.sphere_radius;
    ChVector3f BCcenter(0.f,0.f,0.f);
    float aspect_ratio = 30;
    double inflow_height = params.box_Z/2.0-1.1*params.sphere_radius;
	double inflow_max_height = params.box_Z/2.0-1.1*params.sphere_radius;;
	double inflow_radius = params.sphere_radius*aspect_ratio; //EDIT change size of disc adding new pebbles

    //Pebble Material Properties
    double ElasticModulus = 8e9;
	double PoissonRatio = 0.12;
	double COR = 0.6;

	//Desired number of particles
    int particles_max = 100000; //EDIT change number of total particles

	ChVector3f position;
    ChVector3f particle_velocity;
	ChVector3f particle_ang_velocity;

    ChSystemDemMesh dem_sys(params.sphere_radius, params.sphere_density,
                        ChVector3f (params.box_X, params.box_Y, params.box_Z));
	
	float core_radius = aspect_ratio*params.sphere_radius;

   //TO LOAD IN A CAD FILE THAT WILL INTERACT WITH THE PEBBLES
    float vessel_mass = 100000; 
    ChVector3f scaling(1.f,1.f,1.f);
    //auto vessel_mesh = chrono_types::make_shared<geometry::ChTriangleMeshConnected>();
    auto vessel_mesh = chrono_types::make_shared<ChTriangleMeshConnected>();
    vessel_mesh->LoadWavefrontMesh(GetChronoDataFile("dimpled_flowing_closedC.obj"), true, false); //EDIT load vessel .obj file
    vessel_mesh->Transform(ChVector3f(0, -1.9, 0.75), ChMatrix33<>(scaling)); //EDIT shifting the vessel
    auto vessel_mesh_id = dem_sys.AddMesh(vessel_mesh, vessel_mass);
    
	//Setting System Parameters (most from .json file)
	dem_sys.EnableMeshCollision(true);
    dem_sys.SetBDFixed(true);
    dem_sys.SetVerbosity(params.verbose);
    dem_sys.SetPsiFactors(params.psi_T, params.psi_L);

    // FOR SETTING STIFFNESS AND DAMPING BASED ON MATERIAL PROPERTIES
	dem_sys.UseMaterialBasedModel(true);    

	dem_sys.SetYoungModulus_SPH(ElasticModulus);
    dem_sys.SetYoungModulus_WALL(ElasticModulus);
	dem_sys.SetYoungModulus_MESH(ElasticModulus);

	dem_sys.SetPoissonRatio_SPH(PoissonRatio);
	dem_sys.SetPoissonRatio_WALL(PoissonRatio);
	dem_sys.SetPoissonRatio_MESH(PoissonRatio);

	dem_sys.SetRestitution_SPH(COR);
	dem_sys.SetRestitution_WALL(COR);
	dem_sys.SetRestitution_MESH(COR);

    dem_sys.SetStaticFrictionCoeff_SPH2SPH(params.static_friction_coeffS2S);
    dem_sys.SetStaticFrictionCoeff_SPH2WALL(params.static_friction_coeffS2W);
    dem_sys.SetStaticFrictionCoeff_SPH2MESH(params.static_friction_coeffS2M);

	dem_sys.SetRollingCoeff_SPH2SPH(params.rolling_friction_coeffS2S);
    dem_sys.SetRollingCoeff_SPH2WALL(params.rolling_friction_coeffS2W);
    dem_sys.SetRollingCoeff_SPH2MESH(params.rolling_friction_coeffS2M);

    dem_sys.SetCohesionRatio(params.cohesion_ratio);
    dem_sys.SetAdhesionRatio_SPH2WALL(params.adhesion_ratio_s2w);
	dem_sys.SetAdhesionRatio_SPH2MESH(params.adhesion_ratio_s2m);

    //EDIT change angle of gravity 
    double theta = 90 * M_PI / 180.0;
    dem_sys.SetGravitationalAcceleration(ChVector3f (-cos(theta)*params.grav_Z, params.grav_Y, sin(theta)*params.grav_Z));
    //dem_sys.SetParticleOutputMode(params.write_mode); XX

    dem_sys.SetTimeIntegrator(CHDEM_TIME_INTEGRATOR::EXTENDED_TAYLOR);
    dem_sys.SetFixedStepSize(params.step_size);

    dem_sys.SetFrictionMode(CHDEM_FRICTION_MODE::MULTI_STEP);
	dem_sys.SetRollingMode(CHDEM_ROLLING_MODE::SCHWARTZ);
	

		//OPTION 2: GENERATE A SINGLE SMALL DISK AND USE THE PEBBLE INFLOW METHOD
        //Generating an initial disk of pebbles to start the simulation with
        ChVector3f center(0.0, 0.0, inflow_height);
        ChVector3f initial_vel(0.f,0.f,-1.f);
		ChVector3f initial_ang_vel(0.f,0.f,0.f);
        std::vector<ChVector3f> body_points;
		std::vector<ChVector3f> velocity;
		std::vector<ChVector3f> ang_velocity;
        chrono::utils::ChPDSampler<float> sampler(2.2f * params.sphere_radius);
        auto points = sampler.SampleCylinderZ(center,inflow_radius ,2*params.sphere_radius);
        body_points.insert(body_points.end(), points.begin(), points.end());
        velocity.assign(body_points.size(),initial_vel);
		ang_velocity.assign(body_points.size(),initial_ang_vel);
        //

	dem_sys.SetParticles(body_points,velocity,ang_velocity); //For option 2
	

// Setting output directory
    std::string out_dir;
    if (params.write_mode != CHDEM_OUTPUT_MODE::NONE) {
        out_dir = GetChronoOutputPath() + "simple_dem/";
        filesystem::create_directory(filesystem::path(out_dir));
        out_dir = out_dir + params.output_dir;
        filesystem::create_directory(filesystem::path(out_dir));
    }
	std::string checkpoint_file = out_dir + "/checkpoint.dat";
	
dem_sys.SetDefragmentOnInitialize(false); //keep pebble order the same

// Initialize particles 
    dem_sys.Initialize();
    std::cout << dem_sys.GetNumMeshes() << " meshes" << std::endl;
    std::cout << "Added " << body_points.size() << std::endl;

// These settings are for the output only, not for the simulation
    int fps = 50; //EDIT changes frames per second
    int fps_print = 25; //EDIT changes csv files printed per second
    float frame_step = 1.f / fps;
    float curr_time = 0;
    int currframe = 0;
    unsigned int total_frames = (unsigned int)((float)params.time_end * fps);

    // write an initial frame
    char filename[100];
	char mesh_filename[100];
    sprintf(filename, "%s/step%06d.csv", out_dir.c_str(), currframe++);
	sprintf(mesh_filename, "%s/step%06d_mesh", out_dir.c_str(), currframe);

    dem_sys.WriteParticleFile(std::string(filename));
    dem_sys.WriteMeshes(std::string(mesh_filename));

    std::cout << "frame step is " << frame_step << std::endl;
    std::chrono::high_resolution_clock::time_point start = std::chrono::high_resolution_clock::now();
    int n_particles=dem_sys.GetNumParticles();
	//Loop to run the simulation
    while (n_particles<particles_max || curr_time < params.time_end) {
      	dem_sys.AdvanceSimulation(frame_step);
        
        // print out time all pebbles are added
        if (!pebbles_added && n_particles >= particles_max) {
            std::chrono::high_resolution_clock::time_point load_end = std::chrono::high_resolution_clock::now();
            std::chrono::duration<double> load_time_sec = std::chrono::duration_cast<std::chrono::duration<double>>(load_end - start);
            std::cout << "Time to load all pebbles: " << load_time_sec.count() << " seconds" << std::endl;
            pebbles_added = true;
        }


        printf("rendering frame %u\n", currframe);
        sprintf(filename, "%s/step%06d.csv", out_dir.c_str(), currframe++);
        sprintf(mesh_filename, "%s/step%06d_mesh", out_dir.c_str(), currframe);
       
       // outputing based on fps_print
        if (currframe % (fps / fps_print) == 0) {
            sprintf(filename, "%s/step%06d.csv", out_dir.c_str(), currframe);
            dem_sys.WriteParticleFile(std::string(filename));

            //custom csv outputting
            if (n_particles >= 51149) {
                started_tracking = true;

                char tracked_filename[100];
                sprintf(tracked_filename, "%s/step%06d_tracked.csv", out_dir.c_str(), currframe);
                std::ofstream tracked_file(tracked_filename);
                tracked_file << "time,particle_id,x,y,z\n";

                for (int i = 50001; i <= 51149; i++) {
                    ChVector3f pos = dem_sys.GetParticlePosition(i);
                    tracked_file << curr_time << "," << i << ","
                    << pos.x() << "," << pos.y() << "," << pos.z() << "\n";
                }

                tracked_file.close();
            }
        }
        
        if (n_particles >= particles_max){
            curr_time += frame_step;
        }
//
		//THIS CONTROLLS THE INFLOW OF PEBBLES FOR OPTION 2      
        std::cout << "Added " << n_particles << " out of " << particles_max << " pebbles" << std::endl;
        int n_conflicting_inflow=dem_sys.GetNumParticleAboveZ(inflow_height-4*params.sphere_radius);
        //std::cout << "Number of pebbles in the inlet = " << n_conflicting_inflow << std::endl;

        if (n_conflicting_inflow==0 && n_particles<particles_max){
			//Slowing the addition of particles for the last 10% if desired to get closer to the target max pebble count
       		if (n_particles>particles_max*0.9) {
			//	inflow_radius=0.26;
			}
			//Preserve the position and velocity of existing pebbles when we reinitialize. This is pretty inefficient since its in serial and slows down as n_part gets large.
         	for (int n = 0;n<n_particles;n++) { 
				position = dem_sys.GetParticlePosition(n);
                particle_velocity = dem_sys.GetParticleVelocity(n);
				particle_ang_velocity = dem_sys.GetParticleAngVelocity(n);
                body_points.at(n)=position;	
                velocity.at(n)=particle_velocity;
				ang_velocity.at(n)=particle_ang_velocity;
			}
            // This controls the randomness of the spacing of the generated planes
            float LO = 2.1;
            float HI = 3;
            float r = LO + static_cast <float> (rand()) /( static_cast <float> (RAND_MAX/(HI-LO)));
			//Sample to add a new layer of pebbles in the inflow
            ChVector3f center(0.0, 0.0, inflow_height);
        	chrono::utils::ChPDSampler<float> sampler(r * params.sphere_radius);
        	auto points = sampler.SampleCylinderZ(center,inflow_radius ,2*params.sphere_radius);
        	body_points.insert(body_points.end(), points.begin(), points.end());  
            for (int i = n_particles; i<body_points.size();i++){   
				velocity.emplace_back(initial_vel); 
				ang_velocity.emplace_back(initial_ang_vel); 
			}   
			//Reinitialize with new pebbles
            dem_sys.SetDefragmentOnInitialize(false);
            dem_sys.SetParticles(body_points,velocity,ang_velocity);
            dem_sys.Initialize();
			//Optionally, move the location of the inflow stream
            if (inflow_height<inflow_max_height){
            	inflow_height=inflow_height+0.06;
			}
        }

        
//			
    n_particles=dem_sys.GetNumParticles();
    }
    std::chrono::high_resolution_clock::time_point end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> time_sec = std::chrono::duration_cast<std::chrono::duration<double>>(end - start);
    std::cout << time_sec.count() << " seconds" << std::endl;
	dem_sys.WriteCheckpointFile(checkpoint_file);

    return 0;
}

