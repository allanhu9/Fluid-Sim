using System;
using UnityEngine;
using UnityEngine.Rendering;
using Seb.GPUSorting;
using Unity.Mathematics;
using System.Collections.Generic;
using Seb.Helpers;
using static Seb.Helpers.ComputeHelper;

namespace Seb.Fluid.Simulation
{
	public class FluidSim : MonoBehaviour
	{
		public event Action<FluidSim> SimulationInitCompleted;

		[Header("Time Step")] public float normalTimeScale = 1;
		public float slowTimeScale = 0.1f;
		public float maxTimestepFPS = 60; // if time-step dips lower than this fps, simulation will run slower (set to 0 to disable)
		[Tooltip("Substep count used per frame. Also the minimum substep count while adaptive substepping below is enabled.")]
		public int iterationsPerFrame = 3;

		[Header("Adaptive Time-stepping (CFL)")]
		[Tooltip("Raises the substep count above iterationsPerFrame when needed to satisfy the CFL condition, using last frame's max fluid speed (Monaghan 1992; Morris, Fox & Zhu 1997; as implemented e.g. in SPlisHSPlasH/DualSPHysics). Falls back to the fixed iterationsPerFrame if the platform does not support async GPU readback.")]
		public bool enableAdaptiveSubstepping = false;
		[Tooltip("Safety factor applied on top of the standard 0.4 Courant coefficient, i.e. effective dt = cflFactor * 0.4 * particleSpacing / maxSpeed. Lower is more conservative. 0.5 matches SPlisHSPlasH's default.")]
		[Range(0.05f, 1f)] public float cflFactor = 0.5f;
		[Tooltip("Upper bound on substeps per frame, in case of extreme velocity spikes, to cap worst-case cost.")]
		[Min(1)] public int maxIterationsPerFrame = 20;
		[Tooltip("Read-only: the substep count actually used last frame (equals iterationsPerFrame while adaptive substepping is disabled). Overwritten every frame; editing it here has no effect.")]
		public int currentIterationsPerFrame;
		[Tooltip("Read-only: last frame's max fluid speed, as measured by the GPU reduction driving adaptive substepping (0 while adaptive substepping is disabled or before the first readback completes).")]
		public float currentMaxFluidSpeed;

		[Header("Performance Diagnostics")]
		[Tooltip("Periodically logs CPU/GPU frame time (via FrameTimingManager) plus substep count and particle counts to the Console, to identify whether the sim is GPU- or CPU-bound.")]
		public bool logPerformanceStats = false;
		[Tooltip("How often (in seconds) to log the performance summary while logPerformanceStats is enabled.")]
		[Min(0.1f)] public float performanceLogInterval = 1f;

		[Header("Simulation Settings")] public float gravity = -10;
		public float smoothingRadius = 0.2f;
		[Min(0.0001f)] public float particleMass = 1;
		public float targetDensity = 630;
		public float nearPressureMultiplier = 2.15f;
		public float viscosityStrength = 0;
		public float cohesionStrength = 0; // alpha: Akinci et al, 2012 surface tension (cohesion + curvature) strength
		public float vorticityStrength = 0; // epsilon: vorticity confinement strength
		public float xsphStrength = 0; // c: XSPH viscosity blend factor (Schechter and Bridson, 2012). Typically 0.01 in Macklin & Muller, 2013

		[Header("Pressure Calculation (Tait Equation of State)")]
		[Min(1)] public float stiffness = 7; // Tait exponent (gamma)
		[Min(0)] public float speedOfSound = 20; // speed of sound in water, m/s

		[Header("Boundary Particles")]
		[Min(0.01f)] public float boundaryLayerThicknessFactor = 3; // boundary wall depth, in multiples of smoothingRadius
		[Min(0)] public float boundaryRepulsionStrength = 1;
		[Min(0)] public float boundaryRepulsionRadius; // 0 = use boundary particle spacing
		public float boundaryRepulsionExponent1 = 12;
		public float boundaryRepulsionExponent2 = 6;
		[Range(0.001f, 1)] public float boundaryRepulsionMinDistanceFraction = 0.1f;
		[Min(0.0001f)] public float boundaryRepulsionMaxForce = 1000;

		[Header("Stability Safeguards")]
		[Tooltip("Last-resort damped bounce off the domain box, used only if a particle tunnels through the soft boundary-particle repulsion above. Kept low since this should not be felt in normal operation.")]
		[Range(0, 1)] public float hardBoundaryCollisionDamping = 0.1f;

		[Header("Foam Settings")] public bool foamActive;
		public int maxFoamParticleCount = 1000;
		public float trappedAirSpawnRate = 70;
		public float spawnRateFadeInTime = 0.5f;
		public float spawnRateFadeStartTime = 0;
		public Vector2 trappedAirVelocityMinMax = new(5, 25);
		public Vector2 foamKineticEnergyMinMax = new(15, 80);
		public float bubbleBuoyancy = 1.5f;
		public int sprayClassifyMaxNeighbours = 5;
		public int bubbleClassifyMinNeighbours = 15;
		public float bubbleScale = 0.5f;
		public float bubbleChangeScaleSpeed = 7;

		[Header("Volumetric Render Settings")] public bool renderToTex3D;
		public int densityTextureRes;

		[Header("References")] public ComputeShader compute;
		public Spawner3D spawner;

		[HideInInspector] public RenderTexture DensityMap;
		public Vector3 Scale => transform.localScale;

		// Buffers
		public ComputeBuffer foamBuffer { get; private set; }
		public ComputeBuffer foamSortTargetBuffer { get; private set; }
		public ComputeBuffer foamCountBuffer { get; private set; }
		public ComputeBuffer positionBuffer { get; private set; }
		public ComputeBuffer velocityBuffer { get; private set; }
		public ComputeBuffer densityBuffer { get; private set; }
		public ComputeBuffer surfaceNormalBuffer { get; private set; }
		public ComputeBuffer vorticityBuffer { get; private set; }
		public ComputeBuffer maxVelocityBuffer { get; private set; }
		public ComputeBuffer fluidIndicesBuffer { get; private set; }
		public ComputeBuffer fluidIndexCountBuffer { get; private set; }
		public ComputeBuffer particleTypeBuffer { get; private set; }
		public ComputeBuffer predictedPositionsBuffer;
		public ComputeBuffer debugBuffer { get; private set; }

		public int numFluidParticles { get; private set; }
		public int numBoundaryParticles { get; private set; }

		ComputeBuffer sortTarget_positionBuffer;
		ComputeBuffer sortTarget_velocityBuffer;
		ComputeBuffer sortTarget_predictedPositionsBuffer;
		ComputeBuffer sortTarget_particleTypeBuffer;

		// Kernel IDs
		const int externalForcesKernel = 0;
		const int spatialHashKernel = 1;
		const int reorderKernel = 2;
		const int reorderCopybackKernel = 3;
		const int compactFluidIndicesKernel = 4;
		const int densityKernel = 5;
		const int pressureKernel = 6;
		const int spawnFoamParticlesKernel = 7;
		const int viscosityKernel = 8;
		const int updatePositionsKernel = 9;
		const int renderKernel = 10;
		const int foamUpdateKernel = 11;
		const int foamReorderCopyBackKernel = 12;
		const int initializeParticleTypesKernel = 13;
		const int surfaceNormalsKernel = 14;
		const int surfaceTensionKernel = 15;
		const int vorticityKernel = 16;
		const int vorticityConfinementKernel = 17;
		const int xsphViscosityKernel = 18;
		const int maxVelocityKernel = 19;

		// Derives the velocity safety-valve clamp from speedOfSound, so it only engages during genuine
		// blow-ups (e.g. boundary tunnelling) rather than clipping legitimately fast fluid motion.
		const float maxSpeedSpeedOfSoundMultiplier = 2f;

		// Fixed Courant coefficient from the standard SPH CFL condition (Monaghan 1992; reproduced e.g. in
		// SPlisHSPlasH's updateTimeStepSizeCFL and DualSPHysics' DtVariable); cflFactor is an additional
		// user-tunable safety margin on top of this.
		const float courantCoefficient = 0.4f;

		SpatialHash spatialHash;

		// State
		bool isPaused;
		bool pauseNextFrame;
		float smoothRadiusOld;
		float simTimer;
		bool inSlowMode;
		float activeBoundarySpacing;
		Spawner3D.SpawnData spawnData;
		Dictionary<ComputeBuffer, string> bufferNameLookup;

		// Adaptive substepping (CFL) state
		float lastFrameMaxSpeed;
		bool maxVelocityReadbackPending;
		readonly uint[] zeroedSingleUint = { 0 }; // Reused to reset any single-uint buffer (MaxSpeedSqr, FluidIndexCount) to 0

		// Performance diagnostics state
		float performanceLogTimer;
		readonly FrameTiming[] frameTimings = new FrameTiming[1];

		void Start()
		{
			Debug.Log("Controls: Space = Play/Pause, Q = SlowMode, R = Reset");
			isPaused = false;

			Initialize();
		}

		void Initialize()
		{
			// Instantiate a unique copy of the compute shader so that buffer/uniform bindings
			// don't collide with other FluidSim instances sharing the same shader asset.
			compute = Instantiate(compute);

			Vector3 boundsCentre = transform.position;
			Vector3 boundsSize = transform.localScale;
			activeBoundarySpacing = (float)Math.Cbrt((double)particleMass / targetDensity);

			spawnData = spawner.GetSpawnDataWithBoundary(smoothingRadius, particleMass, targetDensity, boundaryLayerThicknessFactor, boundsCentre, boundsSize);
			int numParticles = spawnData.points.Length;
			numBoundaryParticles = spawner.boundaryParticleCount;
			numFluidParticles = numParticles - numBoundaryParticles;

			spatialHash = new SpatialHash(numParticles);
			
			// Create buffers
			positionBuffer = CreateStructuredBuffer<float3>(numParticles);
			predictedPositionsBuffer = CreateStructuredBuffer<float3>(numParticles);
			velocityBuffer = CreateStructuredBuffer<float3>(numParticles);
			densityBuffer = CreateStructuredBuffer<float2>(numParticles);
			surfaceNormalBuffer = CreateStructuredBuffer<float3>(numParticles);
			vorticityBuffer = CreateStructuredBuffer<float3>(numParticles);
			maxVelocityBuffer = CreateStructuredBuffer<uint>(1);
			// Sized defensively (Max 1) in case a scene is ever spawned with zero fluid particles, since
			// ComputeBuffer requires a non-zero element count.
			fluidIndicesBuffer = CreateStructuredBuffer<uint>(Math.Max(numFluidParticles, 1));
			fluidIndexCountBuffer = CreateStructuredBuffer<uint>(1);
			particleTypeBuffer = CreateStructuredBuffer<uint>(numParticles);
			foamBuffer = CreateStructuredBuffer<FoamParticle>(maxFoamParticleCount);
			foamSortTargetBuffer = CreateStructuredBuffer<FoamParticle>(maxFoamParticleCount);
			foamCountBuffer = CreateStructuredBuffer<uint>(4096);
			debugBuffer = CreateStructuredBuffer<float3>(numParticles);

			sortTarget_positionBuffer = CreateStructuredBuffer<float3>(numParticles);
			sortTarget_predictedPositionsBuffer = CreateStructuredBuffer<float3>(numParticles);
			sortTarget_velocityBuffer = CreateStructuredBuffer<float3>(numParticles);
			sortTarget_particleTypeBuffer = CreateStructuredBuffer<uint>(numParticles);

			bufferNameLookup = new Dictionary<ComputeBuffer, string>
			{
				{ positionBuffer, "Positions" },
				{ predictedPositionsBuffer, "PredictedPositions" },
				{ velocityBuffer, "Velocities" },
				{ densityBuffer, "Densities" },
				{ surfaceNormalBuffer, "SurfaceNormals" },
				{ vorticityBuffer, "Vorticity" },
				{ maxVelocityBuffer, "MaxSpeedSqr" },
				{ fluidIndicesBuffer, "FluidIndices" },
				{ fluidIndexCountBuffer, "FluidIndexCount" },
				{ particleTypeBuffer, "ParticleTypes" },
				{ spatialHash.SpatialKeys, "SpatialKeys" },
				{ spatialHash.SpatialOffsets, "SpatialOffsets" },
				{ spatialHash.SpatialIndices, "SortedIndices" },
				{ sortTarget_positionBuffer, "SortTarget_Positions" },
				{ sortTarget_predictedPositionsBuffer, "SortTarget_PredictedPositions" },
				{ sortTarget_velocityBuffer, "SortTarget_Velocities" },
				{ sortTarget_particleTypeBuffer, "SortTarget_ParticleTypes" },
				{ foamCountBuffer, "WhiteParticleCounters" },
				{ foamBuffer, "WhiteParticles" },
				{ foamSortTargetBuffer, "WhiteParticlesCompacted" },
				{ debugBuffer, "Debug" }
			};

			// External forces kernel
			SetBuffers(compute, externalForcesKernel, bufferNameLookup, new ComputeBuffer[]
			{
				positionBuffer,
				predictedPositionsBuffer,
				velocityBuffer,
				particleTypeBuffer
			});

			// Spatial hash kernel
			SetBuffers(compute, spatialHashKernel, bufferNameLookup, new ComputeBuffer[]
			{
				spatialHash.SpatialKeys,
				spatialHash.SpatialOffsets,
				predictedPositionsBuffer,
				spatialHash.SpatialIndices
			});

			// Reorder kernel
			SetBuffers(compute, reorderKernel, bufferNameLookup, new ComputeBuffer[]
			{
				positionBuffer,
				sortTarget_positionBuffer,
				predictedPositionsBuffer,
				sortTarget_predictedPositionsBuffer,
				velocityBuffer,
				sortTarget_velocityBuffer,
				particleTypeBuffer,
				sortTarget_particleTypeBuffer,
				spatialHash.SpatialIndices
			});

			// Reorder copyback kernel
			SetBuffers(compute, reorderCopybackKernel, bufferNameLookup, new ComputeBuffer[]
			{
				positionBuffer,
				sortTarget_positionBuffer,
				predictedPositionsBuffer,
				sortTarget_predictedPositionsBuffer,
				velocityBuffer,
				sortTarget_velocityBuffer,
				particleTypeBuffer,
				sortTarget_particleTypeBuffer,
				spatialHash.SpatialIndices
			});

			// Compact fluid indices kernel (builds FluidIndices for this substep, after the sort above)
			SetBuffers(compute, compactFluidIndicesKernel, bufferNameLookup, new ComputeBuffer[]
			{
				particleTypeBuffer,
				densityBuffer,
				fluidIndicesBuffer,
				fluidIndexCountBuffer
			});

			// Density kernel
			SetBuffers(compute, densityKernel, bufferNameLookup, new ComputeBuffer[]
			{
				predictedPositionsBuffer,
				densityBuffer,
				particleTypeBuffer,
				fluidIndicesBuffer,
				spatialHash.SpatialKeys,
				spatialHash.SpatialOffsets
			});

			// Pressure kernel
			SetBuffers(compute, pressureKernel, bufferNameLookup, new ComputeBuffer[]
			{
				predictedPositionsBuffer,
				densityBuffer,
				velocityBuffer,
				particleTypeBuffer,
				fluidIndicesBuffer,
				spatialHash.SpatialKeys,
				spatialHash.SpatialOffsets,
				debugBuffer
			});

			// Spawn foam particles kernel (split out of the pressure kernel above, purely to keep that
			// kernel's UAV count within the 8 supported on D3D11.0 - see SpawnFoamParticles in FluidSim.compute)
			SetBuffers(compute, spawnFoamParticlesKernel, bufferNameLookup, new ComputeBuffer[]
			{
				predictedPositionsBuffer,
				velocityBuffer,
				fluidIndicesBuffer,
				debugBuffer,
				foamBuffer,
				foamCountBuffer
			});

			// Viscosity kernel
			SetBuffers(compute, viscosityKernel, bufferNameLookup, new ComputeBuffer[]
			{
				predictedPositionsBuffer,
				densityBuffer,
				velocityBuffer,
				particleTypeBuffer,
				fluidIndicesBuffer,
				spatialHash.SpatialKeys,
				spatialHash.SpatialOffsets
			});

			// Surface normals kernel (surface tension, part 1: color field gradient)
			SetBuffers(compute, surfaceNormalsKernel, bufferNameLookup, new ComputeBuffer[]
			{
				predictedPositionsBuffer,
				densityBuffer,
				surfaceNormalBuffer,
				particleTypeBuffer,
				fluidIndicesBuffer,
				spatialHash.SpatialKeys,
				spatialHash.SpatialOffsets
			});

			// Surface tension kernel (surface tension, part 2: cohesion + curvature forces)
			SetBuffers(compute, surfaceTensionKernel, bufferNameLookup, new ComputeBuffer[]
			{
				predictedPositionsBuffer,
				densityBuffer,
				surfaceNormalBuffer,
				velocityBuffer,
				particleTypeBuffer,
				fluidIndicesBuffer,
				spatialHash.SpatialKeys,
				spatialHash.SpatialOffsets
			});

			// Vorticity kernel (vorticity confinement, part 1: Monaghan 1992 vorticity estimate)
			SetBuffers(compute, vorticityKernel, bufferNameLookup, new ComputeBuffer[]
			{
				predictedPositionsBuffer,
				velocityBuffer,
				vorticityBuffer,
				particleTypeBuffer,
				fluidIndicesBuffer,
				spatialHash.SpatialKeys,
				spatialHash.SpatialOffsets
			});

			// Vorticity confinement kernel (vorticity confinement, part 2: corrective force)
			SetBuffers(compute, vorticityConfinementKernel, bufferNameLookup, new ComputeBuffer[]
			{
				predictedPositionsBuffer,
				densityBuffer,
				velocityBuffer,
				vorticityBuffer,
				particleTypeBuffer,
				fluidIndicesBuffer,
				spatialHash.SpatialKeys,
				spatialHash.SpatialOffsets
			});

			// XSPH viscosity kernel
			SetBuffers(compute, xsphViscosityKernel, bufferNameLookup, new ComputeBuffer[]
			{
				predictedPositionsBuffer,
				velocityBuffer,
				particleTypeBuffer,
				fluidIndicesBuffer,
				spatialHash.SpatialKeys,
				spatialHash.SpatialOffsets
			});

			// Max velocity kernel (CFL reduction, used for adaptive substepping)
			SetBuffers(compute, maxVelocityKernel, bufferNameLookup, new ComputeBuffer[]
			{
				velocityBuffer,
				particleTypeBuffer,
				fluidIndicesBuffer,
				maxVelocityBuffer
			});

			// Update positions kernel
			SetBuffers(compute, updatePositionsKernel, bufferNameLookup, new ComputeBuffer[]
			{
				positionBuffer,
				velocityBuffer,
				particleTypeBuffer,
				fluidIndicesBuffer
			});

			// Render to 3d tex kernel
			SetBuffers(compute, renderKernel, bufferNameLookup, new ComputeBuffer[]
			{
				predictedPositionsBuffer,
				densityBuffer,
				particleTypeBuffer,
				spatialHash.SpatialKeys,
				spatialHash.SpatialOffsets,
			});

			// Foam update kernel
			SetBuffers(compute, foamUpdateKernel, bufferNameLookup, new ComputeBuffer[]
			{
				foamBuffer,
				foamCountBuffer,
				predictedPositionsBuffer,
				densityBuffer,
				velocityBuffer,
				particleTypeBuffer,
				spatialHash.SpatialKeys,
				spatialHash.SpatialOffsets,
				foamSortTargetBuffer,
				//debugBuffer
			});


			// Foam reorder copyback kernel
			SetBuffers(compute, foamReorderCopyBackKernel, bufferNameLookup, new ComputeBuffer[]
			{
				foamBuffer,
				foamSortTargetBuffer,
				foamCountBuffer,
			});

			// Initialize particle types kernel (marks every sample as fluid; boundary flags are then
			// uploaded directly from the spawn data in SetInitialBufferData)
			SetBuffers(compute, initializeParticleTypesKernel, bufferNameLookup, new ComputeBuffer[]
			{
				particleTypeBuffer
			});

			compute.SetInt("numParticles", positionBuffer.count);
			compute.SetInt("numFluidParticles", numFluidParticles);
			compute.SetInt("MaxWhiteParticleCount", maxFoamParticleCount);

			// Set buffer data
			SetInitialBufferData(spawnData);

			UpdateSmoothingConstants();

			// Run single frame of sim with deltaTime = 0 to initialize density texture
			// (so that display can work even if paused at start)
			if (renderToTex3D)
			{
				RunSimulationFrame(0);
			}

			SimulationInitCompleted?.Invoke(this);
		}

		void Update()
		{
			// Run simulation
			if (!isPaused)
			{
				float maxDeltaTime = maxTimestepFPS > 0 ? 1 / maxTimestepFPS : float.PositiveInfinity; // If framerate dips too low, run the simulation slower than real-time
				float dt = Mathf.Min(Time.deltaTime * ActiveTimeScale, maxDeltaTime);
				RunSimulationFrame(dt);
			}

			if (pauseNextFrame)
			{
				isPaused = true;
				pauseNextFrame = false;
			}

			HandleInput();

			if (logPerformanceStats) UpdatePerformanceDiagnostics();
		}

		// Logs CPU/GPU frame time via FrameTimingManager (not just CPU-side dispatch call overhead, which would
		// be misleading here since ComputeShader.Dispatch is asynchronous - the CPU returns immediately while
		// the GPU does the actual work later), to establish whether the sim is GPU- or CPU-bound before chasing
		// further optimizations blind. Logged periodically rather than every frame to avoid flooding the console.
		void UpdatePerformanceDiagnostics()
		{
			FrameTimingManager.CaptureFrameTimings();

			performanceLogTimer += Time.unscaledDeltaTime;
			if (performanceLogTimer < performanceLogInterval) return;
			performanceLogTimer = 0;

			uint numTimings = FrameTimingManager.GetLatestTimings((uint)frameTimings.Length, frameTimings);
			if (numTimings > 0)
			{
				FrameTiming t = frameTimings[0];
				Debug.Log($"[FluidSim Perf] CPU: {t.cpuFrameTime:F2}ms | GPU: {t.gpuFrameTime:F2}ms | Substeps: {currentIterationsPerFrame} | MaxFluidSpeed: {currentMaxFluidSpeed:F2} | FluidParticles: {numFluidParticles} | BoundaryParticles: {numBoundaryParticles} | FoamActive: {foamActive}");
			}
			else
			{
				Debug.Log("[FluidSim Perf] FrameTimingManager returned no data this interval (platform/driver may not support GPU timing, or no frames have completed yet).");
			}
		}

		void RunSimulationFrame(float frameDeltaTime)
		{
			bool adaptive = enableAdaptiveSubstepping && SystemInfo.supportsAsyncGPUReadback;
			int effectiveIterationsPerFrame = adaptive ? CalculateAdaptiveIterationsPerFrame(frameDeltaTime) : iterationsPerFrame;
			currentIterationsPerFrame = effectiveIterationsPerFrame;
			currentMaxFluidSpeed = adaptive ? lastFrameMaxSpeed : 0f;
			float subStepDeltaTime = frameDeltaTime / effectiveIterationsPerFrame;
			UpdateSettings(subStepDeltaTime, frameDeltaTime);

			// Reset this frame's CFL max-speed accumulator (only meaningful while adaptive substepping is active)
			if (adaptive) maxVelocityBuffer.SetData(zeroedSingleUint);

			// Simulation sub-steps
			for (int i = 0; i < effectiveIterationsPerFrame; i++)
			{
				simTimer += subStepDeltaTime;
				RunSimulationStep();

				// Accumulate this substep's max fluid speed, to inform next frame's substep count
				if (adaptive) Dispatch(compute, numFluidParticles, kernelIndex: maxVelocityKernel);
			}

			if (adaptive) RequestMaxVelocityReadback();

			// Foam and spray particles
			if (foamActive)
			{
				Dispatch(compute, maxFoamParticleCount, kernelIndex: foamUpdateKernel);
				Dispatch(compute, maxFoamParticleCount, kernelIndex: foamReorderCopyBackKernel);
			}

			// 3D density map
			if (renderToTex3D)
			{
				UpdateDensityMap();
			}
		}

		// CFL condition (Monaghan 1992; Morris, Fox & Zhu 1997): dt <= cflFactor * 0.4 * particleSpacing / maxSpeed,
		// as implemented e.g. in SPlisHSPlasH's updateTimeStepSizeCFL and DualSPHysics' DtVariable. Uses last
		// frame's (async-readback) max fluid speed, since this frame's isn't known until after it runs - the same
		// one-step-delayed dependency present in those reference CPU implementations.
		int CalculateAdaptiveIterationsPerFrame(float frameDeltaTime)
		{
			if (float.IsNaN(lastFrameMaxSpeed) || float.IsInfinity(lastFrameMaxSpeed))
			{
				// Something already went wrong upstream (e.g. a transient blow-up); assume the worst case
				// rather than risk computing a dangerously small substep count from a bad value.
				return maxIterationsPerFrame;
			}

			float safeMaxSpeed = Mathf.Max(lastFrameMaxSpeed, 1e-5f);
			float dtCFL = cflFactor * courantCoefficient * activeBoundarySpacing / safeMaxSpeed;
			float requiredIterations = frameDeltaTime / Mathf.Max(dtCFL, 1e-6f);

			if (float.IsNaN(requiredIterations) || float.IsInfinity(requiredIterations) || requiredIterations > maxIterationsPerFrame)
				return maxIterationsPerFrame;

			return Mathf.Clamp(Mathf.CeilToInt(requiredIterations), iterationsPerFrame, maxIterationsPerFrame);
		}

		void RequestMaxVelocityReadback()
		{
			// Skip if a previous request hasn't completed yet, rather than letting them pile up
			if (maxVelocityReadbackPending) return;

			maxVelocityReadbackPending = true;
			AsyncGPUReadback.Request(maxVelocityBuffer, OnMaxVelocityReadback);
		}

		void OnMaxVelocityReadback(AsyncGPUReadbackRequest request)
		{
			maxVelocityReadbackPending = false;

			// The buffer may already be released (e.g. this object was destroyed) by the time this callback fires
			if (request.hasError || maxVelocityBuffer == null || !maxVelocityBuffer.IsValid()) return;

			// MaxSpeedSqr[0] holds the bit pattern of a non-negative float (squared speed); IEEE-754 bit order
			// matches numeric order for non-negative floats, so reinterpreting the raw bytes directly as float
			// recovers the original value exactly, without a separate bit-conversion step.
			float maxSpeedSqr = request.GetData<float>()[0];
			lastFrameMaxSpeed = Mathf.Sqrt(Mathf.Max(0f, maxSpeedSqr));
		}

		void UpdateDensityMap()
		{
			float maxAxis = Mathf.Max(transform.localScale.x, transform.localScale.y, transform.localScale.z);
			int w = Mathf.RoundToInt(transform.localScale.x / maxAxis * densityTextureRes);
			int h = Mathf.RoundToInt(transform.localScale.y / maxAxis * densityTextureRes);
			int d = Mathf.RoundToInt(transform.localScale.z / maxAxis * densityTextureRes);
			CreateRenderTexture3D(ref DensityMap, w, h, d, UnityEngine.Experimental.Rendering.GraphicsFormat.R16_SFloat, TextureWrapMode.Clamp);
			//Debug.Log(w + " " + h + "  " + d);
			compute.SetTexture(renderKernel, "DensityMap", DensityMap);
			compute.SetInts("densityMapSize", DensityMap.width, DensityMap.height, DensityMap.volumeDepth);
			Dispatch(compute, DensityMap.width, DensityMap.height, DensityMap.volumeDepth, renderKernel);
		}

		void RunSimulationStep()
		{
			Dispatch(compute, positionBuffer.count, kernelIndex: externalForcesKernel);

			Dispatch(compute, positionBuffer.count, kernelIndex: spatialHashKernel);
			spatialHash.Run();
			
			Dispatch(compute, positionBuffer.count, kernelIndex: reorderKernel);
			Dispatch(compute, positionBuffer.count, kernelIndex: reorderCopybackKernel);

			// Rebuild this substep's compacted fluid-particle index list (array indices were just reshuffled
			// by the sort above), so the fluid-only kernels below can dispatch over numFluidParticles instead
			// of over every particle and immediately returning for the ~64% of them that are boundary samples
			// (measured ratio in a typical scene) - see CompactFluidIndices in FluidSim.compute. Since fluid
			// and boundary particles are interleaved by the spatial sort rather than grouped by type, a
			// boundary thread sharing a GPU warp with a fluid thread doesn't actually save any warp cycles,
			// so dispatching over the full count was wasting far more than the raw particle-count ratio implies.
			fluidIndexCountBuffer.SetData(zeroedSingleUint);
			Dispatch(compute, positionBuffer.count, kernelIndex: compactFluidIndicesKernel);

			Dispatch(compute, numFluidParticles, kernelIndex: densityKernel);
			Dispatch(compute, numFluidParticles, kernelIndex: pressureKernel);
			Dispatch(compute, numFluidParticles, kernelIndex: spawnFoamParticlesKernel);
			if (viscosityStrength != 0) Dispatch(compute, numFluidParticles, kernelIndex: viscosityKernel);
			if (cohesionStrength != 0)
			{
				// Normals must be computed for every particle (in their own pass) before the surface
				// tension pass, since each particle's curvature force reads its neighbours' normals.
				Dispatch(compute, numFluidParticles, kernelIndex: surfaceNormalsKernel);
				Dispatch(compute, numFluidParticles, kernelIndex: surfaceTensionKernel);
			}
			if (vorticityStrength != 0)
			{
				// Vorticity must be computed for every particle (in its own pass) before the confinement
				// pass, since each particle's corrective force reads its neighbours' vorticity.
				Dispatch(compute, numFluidParticles, kernelIndex: vorticityKernel);
				Dispatch(compute, numFluidParticles, kernelIndex: vorticityConfinementKernel);
			}
			if (xsphStrength != 0) Dispatch(compute, numFluidParticles, kernelIndex: xsphViscosityKernel);
			Dispatch(compute, numFluidParticles, kernelIndex: updatePositionsKernel);
		}

		void UpdateSmoothingConstants()
		{
			float r = smoothingRadius;
			float spikyPow2 = 15 / (2 * Mathf.PI * Mathf.Pow(r, 5));
			float spikyPow3 = 15 / (Mathf.PI * Mathf.Pow(r, 6));
			float spikyPow2Grad = 15 / (Mathf.PI * Mathf.Pow(r, 5));
			float spikyPow3Grad = 45 / (Mathf.PI * Mathf.Pow(r, 6));
			// Precomputed once here (instead of via pow() inside the per-neighbour-pair GPU kernels below,
			// which only ever receive this same, dispatch-wide-constant smoothingRadius as their "radius" arg)
			float poly6 = 315 / (64 * Mathf.PI * Mathf.Pow(r, 9));
			float laplacianViscosity = 45 / (Mathf.PI * Mathf.Pow(r, 6));
			float cohesion = 32 / (Mathf.PI * Mathf.Pow(r, 9));
			float cohesionOffset = Mathf.Pow(r, 6) / 64;

			compute.SetFloat("K_SpikyPow2", spikyPow2);
			compute.SetFloat("K_SpikyPow3", spikyPow3);
			compute.SetFloat("K_SpikyPow2Grad", spikyPow2Grad);
			compute.SetFloat("K_SpikyPow3Grad", spikyPow3Grad);
			compute.SetFloat("K_Poly6", poly6);
			compute.SetFloat("K_LaplacianViscosity", laplacianViscosity);
			compute.SetFloat("K_Cohesion", cohesion);
			compute.SetFloat("K_CohesionOffset", cohesionOffset);
		}

		void UpdateSettings(float stepDeltaTime, float frameDeltaTime)
		{
			if (smoothingRadius != smoothRadiusOld)
			{
				smoothRadiusOld = smoothingRadius;
				UpdateSmoothingConstants();
			}

			if (!(particleMass > 0) || float.IsInfinity(particleMass))
			{
				throw new ArgumentOutOfRangeException(nameof(particleMass), "Particle mass must be finite and greater than zero.");
			}

			Vector3 simBoundsSize = transform.localScale;
			Vector3 simBoundsCentre = transform.position;

			compute.SetFloat("deltaTime", stepDeltaTime);
			compute.SetFloat("whiteParticleDeltaTime", frameDeltaTime);
			compute.SetFloat("simTime", simTimer);
			compute.SetFloat("gravity", gravity);
			compute.SetFloat("smoothingRadius", smoothingRadius);
			compute.SetFloat("particleMass", particleMass);
			compute.SetFloat("targetDensity", targetDensity);
			compute.SetFloat("taitStiffness", stiffness);
			compute.SetFloat("taitB", targetDensity * speedOfSound * speedOfSound / stiffness);
			compute.SetFloat("nearPressureMultiplier", nearPressureMultiplier);
			compute.SetFloat("viscosityStrength", viscosityStrength);
			compute.SetFloat("cohesionStrength", cohesionStrength);
			compute.SetFloat("vorticityStrength", vorticityStrength);
			compute.SetFloat("xsphStrength", xsphStrength);
			compute.SetFloat("maxSpeed", speedOfSound * maxSpeedSpeedOfSoundMultiplier);
			compute.SetFloat("hardBoundaryCollisionDamping", hardBoundaryCollisionDamping);
			compute.SetVector("boundsSize", simBoundsSize);
			compute.SetVector("centre", simBoundsCentre);

			compute.SetMatrix("localToWorld", transform.localToWorldMatrix);
			compute.SetMatrix("worldToLocal", transform.worldToLocalMatrix);

			UpdateBoundaryRepulsionSettings(simBoundsCentre);

			// Foam settings
			float fadeInT = (spawnRateFadeInTime <= 0) ? 1 : Mathf.Clamp01((simTimer - spawnRateFadeStartTime) / spawnRateFadeInTime);
			compute.SetVector("trappedAirParams", new Vector3(trappedAirSpawnRate * fadeInT * fadeInT, trappedAirVelocityMinMax.x, trappedAirVelocityMinMax.y));
			compute.SetVector("kineticEnergyParams", foamKineticEnergyMinMax);
			compute.SetFloat("bubbleBuoyancy", bubbleBuoyancy);
			compute.SetInt("sprayClassifyMaxNeighbours", sprayClassifyMaxNeighbours);
			compute.SetInt("bubbleClassifyMinNeighbours", bubbleClassifyMinNeighbours);
			compute.SetFloat("bubbleScaleChangeSpeed", bubbleChangeScaleSpeed);
			compute.SetFloat("bubbleScale", bubbleScale);
		}

		void UpdateBoundaryRepulsionSettings(Vector3 boundaryRepulsionCentre)
		{
			if (!IsFinite(boundaryRepulsionStrength) || boundaryRepulsionStrength < 0 ||
				!IsFinite(boundaryRepulsionRadius) || boundaryRepulsionRadius < 0 ||
				!IsFinite(boundaryRepulsionExponent1) || !IsFinite(boundaryRepulsionExponent2) ||
				boundaryRepulsionExponent2 <= 0 || boundaryRepulsionExponent1 <= boundaryRepulsionExponent2 ||
				!IsFinite(boundaryRepulsionMinDistanceFraction) || boundaryRepulsionMinDistanceFraction <= 0 || boundaryRepulsionMinDistanceFraction > 1 ||
				!IsFinite(boundaryRepulsionMaxForce) || boundaryRepulsionMaxForce <= 0)
			{
				throw new ArgumentException("Boundary repulsion requires finite strength >= 0, radius >= 0 (0 uses boundary particle spacing), p1 > p2 > 0, minimum-distance fraction in (0, 1], and maximum force > 0.");
			}

			float repulsionRadius = boundaryRepulsionRadius > 0 ? boundaryRepulsionRadius : activeBoundarySpacing;
			if (boundaryRepulsionStrength > 0 && repulsionRadius > smoothingRadius)
			{
				throw new ArgumentOutOfRangeException(nameof(boundaryRepulsionRadius),
					"Effective boundary repulsion radius (including automatic boundary spacing) must not exceed the smoothing radius while repulsion is enabled.");
			}

			compute.SetFloat("boundaryRepulsionStrength", boundaryRepulsionStrength);
			compute.SetFloat("boundaryRepulsionRadius", repulsionRadius);
			compute.SetFloat("boundaryRepulsionExponent1", boundaryRepulsionExponent1);
			compute.SetFloat("boundaryRepulsionExponent2", boundaryRepulsionExponent2);
			compute.SetFloat("boundaryRepulsionMinDistanceFraction", boundaryRepulsionMinDistanceFraction);
			compute.SetFloat("boundaryRepulsionMaxForce", boundaryRepulsionMaxForce);
			compute.SetVector("boundaryRepulsionCentre", boundaryRepulsionCentre);
		}

		static bool IsFinite(float value) => !float.IsNaN(value) && !float.IsInfinity(value);

		void SetInitialBufferData(Spawner3D.SpawnData spawnData)
		{
			positionBuffer.SetData(spawnData.points);
			predictedPositionsBuffer.SetData(spawnData.points);
			velocityBuffer.SetData(spawnData.velocities);
			if (spawnData.particleTypes != null)
			{
				particleTypeBuffer.SetData(spawnData.particleTypes);
			}
			else
			{
				Dispatch(compute, positionBuffer.count, kernelIndex: initializeParticleTypesKernel);
			}

			foamBuffer.SetData(new FoamParticle[foamBuffer.count]);

			debugBuffer.SetData(new float3[debugBuffer.count]);
			foamCountBuffer.SetData(new uint[foamCountBuffer.count]);
			simTimer = 0;
		}

		void HandleInput()
		{
			if (Input.GetKeyDown(KeyCode.Space))
			{
				isPaused = !isPaused;
			}

			if (Input.GetKeyDown(KeyCode.RightArrow))
			{
				isPaused = false;
				pauseNextFrame = true;
			}

			if (Input.GetKeyDown(KeyCode.R))
			{
				pauseNextFrame = true;
				SetInitialBufferData(spawnData);
				// Run single frame of sim with deltaTime = 0 to initialize density texture
				// (so that display can work even if paused at start)
				if (renderToTex3D)
				{
					RunSimulationFrame(0);
				}
			}

			if (Input.GetKeyDown(KeyCode.Q))
			{
				inSlowMode = !inSlowMode;
			}
		}

		private float ActiveTimeScale => inSlowMode ? slowTimeScale : normalTimeScale;

		void OnDestroy()
		{
			foreach (var kvp in bufferNameLookup)
			{
				Release(kvp.Key);
			}

			spatialHash.Release();
		}


		public struct FoamParticle
		{
			public float3 position;
			public float3 velocity;
			public float lifetime;
			public float scale;
		}

		void OnDrawGizmos()
		{
			// Draw Bounds
			var m = Gizmos.matrix;
			Gizmos.matrix = transform.localToWorldMatrix;
			Gizmos.color = new Color(0, 1, 0, 0.5f);
			Gizmos.DrawWireCube(Vector3.zero, Vector3.one);
			Gizmos.matrix = m;
		}
	}
}