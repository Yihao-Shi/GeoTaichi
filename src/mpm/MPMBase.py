from src.utils.RuntimeHook import normalize_callbacks
from src.utils.TimeTicker import Timer
import time

import taichi as ti

from src.mpm.engines.Engine import Engine
from src.mpm.GenerateManager import GenerateManager
from src.mpm.Recorder import WriteFile
from src.mpm.SceneManager import SceneManager
from src.mpm.Simulation import Simulation
from src.utils.RuntimeHook import runtime_checkpoint
from src.utils.SolverConsole import print_save_file_info, print_simulation_start
from src.utils.constants import THRESHOLD


class Solver:
    sims: Simulation
    generator: GenerateManager
    engine: Engine
    recorder: WriteFile

    def __init__(self, sims, generator, engine, recorder):
        self.sims = sims
        self.generator = generator
        self.engine = engine
        self.recorder = recorder

        self.last_save_time = 0.0
        self.last_print_time = 0.0
        self.postprocess = []
        self.output_callbacks = []
        self.verbose = True

    def set_callback_function(self, functions):
        self.postprocess.extend(normalize_callbacks(functions, ti.kernel))

    def save_file(self, scene):
        print_save_file_info(
            "MPM",
            self.sims.current_step,
            self.sims.current_print,
            self.sims.current_time,
            self.sims.path,
        )
        with self.sims.timer.section("Output"):
            self.recorder.output(self.sims, scene)
        self.sims.timer.profile0()
        self.sims.current_print += 1
        self.last_save_time = 1.0 * self.sims.current_time
        print("\n")

    def compile(self, scene, neighbor):
        print("Compiling first ... ...")
        start_time = time.time()
        step_dt = self.sims.delta
        self.core(scene, neighbor)
        # JIT warm-up executes a complete physical step, so it must be counted.
        Timer.advance_time(self.sims, step_dt)
        self.sims.current_step += 1
        end_time = time.time()
        print(f"Compiling time = {end_time - start_time} \n")
        self.sims.timer.profile1()

    def solve(self, scene: SceneManager, neighbor):
        print_simulation_start("MPM")
        ti.sync()
        if getattr(self.engine, "particle_scene", None) is not None:
            return self.solve_particles(scene, neighbor)

        self.engine.pre_calculation(self.sims, scene, neighbor)
        if self.sims.current_print == 0 and self.sims.current_time < THRESHOLD:
            self.save_file(scene)
            self.last_save_time = 1.0 * self.sims.current_time

        if Timer.has_remaining_time(self.sims.current_time, self.sims.time, self.sims.delta):
            self.sims.set_timestep(min(self.sims.delta, self.sims.time - self.sims.current_time))
            compile_step = self.sims.delta
            self.compile(scene, neighbor)
            if self.sims.current_time - self.last_save_time >= self.sims.save_interval - 0.1 * compile_step:
                self.save_file(scene)
            runtime_checkpoint()
        start_time = time.time()
        while Timer.has_remaining_time(self.sims.current_time, self.sims.time, self.sims.delta):
            self.sims.set_timestep(min(self.sims.delta, self.sims.time - self.sims.current_time))
            step_dt = self.sims.delta
            self.core(scene, neighbor)

            new_body = self.generator.regenerate(scene)
            Timer.advance_time(self.sims, step_dt)
            self.sims.current_step += 1
            if self.sims.current_time - self.last_save_time >= self.sims.save_interval - 0.1 * step_dt or new_body:
                self.save_file(scene)

            runtime_checkpoint()

        if abs(self.sims.time - self.sims.current_time) <= Timer.time_tolerance(self.sims.delta):
            self.sims.current_time = self.sims.time

        end_time = time.time()

        if Timer.has_remaining_time(self.last_save_time, self.sims.current_time, self.sims.delta):
            self.save_file(scene)

        print("Physical time = ", end_time - start_time)
        print("#", " End Simulation ".center(67, "="), "#", "\n")

    def visualize(self, scene: SceneManager, neighbor):
        from src.visualization.solver_adapters import run_mpm_gui

        return run_mpm_gui(self, scene, neighbor)

    def core(self, scene: SceneManager, neighbor):
        self.sims.timer.begin("Grid reset")
        self.engine.reset_grid_messages(scene)
        self.sims.timer.end("Grid reset")
        self.engine.bulid_neighbor_list(self.sims, scene, neighbor)
        self.engine.compute(self.sims, scene, neighbor)
        self.sims.timer.begin("Adaptive time step")
        self.engine.adaptive_timestep(self.sims, scene)
        self.sims.timer.end("Adaptive time step")
        self.sims.timer.begin("Postprocess")
        for functions in self.postprocess:
            functions()
        self.sims.timer.end("Postprocess")

    def solve_particles(self, scene, neighbor):
        self.engine.verbose = self.verbose
        with self.sims.timer.section("Output"):
            self.engine.pre_calculation(self.sims, scene, neighbor)
        self.sims.timer.profile0()
        for callback in self.output_callbacks:
            callback()
        for output_index in range(scene.total_step):
            for interval_index in range(scene.output_interval):
                output_due = interval_index + 1 == scene.output_interval
                final_step = output_index + 1 == scene.total_step and output_due
                record_history = scene.step_schedule.history_due(
                    scene.step_count + 1, output=output_due, final=final_step
                )
                compiling = scene.compile_seconds is None
                if compiling:
                    print("Compiling first ... ...")
                start_time = time.perf_counter()
                with self.sims.timer.section("MPM step"):
                    scene.run_substep(
                        lambda verbose: self.particle_step(scene, neighbor),
                        self.verbose,
                        record_history=record_history,
                    )
                self.sims.current_time = scene.time
                self.sims.current_step = scene.step_count
                self.sims.set_timestep(scene.dt)
                with self.sims.timer.section("Postprocess"):
                    for callback in self.postprocess:
                        callback()
                if compiling:
                    ti.sync()
                    scene.compile_seconds = time.perf_counter() - start_time
                    print(f"Compiling time = {scene.compile_seconds} \n")
                    self.sims.timer.profile1()
                runtime_checkpoint()
            with self.sims.timer.section("Output"):
                scene.record()
            self.sims.timer.profile0()
            for callback in self.output_callbacks:
                callback()

    def particle_step(self, scene, neighbor):
        self.engine.reset_grid_messages(scene)
        return self.engine.compute(self.sims, scene, neighbor)
