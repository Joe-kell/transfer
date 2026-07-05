import re

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from gymnasium.spaces.text import alphanumeric
import robosuite as suite
import robosuite.utils.transform_utils as T

from gym_libero.libero.envs.bddl_utils import get_problem_info
from gym_libero.libero.envs import TASK_MAPPING
from gym_libero.libero.benchmark import get_benchmark
from gym_libero.constants import (
    ACTIONS,
    JOINTS,
    JOINTS_RANGE,
    FPS,
    END_EFFECTOR,
    END_EFFECTOR_RANGE,
)


SUPPORTED_BENCHMARKS = [
    "libero_10",
    "libero_90",
    "libero_goal",
    "libero_object",
    "libero_spatial",
]


class LiberoEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 50}
    init_state_couter = 0

    def __init__(
        self,
        benchmark,
        task_id,
        has_renderer=False,
        has_offscreen_renderer=True,
        render_camera="agentview",
        render_gpu_device_id=-1,
        max_episode_steps=500,
        observation_width=256,
        observation_height=256,
        visualization_width=256,
        visualization_height=256,
    ):
        super().__init__()

        assert benchmark in SUPPORTED_BENCHMARKS, f"invalid libero benchmark name {benchmark}"
        assert isinstance(task_id, str) and re.match(r"^task_\d+$", task_id), f"Invalid task id format: {task_id}"

        self.benchmark = benchmark
        self.task_id = task_id
        self.has_renderer = has_renderer
        self.has_offscreen_renderer = has_offscreen_renderer
        self.render_camera = render_camera
        self.render_gpu_device_id = render_gpu_device_id
        self.max_episode_steps = max_episode_steps
        self.observation_width = observation_width
        self.observation_height = observation_height
        self.visualization_width = visualization_width
        self.visualization_height = visualization_height

        self._set_id = False

        self._env = self._make_env_task(self.benchmark, self.task_id)

        self.observation_space = spaces.Dict(
            {
                "pixels": spaces.Dict(
                    {
                        "image": spaces.Box(
                            low=0,
                            high=255,
                            shape=(self.observation_height, self.observation_width, 3),
                            dtype=np.uint8,
                        ),
                        "wrist_image": spaces.Box(
                            low=0,
                            high=255,
                            shape=(self.observation_height, self.observation_width, 3),
                            dtype=np.uint8,
                        )
                    }
                ),
                "agent_pos": spaces.Box(
                    low=np.array([lower_bound for lower_bound, _ in END_EFFECTOR_RANGE]), 
                    high=np.array([higher_bound for _, higher_bound in END_EFFECTOR_RANGE]),
                    shape=(len(END_EFFECTOR),),
                    dtype=np.float64,
                ),
                "joint_state": spaces.Box(
                    low=np.array([lower_bound for lower_bound, _ in JOINTS_RANGE]), # TODO: set correct range
                    high=np.array([higher_bound for _, higher_bound in JOINTS_RANGE]), # TODO: set correct range
                    shape=(len(JOINTS),),
                    dtype=np.float64,
                ),
                "task": spaces.Text(max_length=1000, charset=alphanumeric.union([' ']))
            }
        )

        # action in robosuite OSC_POSE control is delta action, just set 10 as range is OK
        self.action_space = spaces.Box(low=-10.0, high=10.0, shape=(len(ACTIONS),), dtype=np.float32)

    def render(self):
        im = self._env.sim.render(camera_name=self.render_camera, height=self.visualization_height, width=self.visualization_width)
        im = np.flip(im, axis=0)
        return im

    def _make_env_task(self, benchmark_name, task_name, init_state_id: int | None = None):

        libero_benchmark_instance = get_benchmark(benchmark_name)()

        self._libero_benchmark_instance = libero_benchmark_instance

        task_id = int(re.match(r"^task_(\d+)$", task_name).group(1))

        init_states = libero_benchmark_instance.get_task_init_states(task_id)

        if init_state_id is None:
            np.random.seed()
            init_state_id = np.random.randint(0, len(init_states))
        else:
            assert init_state_id < len(init_states), f"Only {len(init_states)} can be used"

        self._init_states = init_states
        
        self._init_state_id = init_state_id

        bddl_file_path = libero_benchmark_instance.get_task_bddl_file_path(task_id)

        problem_info = get_problem_info(bddl_file_path)
        problem_name = problem_info["problem_name"]

        task = libero_benchmark_instance.get_task(task_id)

        self.task_description = task.language

        self.task = self.task_description

        env = TASK_MAPPING[problem_name](
            bddl_file_path,
            robots=["Panda"],
            controller_configs=suite.load_controller_config(default_controller="OSC_POSE"),
            render_camera=self.render_camera,
            has_renderer=self.has_renderer,
            has_offscreen_renderer=self.has_offscreen_renderer,
            render_gpu_device_id=self.render_gpu_device_id,
            camera_names=[
                "frontview",
                "agentview",
                "robot0_eye_in_hand",
            ],
            control_freq=FPS,
            camera_heights=self.observation_height,
            camera_widths=self.observation_width,
            horizon=self.max_episode_steps * 2, # make sure not time out
        )

        env.sim.set_state_from_flattened(init_states[init_state_id])
        env.sim.forward()
        env._check_success()
        env._post_process()
        env._update_observables(force=True)
        
        return env

    def _format_raw_obs(self, raw_obs):
        obs = {
            "pixels": {
                "image": np.flip(raw_obs["agentview_image"], axis=0).copy(),
                "wrist_image": np.flip(raw_obs["robot0_eye_in_hand_image"], axis=0).copy()
            },
            "agent_pos": np.hstack(
                (
                    raw_obs["robot0_eef_pos"],
                    T.quat2axisangle(raw_obs["robot0_eef_quat"]),
                    raw_obs["robot0_gripper_qpos"]
                )
            ),
            "joint_state": raw_obs["robot0_joint_pos"],
            "task": self.task_description
        }
        return obs

    def reset(self, seed=None, options=None):

        super().reset(seed=seed)

        self._env.reset()

        # np.random.seed(seed)
        # init_state_id = np.random.randint(0, len(self._init_states))

        # # select a random id different from last time
        # while self._init_state_id == init_state_id:
        #     init_state_id = np.random.randint(0, len(self._init_states))

        if not self._set_id:
            init_state_id = LiberoEnv.init_state_couter

            # print(f"Init with {init_state_id}")

            LiberoEnv.init_state_couter += 1
            LiberoEnv.init_state_couter = LiberoEnv.init_state_couter % 50
            self._set_id = True
        else:
            init_state_id = self._init_state_id

        # print(f"init_state_id:{init_state_id}")
        self._init_state_id = init_state_id
        self._env.sim.set_state_from_flattened(self._init_states[init_state_id])
        self._env.sim.forward()
        self._env._check_success()
        self._env._post_process()
        self._env._update_observables(force=True)
        raw_obs = self._env._get_observations()
        
        observation = self._format_raw_obs(raw_obs)

        info = {"is_success": False}
        return observation, info

    def step(self, action):
        assert action.ndim == 1

        raw_obs, reward, _, _ = self._env.step(action)

        terminated = is_success = bool(self._env._check_success())

        info = {"is_success": is_success}

        observation = self._format_raw_obs(raw_obs)

        truncated = False
        return observation, reward, terminated, truncated, info

    def close(self):
        self._env.close()

    def set_init_state(self, init_states):
        self._env.sim.set_state_from_flattened(init_states)
        self._env.sim.forward()
        self._env._check_success()
        self._env._post_process()
        self._env._update_observables(force=True)

        return self._env._get_observations()
